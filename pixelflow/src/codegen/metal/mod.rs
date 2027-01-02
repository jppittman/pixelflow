//! Opt-in, synchronous Metal tabulation of scalar kernels on macOS.
//! The grid covers either single samples or complete vertical runs within tiles.
use crate::codegen::{
    backend::Backend,
    shader::{Dialect, Sort, WideSpec, emit},
};
use crate::ir::kind::{OpKind, OpSet};

pub use crate::codegen::metal_cost::{cost_model, cost_vector};

use crate::ir::{ExprArena, ExprId, Kernel, LatticeShape, arena::BufferDecl};
use std::{
    borrow::Cow,
    ffi::{CStr, CString, c_char, c_void},
    fmt::Write,
    ptr::NonNull,
};

type Error = Box<dyn std::error::Error>;
unsafe extern "C" {
    fn pf_compile(source: *const c_char, message: *mut c_char, capacity: usize) -> *mut c_void;
    fn pf_add_table(handle: *mut c_void, data: *const f32, bytes: usize) -> bool;
    fn pf_add_parameter(handle: *mut c_void) -> bool;
    fn pf_bind_plane(handle: *mut c_void, slot: usize, storage: *mut c_void) -> *const f32;
    fn pf_shared_plane(bytes: usize, samples: *mut *mut f32) -> *mut c_void;
    fn pf_take_plane(handle: *mut c_void) -> *mut c_void;
    fn pf_release(handle: *mut c_void);
    fn pf_dispatch(
        handle: *mut c_void,
        width: u32,
        height: u32,
        tile_w: u32,
        tile_h: u32,
        lanes: u32,
        args: *const f32,
        bytes: usize,
        output: *mut *const c_void,
        seconds: *mut f64,
        message: *mut c_char,
        capacity: usize,
    ) -> bool;
}

use crate::search::egraph::decision::SearchModel;

/// Virtual SIMD lane width of the Metal ISA backend (4 Apple Silicon
/// SIMD-groups of 32 threads = 128 thread-per-lane vector).
pub(crate) const METAL_LANES: u32 = 128;
/// 2D tile geometry contramapped onto `METAL_LANES` linear lanes (`16 × 8 = 128`).
const TILE_2D_W: u32 = 16;
const TILE_2D_H: u32 = 8;
const TILE_2D_SHIFT: u8 = 4;

#[derive(PartialEq)]
enum Grid {
    Frame,
    Product { lanes: u32, tile: [u32; 2] },
}
impl Grid {
    fn dispatch_geometry(&self, shape: [u32; 2]) -> ([u32; 2], u32) {
        match self {
            Self::Frame if shape[1] == 1 => ([METAL_LANES, 1], METAL_LANES),
            Self::Frame => ([TILE_2D_W, TILE_2D_H], METAL_LANES),
            Self::Product { lanes, tile } => (*tile, *lanes),
        }
    }
}

struct Pipeline(NonNull<c_void>, Grid);
// SAFETY: Metal resources are thread-portable and dispatch is exclusive and synchronous.
unsafe impl Send for Pipeline {}
impl Drop for Pipeline {
    fn drop(&mut self) {
        // SAFETY: pf_compile transfers one retained reference to this owner.
        unsafe { pf_release(self.0.as_ptr()) }
    }
}

const DIAGNOSTIC_BYTES: usize = 4096;
fn diagnostic(message: &[u8]) -> Error {
    CStr::from_bytes_until_nul(message)
        .expect("Metal diagnostic terminator")
        .to_string_lossy()
        .into_owned()
        .into()
}

/// Hardware command duration, excluding queue wait.
pub struct Timings {
    /// Elapsed time between Metal command buffer GPU timestamps.
    pub execution: std::time::Duration,
}

/// A single retained buffer, independent of its producing pipeline.
struct Storage {
    handle: NonNull<c_void>,
    samples: NonNull<[f32]>,
    extent: [u32; 2],
}
// SAFETY: Metal buffers can be retained and released across threads. Storage
// is published only after the sole writer (CPU initializer or GPU) finishes.
// All subsequent bindings are read-only and retain the buffer.
unsafe impl Send for Storage {}
// SAFETY: shared references only expose immutable samples.
unsafe impl Sync for Storage {}

impl Drop for Storage {
    fn drop(&mut self) {
        // SAFETY: the allocator or pf_take_plane transferred one strong reference.
        unsafe { pf_release(self.handle.as_ptr()) }
    }
}

/// Immutable shared storage for a completed scalar tabulation.
#[derive(Default)]
pub struct Plane {
    storage: Option<Storage>,
}

impl Plane {
    /// Fill a new shared Metal allocation on the CPU. The writer cannot escape
    /// the initializer. Empty domains require no device or allocation.
    ///
    /// # Errors
    /// Fails if the extent exceeds Metal indexing or the default device
    /// cannot supply unified storage.
    pub fn from_cpu(extent: [u32; 2], fill: impl FnOnce(&mut [f32])) -> Result<Self, Error> {
        let [w, h] = extent;
        let len = w
            .checked_mul(h)
            .ok_or("Metal plane exceeds 32-bit indexing")? as usize;
        if len == 0 {
            fill(&mut []);
            return Ok(Self::default());
        }
        let bytes = std::alloc::Layout::array::<f32>(len)?.size();
        let mut ptr = std::ptr::null_mut();
        // SAFETY: the out pointer is writable. A successful call transfers
        // one retained, zero-initialized shared buffer of exactly this size.
        let handle = NonNull::new(unsafe { pf_shared_plane(bytes, &mut ptr) })
            .ok_or("unified Metal storage unavailable")?;
        let mut storage = Storage {
            handle,
            samples: NonNull::slice_from_raw_parts(NonNull::new(ptr).expect("Metal contents"), len),
            extent,
        };
        // SAFETY: no other reference exists until fill returns. Storage also
        // releases the buffer if the initializer unwinds.
        fill(unsafe { storage.samples.as_mut() });
        Ok(Self {
            storage: Some(storage),
        })
    }

    /// Fill the same storage with raw 32-bit words, preserving every bit pattern.
    pub fn from_words(extent: [u32; 2], fill: impl FnOnce(&mut [u32])) -> Result<Self, Error> {
        Self::from_cpu(extent, |samples| {
            // SAFETY: on Metal hosts f32 and u32 have identical layout, all
            // bit patterns are valid, and the initializer has exclusive access.
            fill(unsafe {
                std::slice::from_raw_parts_mut(samples.as_mut_ptr().cast(), samples.len())
            });
        })
    }

    /// Dimensions of a nonempty snapshot.
    #[must_use]
    pub fn extent(&self) -> Option<[u32; 2]> {
        self.storage.as_ref().map(|s| s.extent)
    }

    /// Borrow the completed output without copying samples to host storage.
    #[must_use]
    pub fn buffer(&self) -> &[f32] {
        let Some(storage) = &self.storage else {
            return &[];
        };
        // SAFETY: storage owns the detached, fully initialized Metal buffer.
        // Subsequent programs can only bind it as a read-only input.
        unsafe { storage.samples.as_ref() }
    }
}

/// A reusable program with GPU-resident input slots. Every
/// dispatch must provide all open slots. Captured tables remain fixed.
pub struct Staged<T = f32> {
    program: Program<T>,
    slots: Vec<(usize, BufferDecl)>,
}
impl Staged {
    /// Prepare exactly the unbound tables as plane parameters.
    pub fn compile(kernel: &Kernel, shape: LatticeShape) -> Result<Self, Error> {
        Self::link(kernel, shape, Metal::indices())
    }

    /// Bind immutable planes and detach the completed output for reuse.
    pub fn collapse(&mut self, inputs: &[(BufferDecl, &Plane)]) -> Result<Plane, Error> {
        self.bind(inputs)?;
        self.program.take_plane()
    }
}

impl Staged<u32> {
    /// Compile a packed GF(2) product with open, word-addressed operands.
    /// Bind each distinct declaration once, including for a matrix square.
    pub fn packed(product: crate::ir::contraction::PackedRows) -> Result<Self, Error> {
        Self::link(&product.kernel(), product.shape(), Metal::words())
    }

    /// Borrow the completed shared output until the next dispatch.
    pub fn collapse(&mut self, inputs: &[(BufferDecl, &Plane)]) -> Result<&[u32], Error> {
        self.bind(inputs)?;
        self.program.collapse()
    }
}

impl<T> Staged<T> {
    fn link(kernel: &Kernel, shape: LatticeShape, target: Metal) -> Result<Self, Error> {
        let mut slots = vec![];
        let program = Program::link(kernel, shape, target, Some(&mut slots))?;
        Ok(Self { program, slots })
    }

    fn bind(&mut self, inputs: &[(BufferDecl, &Plane)]) -> Result<(), Error> {
        if inputs.len() != self.slots.len() {
            return Err("expected one Metal plane per open parameter".into());
        }
        for &(slot, decl) in &self.slots {
            let (_, plane) = inputs
                .iter()
                .find(|(d, _)| *d == decl)
                .ok_or_else(|| format!("missing Metal plane {:?}", decl.id))?;
            let storage = plane.storage.as_ref().ok_or("empty Metal input")?;
            if storage.extent != [decl.width, decl.height] {
                return Err(format!("wrong Metal plane extent for {:?}", decl.id).into());
            }
            // SAFETY: both handles are live, the index belongs to this
            // program, and the array retains the immutable buffer on success.
            let bound = unsafe {
                pf_bind_plane(
                    self.program.pipeline.0.as_ptr(),
                    slot,
                    storage.handle.as_ptr(),
                )
            };
            if bound != plane.buffer().as_ptr() {
                return Err(format!("failed to bind Metal plane {:?}", decl.id).into());
            }
        }
        Ok(())
    }
}

/// A device pipeline specialized to one lattice and its linked arguments.
pub struct Program<T = f32> {
    output: std::marker::PhantomData<T>,
    pipeline: Pipeline,
    extent: [u32; 2],
    identities: Vec<crate::ir::arena::UniformIdentity>,
    args: crate::ir::Bindings,
}
impl Program {
    /// Demand one complete plane, keeping its shared storage immutable.
    pub fn into_plane(mut self) -> Result<Plane, Error> {
        self.take_plane()
    }

    fn take_plane(&mut self) -> Result<Plane, Error> {
        let samples = NonNull::from(self.collapse()?);
        // SAFETY: dispatch completed synchronously and initialized the
        // full buffer. Detachment prevents writes after this transfer.
        let handle = NonNull::new(unsafe { pf_take_plane(self.pipeline.0.as_ptr()) })
            .ok_or("completed Metal program has no output")?;
        Ok(Plane {
            storage: Some(Storage {
                handle,
                samples,
                extent: self.extent,
            }),
        })
    }

    /// Compile a real-valued kernel. Unsupported operations and inputs are errors.
    pub fn compile(kernel: &Kernel, shape: LatticeShape) -> Result<Self, Error> {
        Self::build(kernel, shape, Metal::indices())
    }
}

impl Program<u32> {
    /// Compile a packed GF(2) product with one indexed invocation per output word.
    pub fn packed(
        product: crate::ir::contraction::PackedRows,
        inputs: [&[u32]; 2],
    ) -> Result<Self, Error> {
        let kernel = crate::codegen::packed::bound_kernel(product, inputs)?;
        Self::words(&kernel, product.shape())
    }

    /// Compile a word-valued (`u32`) kernel over integer lattice indices.
    pub fn words(kernel: &Kernel, shape: LatticeShape) -> Result<Self, Error> {
        Self::build(kernel, shape, Metal::words())
    }
}

impl<T> Program<T> {
    fn build(kernel: &Kernel, shape: LatticeShape, metal: Metal) -> Result<Self, Error> {
        Self::link(kernel, shape, metal, None)
    }

    fn link(
        kernel: &Kernel,
        shape: LatticeShape,
        metal: Metal,
        slots: Option<&mut Vec<(usize, BufferDecl)>>,
    ) -> Result<Self, Error> {
        let extent = shape.extent();
        let [w, h] = extent;
        if w == 0 || h == 0 || w.checked_mul(h).is_none() {
            return Err("invalid Metal grid for 32-bit output indices".into());
        }
        let plan = &kernel.link_signature().expanded;
        let linked = Linked::new(kernel, &metal, slots)?;
        let pipeline = linked.compile_with_search(kernel, shape, metal_search_model())?;
        for (slot, binding) in linked.inputs.iter().enumerate() {
            match binding {
                Input::Plane(decl) => {
                    // SAFETY: the new placeholder belongs to this live program.
                    if !unsafe { pf_add_parameter(pipeline.0.as_ptr()) } {
                        return Err(
                            format!("failed to reserve Metal parameter {:?}", decl.id).into()
                        );
                    }
                }
                Input::Capture(data) => {
                    // SAFETY: the device copies this live slice before returning.
                    if !unsafe {
                        pf_add_table(
                            pipeline.0.as_ptr(),
                            data.as_ptr(),
                            std::mem::size_of_val(&**data),
                        )
                    } {
                        return Err(format!(
                            "Metal allocation failed for input {slot} ({} words)",
                            data.len()
                        )
                        .into());
                    }
                }
            }
        }
        let args = crate::ir::Bindings::new(&plan.uniforms);
        Ok(Self {
            output: std::marker::PhantomData,
            pipeline,
            extent,
            args,
            identities: plan.uniforms.iter().map(|u| u.id).collect(),
        })
    }

    /// Rebind a linked argument by identity without recompiling.
    pub fn set(&mut self, uniform: crate::ir::Uniform, value: f32) -> Result<(), Error> {
        let index = self
            .identities
            .iter()
            .position(|id| *id == uniform.identity())
            .ok_or("unknown Metal uniform")?;
        self.args.set(index, value)?;
        Ok(())
    }

    fn dispatch(&mut self, timings: Option<&mut f64>) -> Result<*const c_void, Error> {
        let [w, h] = self.extent;
        let mut out = std::ptr::null();
        let mut message = [0u8; DIAGNOSTIC_BYTES];
        // Metal requires a nonempty resource even for an unused argument block.
        let args = match self.args.values()? {
            [] => &[0.],
            args => args,
        };
        let ([tile_w, tile_h], lanes) = self.pipeline.1.dispatch_geometry([w, h]);
        // SAFETY: the synchronous call borrows the pipeline and both slices
        // until completion. The checked grid product sizes the output exactly.
        let ok = unsafe {
            pf_dispatch(
                self.pipeline.0.as_ptr(),
                w,
                h,
                tile_w,
                tile_h,
                lanes,
                args.as_ptr(),
                std::mem::size_of_val(args),
                &mut out,
                timings.map_or(std::ptr::null_mut(), std::ptr::from_mut),
                message.as_mut_ptr().cast(),
                message.len(),
            )
        };
        if !ok {
            return Err(diagnostic(&message));
        }
        Ok(out)
    }
}

impl<T: Copy> Program<T> {
    /// Borrow the shared row-major output until the next mutation of this program.
    /// Use slice::to_vec only when an independent snapshot is needed.
    pub fn collapse(&mut self) -> Result<&[T], Error> {
        self.plane(None)
    }

    /// Synchronous collapse with GPU timestamps.
    pub fn profile(&mut self) -> Result<(&[T], Timings), Error> {
        let mut seconds = 0.;
        let plane = self.plane(Some(&mut seconds))?;
        Ok((
            plane,
            Timings {
                execution: std::time::Duration::from_secs_f64(seconds),
            },
        ))
    }

    fn plane(&mut self, seconds: Option<&mut f64>) -> Result<&[T], Error> {
        let [w, h] = self.extent;
        let ptr = self.dispatch(seconds)?;
        assert!(!ptr.is_null(), "missing shared Metal plane");
        // SAFETY: only f32 and u32 programs have Copy outputs and constructors.
        // The pipeline retains the aligned buffer. Every element was written
        // before completion and the mutable borrow prevents reuse or release.
        Ok(unsafe { std::slice::from_raw_parts(ptr.cast(), (w * h) as usize) })
    }
}

struct Metal {
    sort: Sort,
}
fn metal_search_model() -> &'static SearchModel {
    static MODEL: std::sync::LazyLock<crate::search::egraph::decision::SearchModel> =
        std::sync::LazyLock::new(|| {
            crate::search::egraph::decision::SearchModel::from_cost_model(cost_model().clone())
        });
    &MODEL
}

// Metal binds 31 buffers. Slots 0 and 1 are reserved for output and uniforms.
const FIRST_INPUT: usize = 2;
const INPUT_LIMIT: usize = 31 - FIRST_INPUT;

enum Input<'a> {
    Capture(Cow<'a, [f32]>),
    Plane(BufferDecl),
}

// Canonical table numbers are shared by frame and tile code. Only their
// physical bindings may change when the combined signature outgrows Metal.
struct Linked<'a> {
    target: &'a Metal,
    inputs: Vec<Input<'a>>,
    parameters: String,
    aliases: String,
}

impl<'a> Linked<'a> {
    fn bind(&mut self, name: &str, input: Input<'a>) -> Result<(), Error> {
        let slot = FIRST_INPUT + self.inputs.len();
        write!(
            self.parameters,
            "device const uint* {name} [[buffer({slot})]], "
        )?;
        self.inputs.push(input);
        Ok(())
    }

    fn new(
        kernel: &'a Kernel,
        target: &'a Metal,
        mut slots: Option<&mut Vec<(usize, BufferDecl)>>,
    ) -> Result<Self, Error> {
        let mut linked = Self {
            target,
            inputs: Vec::new(),
            parameters: String::new(),
            aliases: String::new(),
        };
        let mut captures = Vec::new();
        for (i, decl) in kernel.link_signature().expanded.buffers.iter().enumerate() {
            let Some((_, data)) = kernel.buffer_data().find(|(id, _)| *id == decl.id) else {
                let parameters = slots
                    .as_deref_mut()
                    .ok_or_else(|| format!("missing Metal input {:?}", decl.id))?;
                parameters.push((linked.inputs.len(), *decl));
                linked.bind(&format!("table{i}"), Input::Plane(*decl))?;
                continue;
            };
            if data.is_empty()
                || decl.width.checked_mul(decl.height) != Some(u32::try_from(data.len())?)
            {
                return Err(format!("invalid Metal table size for {:?}", decl.id).into());
            }
            captures.push((i, data.as_ref()));
        }

        // Each open plane must remain independently rebindable. Fixed tables
        // share a buffer when necessary, with each gather clamped locally.
        let open = linked.inputs.len();
        if open + usize::from(!captures.is_empty()) > INPUT_LIMIT {
            return Err(format!(
                "Metal input budget exceeded: {open} open planes and {} captured tables, {INPUT_LIMIT} buffer slots",
                captures.len()
            ).into());
        }
        let available = INPUT_LIMIT - open;
        if captures.len() > available {
            // Leave large tables in place and copy only the smallest set
            // needed to fit the program, once at link time.
            captures.sort_by_key(|(_, data)| std::cmp::Reverse(data.len()));
            let group = captures.split_off(available - 1);
            let words = group.iter().try_fold(0usize, |sum, (_, data)| {
                sum.checked_add(data.len())
                    .ok_or("Metal packed table size overflow")
            })?;
            let mut packed = Vec::new();
            packed.try_reserve_exact(words)?;
            for (i, data) in group {
                writeln!(
                    linked.aliases,
                    "device const uint* table{i} = packedTables + {}ul;",
                    packed.len()
                )?;
                packed.extend_from_slice(data);
            }
            linked.bind("packedTables", Input::Capture(Cow::Owned(packed)))?;
        }
        for (i, data) in captures {
            linked.bind(&format!("table{i}"), Input::Capture(Cow::Borrowed(data)))?;
        }
        Ok(linked)
    }
}

impl Backend for Linked<'_> {
    type Program = Pipeline;
    type Error = Error;
    fn extract_rows(
        &self,
        kernel: &Kernel,
        shape: LatticeShape,
        model: &crate::search::egraph::decision::SearchModel,
    ) -> Result<alloc::sync::Arc<(ExprArena, ExprId)>, Error> {
        Ok(
            crate::codegen::schedule::Rows::independent(core::num::NonZeroU32::MIN, model)
                .extract(kernel, shape)?,
        )
    }
    fn search_model(&self) -> &'static crate::search::egraph::decision::SearchModel {
        metal_search_model()
    }
    fn emit(
        &self,
        arena: &ExprArena,
        root: ExprId,
        shape: LatticeShape,
    ) -> Result<Pipeline, Error> {
        self.emit_frame(arena, root, shape)
    }
}

impl Metal {
    fn words() -> Self {
        Self { sort: Sort::Word }
    }

    fn indices() -> Self {
        Self { sort: Sort::Real }
    }
}

impl Linked<'_> {
    fn emit_frame(
        &self,
        arena: &ExprArena,
        root: ExprId,
        shape: LatticeShape,
    ) -> Result<Pipeline, Error> {
        let ty = self.target.sort.msl();
        let [w, h] = shape.extent();
        // For 2D kernels with folds (e.g. matmul / byte-dot / GF(2) / min-plus
        // contractions), tile each threadgroup as `[2 * lanes, 4]` so
        // `ProductFold` automatically register-blocks 4×2 = 8 accumulators per thread.
        let grid = if w >= 64
            && h >= 4
            && arena
                .at(root)
                .descendants()
                .any(|n| matches!(n.get(), crate::ir::ExprData::Fold(_)))
        {
            let lanes = if w >= 2 * METAL_LANES {
                METAL_LANES
            } else if w >= 128 {
                64
            } else {
                32
            };
            Grid::Product {
                lanes,
                tile: [2 * lanes, 4],
            }
        } else {
            Grid::Frame
        };
        let ([tile_w, tile_h], lanes) = grid.dispatch_geometry([w, h]);
        let is_2d_tile = matches!(grid, Grid::Frame) && h > 1;
        let is_product = matches!(grid, Grid::Product { .. });
        let output = format!("device {ty}* out [[buffer(0)]]");
        let tables = &self.parameters;
        let mut code = format!(
            "#include <metal_stdlib>\nusing namespace metal;\n\
             static inline uint pf_idot(uint acc, uint a, uint b) {{ char4 x = as_type<char4>(a); char4 y = as_type<char4>(b); return as_type<uint>(as_type<int>(acc) + int(x.x)*int(y.x) + int(x.y)*int(y.y) + int(x.z)*int(y.z) + int(x.w)*int(y.w)); }}\n\
             static inline uint pf_udot(uint acc, uint a, uint b) {{ uchar4 x = as_type<uchar4>(a); uchar4 y = as_type<uchar4>(b); return acc + uint(x.x)*uint(y.x) + uint(x.y)*uint(y.y) + uint(x.z)*uint(y.z) + uint(x.w)*uint(y.w); }}\n\
             static inline uint pf_uidot(uint acc, uint a, uint b) {{ uchar4 x = as_type<uchar4>(a); char4 y = as_type<char4>(b); return as_type<uint>(as_type<int>(acc) + int(x.x)*int(y.x) + int(x.y)*int(y.y) + int(x.z)*int(y.z) + int(x.w)*int(y.w)); }}\n\
             kernel void collapse({output}, device const float* u [[buffer(1)]], {tables}uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {{\n"
        );
        code.push_str(&self.aliases);
        code.push_str(&format!(
            "const float2 xy = float2(float(tg.x * {tile_w}u), float(tg.y * {tile_h}u));\n"
        ));

        // Contramap `(X, Y)` onto the linear lane `Var(0) ∈ 0..lanes`
        // (and row `Var(1) ∈ 0..4` for `ProductFold` tiles) so `Selection` runs
        // a standard wide-lane linear ISA.
        let mut mapped = arena.clone();
        let tg_base = u64::try_from(mapped.uniforms().len()).expect("metal uniform overflow");
        let tgx_id = mapped.declare_uniform(crate::ir::arena::UniformDecl {
            id: crate::ir::arena::UniformIdentity::mint(),
            default: None,
        });
        let tgy_id = mapped.declare_uniform(crate::ir::arena::UniformDecl {
            id: crate::ir::arena::UniformIdentity::mint(),
            default: None,
        });
        let tgx = mapped.push_uniform(tgx_id);
        let tgy = mapped.push_uniform(tgy_id);
        let var_lane = mapped.push_var(0);
        let (local_x, local_y) = if is_2d_tile {
            let xi = mapped.push_unary(OpKind::TruncToInt, var_lane);
            let mask = mapped.push_lit(crate::ir::Lit::Int((TILE_2D_W - 1) as i32));
            let lx_i = mapped.push_binary(OpKind::BitAnd, xi, mask);
            let shift = mapped.push_lit(crate::ir::Lit::Real(f32::from(TILE_2D_SHIFT)));
            let ly_i = mapped.push_binary(OpKind::Shr, xi, shift);
            (
                mapped.push_unary(OpKind::IntToFloat, lx_i),
                mapped.push_unary(OpKind::IntToFloat, ly_i),
            )
        } else if is_product {
            (var_lane, mapped.push_var(1))
        } else {
            (var_lane, mapped.push_lit(crate::ir::Lit::Real(0.0)))
        };
        let px = mapped.push_binary(OpKind::Add, tgx, local_x);
        let py = mapped.push_binary(OpKind::Add, tgy, local_y);
        let mapped_root = mapped.substitute_vars_with(root, &[(0, px), (1, py)]);

        let per_tg_shape = match &grid {
            Grid::Frame => LatticeShape::new([lanes, 1]),
            Grid::Product { tile, .. } => LatticeShape::new(*tile),
        };
        let lanes_nz = core::num::NonZeroU32::new(lanes).expect("nonzero lanes");
        let body = emit(
            mapped.term(mapped_root),
            WideSpec {
                shape: per_tg_shape,
                lanes: lanes_nz,
                tg_base,
                want: self.target.sort,
                product: is_product,
            },
            Msl {
                arena: &mapped,
                extent: [w, h],
                tile: [tile_w, tile_h],
                is_2d_tile,
            },
        )?;
        code.push_str(&body);
        code.push_str("\n}");

        let source = CString::new(code)?;
        let mut message = [0u8; DIAGNOSTIC_BYTES];
        // SAFETY: source is terminated and message is writable for its stated length.
        let raw =
            unsafe { pf_compile(source.as_ptr(), message.as_mut_ptr().cast(), message.len()) };
        NonNull::new(raw)
            .map(|raw| Pipeline(raw, grid))
            .ok_or_else(|| diagnostic(&message))
    }
}

impl Sort {
    fn msl(self) -> &'static str {
        match self {
            Self::Real => "float",
            Self::Mask => "bool",
            Self::Word => "uint",
        }
    }
}

struct Msl<'a> {
    arena: &'a ExprArena,
    extent: [u32; 2],
    tile: [u32; 2],
    is_2d_tile: bool,
}

impl Dialect for Msl<'_> {
    const NATIVE: OpSet = OpSet::EMPTY
        .with(OpKind::Popcount)
        .with(OpKind::UAddSat)
        .with(OpKind::IDot)
        .with(OpKind::UDot)
        .with(OpKind::UIDot);
    const LET: &str = "const auto ";
    const VAR: &str = "auto ";
    const LOOP: &str = "while (true) {";
    const ROUND: &str = "rint";
    const RSQRT: &str = "rsqrt";
    const POPCOUNT: &str = "popcount";
    const TO_BITS: &str = "as_type<uint>";
    const TO_REAL: &str = "as_type<float>";
    const TO_SIGNED: &str = "as_type<int>";
    const CAST_FLOAT: &str = "float";
    fn search_model() -> &'static crate::search::egraph::decision::SearchModel {
        metal_search_model()
    }
    fn trunc(value: String) -> String {
        format!("uint(int({value}))")
    }
    fn int_to_float(bits: String) -> String {
        format!("float(as_type<int>({bits}))")
    }
    fn declare(line: usize, sort: Sort) -> String {
        format!("{} v{line}{{}};", sort.msl())
    }
    fn select(no: String, yes: String, cond: String) -> String {
        format!("({cond} ? {yes} : {no})")
    }
    fn saturating_add(a: String, b: String) -> String {
        format!("addsat({a},{b})")
    }
    fn dot(kind: crate::codegen::program::DotKind, [acc, a, b]: [String; 3]) -> String {
        let name = match kind {
            crate::codegen::program::DotKind::Signed => "pf_idot",
            crate::codegen::program::DotKind::Unsigned => "pf_udot",
            crate::codegen::program::DotKind::UnsignedSigned => "pf_uidot",
        };
        format!("{name}({acc},{a},{b})")
    }
    fn uniform(&self, slot: usize) -> String {
        format!("u[{slot}]")
    }
    fn gather(&self, slot: usize, index: String) -> String {
        let decl = &self.arena.buffers()[slot];
        let last = u64::from(decl.width) * u64::from(decl.height) - 1;
        format!("table{slot}[min(uint({index}),{last}u)]")
    }
    fn gather_2d(&self, slot: usize, x: String, y: String) -> String {
        let decl = self.arena.buffers()[slot];
        let offset =
            crate::codegen::shader::clamped_2d_index("uint", [decl.width, decl.height], [x, y]);
        format!("table{slot}[{offset}]")
    }
    fn store(&self, [col, row]: [&str; 2], value: &str) -> String {
        let [w, h] = self.extent;
        let [tw, th] = self.tile;
        let (px, py) = if self.is_2d_tile {
            (
                format!("tg.x * {tw}u + (lane & {}u)", TILE_2D_W - 1),
                format!("tg.y * {th}u + (lane >> {TILE_2D_SHIFT}u)"),
            )
        } else {
            (
                format!("tg.x * {tw}u + ({col}) + lane"),
                format!("tg.y * {th}u + ({row})"),
            )
        };
        let store = format!("out[py * {w}u + px] = {value};");
        if w.is_multiple_of(tw) && h.is_multiple_of(th) {
            format!("{{ const uint px = {px}; const uint py = {py}; {store} }}")
        } else {
            format!(
                "{{ const uint px = {px}; const uint py = {py}; if (px < {w}u && py < {h}u) {{ {store} }} }}"
            )
        }
    }
}

#[cfg(test)]
fn emit_msl(arena: &ExprArena, root: ExprId, sort: Sort) -> String {
    let mut mapped = arena.clone();
    let tg_base = u64::try_from(mapped.uniforms().len()).expect("metal uniform overflow");
    let ox_id = mapped.declare_uniform(crate::ir::arena::UniformDecl {
        id: crate::ir::arena::UniformIdentity::mint(),
        default: None,
    });
    let oy_id = mapped.declare_uniform(crate::ir::arena::UniformDecl {
        id: crate::ir::arena::UniformIdentity::mint(),
        default: None,
    });
    let ox = mapped.push_uniform(ox_id);
    let oy = mapped.push_uniform(oy_id);
    let mapped_root = mapped.substitute_vars_with(root, &[(0, ox), (1, oy)]);
    let dialect = Msl {
        arena: &mapped,
        extent: [1, 1],
        tile: [1, 1],
        is_2d_tile: false,
    };
    emit(
        mapped.term(mapped_root),
        WideSpec {
            shape: LatticeShape::new([1, 1]),
            lanes: core::num::NonZeroU32::MIN,
            tg_base,
            want: sort,
            product: false,
        },
        dialect,
    )
    .unwrap()
}

#[test]
fn metal_guard_placement() {
    crate::codegen::guard_tests::check(|arena, root| emit_msl(arena, root, Sort::Real));
}

/// Metal receives a bit matrix product as word arithmetic, as WGSL does.
#[test]
fn metal_writes_a_bit_matrix_product_in_words() {
    use crate::ir::OpKind;
    for (op, join) in [(OpKind::BitMatXor, " ^ v"), (OpKind::BitMatOr, " | v")] {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let word = a.push_unary(OpKind::TruncToInt, x);
        let root = a.push_ternary(op, word, word, word);
        let body = emit_msl(&a, root, Sort::Word);
        assert_eq!(body.matches(join).count(), 7, "{op:?}: {body}");
    }
}

/// A word op wraps on `uint`, one that reads the sign does it on `int`, and a
/// table's word reaches it with no float in between.
#[test]
fn metal_words_never_pass_through_a_float() {
    use crate::ir::{
        Lit, OpKind,
        arena::{BufferDecl, BufferIdentity},
    };
    let mut a = ExprArena::new();
    let (x, y) = (a.push_var(0), a.push_var(1));
    let table = a.declare_buffer(BufferDecl {
        id: BufferIdentity::mint(),
        width: 4,
        height: 1,
    });
    let loaded = a.push_gather(table, x, y);
    let word = a.push_unary(OpKind::Bits, loaded);
    let mask = a.push_lit(Lit::Int(-9));
    let mixed = a.push_binary(OpKind::BitXor, word, mask);
    let least = a.push_binary(OpKind::IMin, mixed, word);
    let umin = a.push_binary(OpKind::UMin, least, word);
    let sat = a.push_binary(OpKind::UAddSat, umin, word);
    let root = a.push_unary(OpKind::Popcount, sat);
    let body = emit_msl(&a, root, Sort::Word);
    assert!(body.contains(" ^ "), "{body}");
    assert!(body.contains("as_type<uint>(min(as_type<int>("), "{body}");
    assert!(body.contains("= min(v"), "{body}");
    assert!(body.contains("= addsat(v"), "{body}");
    assert!(body.contains("= popcount(v"), "{body}");
    assert!(!body.contains("as_type<float>"), "{body}");
}

/// MSL uses native `popcount` and `addsat` (including for `Cost::sum_over`
/// folds).
#[test]
fn metal_emits_native_popcount_and_addsat() {
    use crate::ir::Cost;
    let sum = Cost::sum_over(0..4, |i| i.trunc_to_int().popcount().bits().cost());
    let kernel = sum.bits().into_kernel();
    let mut a = ExprArena::new();
    let root = a.splice_term(kernel.term());
    let body = emit_msl(&a, root, Sort::Word);
    assert!(body.contains("popcount("), "{body}");
    assert!(body.contains("addsat("), "{body}");
}

/// MSL has no builtin for an absolute difference or a comparison of
/// magnitudes, so each op is written as its meaning.
#[test]
fn metal_writes_the_absolute_fusions_as_their_meaning() {
    use crate::ir::OpKind;
    let mut a = ExprArena::new();
    let x = a.push_var(0);
    let y = a.push_var(1);
    let zero = a.push_const(0.0);
    let mask = a.push_binary(OpKind::AbsGe, x, y);
    let distance = a.push_binary(OpKind::AbsDiff, x, y);
    let chosen = a.push_ternary(OpKind::If, mask, distance, zero);
    let root = a.push_unary(OpKind::TruncToInt, chosen);
    let body = emit_msl(&a, root, Sort::Word);
    assert!(
        body.lines()
            .any(|line| line.contains("abs(") && line.contains(" - ")),
        "{body}"
    );
    assert!(
        body.lines()
            .any(|line| line.matches("abs(").count() == 2 && line.contains(") >= abs(")),
        "{body}"
    );
}

#[test]
fn metal_emits_native_sfu_transcendentals_instead_of_polynomials() {
    use crate::codegen::program::{BinaryTranscendental, UnaryTranscendental};
    use crate::ir::OpKind;

    for &op in UnaryTranscendental::ALL {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let root = a.push_unary(OpKind::from(op), x);
        let body = emit_msl(&a, root, Sort::Real);
        let expected = match op {
            UnaryTranscendental::Sin => "sin(",
            UnaryTranscendental::Cos => "cos(",
            UnaryTranscendental::Tan => "tan(",
            UnaryTranscendental::Asin => "asin(",
            UnaryTranscendental::Acos => "acos(",
            UnaryTranscendental::Atan => "atan(",
            UnaryTranscendental::Exp => "exp(",
            UnaryTranscendental::Exp2 => "exp2(",
            UnaryTranscendental::Ln => "log(",
            UnaryTranscendental::Log2 => "log2(",
            UnaryTranscendental::Log10 => "log10(",
        };
        assert!(
            body.contains(expected),
            "{op:?} missing {expected}:\n{body}"
        );
        assert!(body.contains("if ("), "{op:?} must stay guarded:\n{body}");
        assert!(
            !body.contains("<< 23u"),
            "{op:?} expanded exp2 poly:\n{body}"
        );
        assert!(
            !body.contains(">> 23u"),
            "{op:?} expanded log2 poly:\n{body}"
        );
        assert!(
            !body.contains("fma("),
            "{op:?} expanded Horner poly:\n{body}"
        );
    }

    for &op in BinaryTranscendental::ALL {
        let mut a = ExprArena::new();
        let (x, y) = (a.push_var(0), a.push_var(1));
        let root = a.push_binary(OpKind::from(op), y, x);
        let body = emit_msl(&a, root, Sort::Real);
        assert!(body.contains("atan2("), "{op:?}:\n{body}");
        assert!(!body.contains("fma("), "{op:?}:\n{body}");
    }
}

#[test]
fn metal_gather_2d_clamps_axes_directly_without_float_row_multiply() {
    use crate::ir::arena::{BufferDecl, BufferIdentity};
    let mut a = ExprArena::new();
    let (x, y) = (a.push_var(0), a.push_var(1));
    let table = a.declare_buffer(BufferDecl {
        id: BufferIdentity::mint(),
        width: 5,
        height: 3,
    });
    let root = a.push_gather(table, x, y);
    let body = emit_msl(&a, root, Sort::Real);
    assert!(
        body.contains("table0[min(uint(clamp(floor("),
        "expected 2D clamped gather:\n{body}"
    );
    assert!(
        body.contains("),2u) * 5u + min(uint(clamp(floor("),
        "expected integer row stride * 5u + clamped x:\n{body}"
    );
    assert!(
        body.contains("),4u)]"),
        "expected width-1 clamp 4u:\n{body}"
    );
    assert!(
        !body.contains(" * 0x1.400000p2f"),
        "unexpected float width multiply:\n{body}"
    );
}

#[test]
fn metal_wide_isa_runs_128_lanes_with_2d_tile_contramap_and_sweep_loops() {
    let lanes = core::num::NonZeroU32::new(METAL_LANES).unwrap();

    // 2D `16×8` tile contramap over a 1D `[128, 1]` linear sweep.
    let mut a = ExprArena::new();
    let tgx = a.declare_uniform(crate::ir::arena::UniformDecl {
        id: crate::ir::arena::UniformIdentity::mint(),
        default: None,
    });
    let tgy = a.declare_uniform(crate::ir::arena::UniformDecl {
        id: crate::ir::arena::UniformIdentity::mint(),
        default: None,
    });
    let var_lane = a.push_var(0);
    let xi = a.push_unary(OpKind::TruncToInt, var_lane);
    let mask = a.push_lit(crate::ir::Lit::Int((TILE_2D_W - 1) as i32));
    let shift = a.push_lit(crate::ir::Lit::Real(f32::from(TILE_2D_SHIFT)));
    let lx_i = a.push_binary(OpKind::BitAnd, xi, mask);
    let ly_i = a.push_binary(OpKind::Shr, xi, shift);
    let lx = a.push_unary(OpKind::IntToFloat, lx_i);
    let ly = a.push_unary(OpKind::IntToFloat, ly_i);
    let tgx_u = a.push_uniform(tgx);
    let tgy_u = a.push_uniform(tgy);
    let px = a.push_binary(OpKind::Add, tgx_u, lx);
    let py = a.push_binary(OpKind::Add, tgy_u, ly);
    let root = a.push_binary(OpKind::Add, px, py);
    let body = emit(
        a.term(root),
        WideSpec {
            shape: LatticeShape::new([METAL_LANES, 1]),
            lanes,
            tg_base: 0,
            want: Sort::Real,
            product: false,
        },
        Msl {
            arena: &a,
            extent: [37, 11],
            tile: [TILE_2D_W, TILE_2D_H],
            is_2d_tile: true,
        },
    )
    .unwrap();
    assert!(
        body.contains("float(lane)"),
        "expected 128-lane vector:\n{body}"
    );
    assert!(
        body.contains("lane & 15u") && body.contains("lane >> 4u"),
        "expected 16x8 tile store:\n{body}"
    );
    assert!(
        !body.contains("while (true)"),
        "1-row tile needs no sweep loop:\n{body}"
    );

    // Multi-row vertical run (`[128, 4]`): Selection drives the row sweep loop.
    let mut b = ExprArena::new();
    let bx = b.push_var(0);
    let by = b.push_var(1);
    let root_b = b.push_binary(OpKind::Add, bx, by);
    let body_runs = emit(
        b.term(root_b),
        WideSpec {
            shape: LatticeShape::new([METAL_LANES, 4]),
            lanes,
            tg_base: 0,
            want: Sort::Real,
            product: false,
        },
        Msl {
            arena: &b,
            extent: [37, 24],
            tile: [METAL_LANES, 4],
            is_2d_tile: false,
        },
    )
    .unwrap();
    assert!(
        body_runs.contains("float(lane)") && body_runs.contains("while (true)"),
        "expected Selection-driven row sweep over 128 lanes:\n{body_runs}"
    );
}
