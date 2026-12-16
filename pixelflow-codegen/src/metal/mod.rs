//! Opt-in, synchronous Metal tabulation of scalar kernels on macOS.
//! The grid covers either single samples or complete vertical runs within tiles.
use crate::guards::{Guards, Region};
use crate::{CompileError, backend::Backend, jit_cache::Schedule};
use pixelflow_ir::{ExprArena, ExprId, ExprNode, Kernel, LatticeShape, Lit, OpKind};
use pixelflow_search::runtime::tiles::{PixelCost, TilePlan};
use std::{
    collections::{HashMap, HashSet},
    ffi::{CStr, CString, c_char, c_void},
    ptr::NonNull,
};

type Error = Box<dyn std::error::Error>;
unsafe extern "C" {
    fn pf_compile(source: *const c_char, message: *mut c_char, capacity: usize) -> *mut c_void;
    fn pf_add_table(handle: *mut c_void, data: *const f32, bytes: usize) -> bool;
    fn pf_release(handle: *mut c_void);
    fn pf_texture(surface: *mut c_void, message: *mut c_char, capacity: usize) -> *mut c_void;
    fn pf_dispatch(
        handle: *mut c_void,
        width: u32,
        height: u32,
        rows: u32,
        args: *const f32,
        bytes: usize,
        target: *mut c_void,
        output: *mut *const c_void,
        seconds: *mut f64,
        message: *mut c_char,
        capacity: usize,
    ) -> bool;
}

const RUN_ROWS: u32 = 4;

enum Grid {
    Frame,
    Runs { tile: [u32; 2], axes: Vec<usize> },
}
impl Grid {
    fn rows(&self) -> u32 {
        match self {
            Self::Frame => 1,
            Self::Runs { .. } => RUN_ROWS,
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

/// A retained Metal view of a platform-owned BGRA IOSurface.
#[derive(Debug)]
pub struct Surface(NonNull<c_void>);

// SAFETY: the retained Metal texture may move between threads. Writes require
// exclusive access to the view and its underlying surface.
unsafe impl Send for Surface {}

impl Surface {
    /// # Safety
    /// Supply a live IOSurface. Keep its storage exclusively available to
    /// Metal during each render, without CPU locks or compositor readers.
    pub unsafe fn new(raw: NonNull<c_void>) -> Result<Self, Error> {
        let mut message = [0u8; DIAGNOSTIC_BYTES];
        // SAFETY: the caller supplies a live IOSurface, retained by the texture.
        let texture =
            unsafe { pf_texture(raw.as_ptr(), message.as_mut_ptr().cast(), message.len()) };
        NonNull::new(texture)
            .map(Self)
            .ok_or_else(|| diagnostic(&message))
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        // SAFETY: pf_texture returned one retained texture.
        unsafe { pf_release(self.0.as_ptr()) }
    }
}

/// Immutable shared storage for a completed scalar tabulation.
#[derive(Default)]
pub struct Plane {
    storage: Option<(Pipeline, NonNull<[f32]>)>,
}

impl Plane {
    /// Borrow the completed output without copying the pixels into host storage.
    #[must_use]
    pub fn buffer(&self) -> &[f32] {
        let Some((_, samples)) = &self.storage else {
            return &[];
        };
        // SAFETY: the pipeline owns this fully initialized Metal buffer.
        // Consuming its program made future dispatches into it impossible.
        unsafe { samples.as_ref() }
    }
}

/// A device pipeline specialized to one lattice and its linked arguments.
pub struct Program<T = f32> {
    output: std::marker::PhantomData<T>,
    pipeline: Pipeline,
    extent: [u32; 2],
    identities: Vec<pixelflow_ir::arena::UniformIdentity>,
    args: Vec<f32>,
}
impl Program {
    /// Demand one complete plane, keeping its shared storage immutable.
    pub fn into_plane(mut self) -> Result<Plane, Error> {
        let samples = NonNull::from(self.collapse()?);
        Ok(Plane {
            storage: Some((self.pipeline, samples)),
        })
    }

    /// Compile a real-valued kernel. Unsupported operations and inputs are errors.
    pub fn compile(kernel: &Kernel, shape: LatticeShape) -> Result<Self, Error> {
        Self::build(
            kernel,
            shape,
            Metal {
                sort: Sort::Real,
                destination: Destination::Plane,
                sampling: Sampling::Indices,
            },
        )
    }
}

impl Program<u32> {
    /// Reference dispatch for schedule comparisons on identical inputs.
    #[cfg(feature = "schedule-experiment")]
    pub fn frame_pixels(kernel: &Kernel, shape: LatticeShape) -> Result<Self, Error> {
        Self::build(
            kernel,
            shape,
            Metal {
                sort: Sort::Word,
                destination: Destination::Plane,
                sampling: Sampling::Reference,
            },
        )
    }

    /// Pixel partition selected by the compiler, if any.
    #[must_use]
    pub fn tile(&self) -> Option<[u32; 2]> {
        match self.pipeline.1 {
            Grid::Frame => None,
            Grid::Runs { tile, .. } => Some(tile),
        }
    }

    /// Compile a packed word kernel sampled at pixel centers.
    pub fn pixels(kernel: &Kernel, shape: LatticeShape) -> Result<Self, Error> {
        Self::build(
            kernel,
            shape,
            Metal {
                sort: Sort::Word,
                destination: Destination::Plane,
                sampling: Sampling::Pixels,
            },
        )
    }
}

impl Program<Surface> {
    /// Compile a BGRA word kernel for direct presentation at pixel centers.
    pub fn bgra(kernel: &Kernel, extent: [u32; 2]) -> Result<Self, Error> {
        Self::build(
            kernel,
            LatticeShape::new(extent),
            Metal {
                sort: Sort::Word,
                sampling: Sampling::Pixels,
                destination: Destination::Texture,
            },
        )
    }

    /// Write the entire surface and wait for completion before returning it.
    pub fn render(&mut self, target: &mut Surface) -> Result<Timings, Error> {
        let mut seconds = 0.;
        self.dispatch(target.0.as_ptr(), Some(&mut seconds))?;
        Ok(Timings {
            execution: std::time::Duration::from_secs_f64(seconds),
        })
    }
}

impl<T> Program<T> {
    fn build(kernel: &Kernel, shape: LatticeShape, metal: Metal) -> Result<Self, Error> {
        let extent = shape.extent();
        let [w, h] = extent;
        if w == 0 || h == 0 || w.checked_mul(h).is_none() {
            return Err("invalid Metal grid for 32-bit output indices".into());
        }
        let plan = &kernel.link_signature().expanded;
        // Metal has 31 buffer slots. Output and uniforms occupy 0 and 1.
        if plan.buffers.len() > 29 {
            return Err("Metal supports up to 29 input tables".into());
        }
        let tile = match metal.sampling {
            Sampling::Pixels => metal.schedule(kernel, shape, &plan.buffers, &plan.uniforms)?,
            Sampling::Indices => None,
            #[cfg(feature = "schedule-experiment")]
            Sampling::Reference => None,
        };
        let pipeline = match tile {
            Some(t) => metal.emit_grid(
                &t.arena,
                t.root,
                shape,
                Grid::Runs {
                    tile: t.tile,
                    axes: t.axes,
                },
            )?,
            None => metal.compile(kernel, shape, &plan.buffers, &plan.uniforms)?,
        };
        for decl in &plan.buffers {
            let (_, data) = kernel
                .buffer_data()
                .find(|(id, _)| *id == decl.id)
                .ok_or_else(|| format!("missing Metal input {:?}", decl.id))?;
            if data.is_empty()
                || decl.width.checked_mul(decl.height) != Some(u32::try_from(data.len())?)
            {
                return Err(format!("invalid Metal table size for {:?}", decl.id).into());
            }
            // SAFETY: the device copies this live slice before returning.
            if !unsafe {
                pf_add_table(
                    pipeline.0.as_ptr(),
                    data.as_ptr(),
                    std::mem::size_of_val(&**data),
                )
            } {
                return Err(format!("Metal allocation failed for {:?}", decl.id).into());
            }
        }
        let args = plan.uniforms.iter().map(|u| u.default).collect();
        Ok(Self {
            output: std::marker::PhantomData,
            pipeline,
            extent,
            args,
            identities: plan.uniforms.iter().map(|u| u.id).collect(),
        })
    }

    /// Rebind a linked argument by identity without recompiling.
    pub fn set(&mut self, uniform: pixelflow_ir::Uniform, value: f32) -> Result<(), Error> {
        let index = self
            .identities
            .iter()
            .position(|id| *id == uniform.identity())
            .ok_or("unknown Metal uniform")?;
        self.args[index] = value;
        Ok(())
    }

    fn dispatch(
        &mut self,
        target: *mut c_void,
        timings: Option<&mut f64>,
    ) -> Result<*const c_void, Error> {
        let [w, h] = self.extent;
        let mut out = std::ptr::null();
        let mut message = [0u8; DIAGNOSTIC_BYTES];
        // Metal requires a nonempty resource even for an unused argument block.
        let args: &[f32] = if self.args.is_empty() {
            &[0.]
        } else {
            &self.args
        };
        // SAFETY: the synchronous call borrows the pipeline and both slices
        // until completion. The checked grid product sizes the output exactly.
        let ok = unsafe {
            pf_dispatch(
                self.pipeline.0.as_ptr(),
                w,
                h,
                self.pipeline.1.rows(),
                args.as_ptr(),
                std::mem::size_of_val(args),
                target,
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
        let ptr = self.dispatch(std::ptr::null_mut(), seconds)?;
        assert!(!ptr.is_null(), "missing shared Metal plane");
        // SAFETY: only f32 and u32 programs have Copy outputs and constructors.
        // The pipeline retains the aligned buffer. Every element was written
        // before completion and the mutable borrow prevents reuse or release.
        Ok(unsafe { std::slice::from_raw_parts(ptr.cast(), (w * h) as usize) })
    }
}

enum Destination {
    Plane,
    Texture,
}

enum Sampling {
    Indices,
    Pixels,
    #[cfg(feature = "schedule-experiment")]
    Reference,
}

struct Metal {
    destination: Destination,
    sort: Sort,
    sampling: Sampling,
}
// Compare work per run, counting Y-independent expressions once per
// thread. Neighboring lanes keep contiguous X addresses on every store.
fn run_cost(plan: &TilePlan, rows: u32) -> u128 {
    let variance = pixelflow_ir::variance::table(plan.arena.dag());
    let costs = pixelflow_search::egraph::CostModel::latency_prior();
    plan.arena
        .nodes()
        .map(|(id, _)| {
            let evaluations = if variance[plan.arena.at(id)].is_invariant_in(1) {
                RUN_ROWS / rows
            } else {
                RUN_ROWS
            };
            u128::from(evaluations) * costs.cost(plan.arena.kind(id)) as u128
        })
        .sum()
}
impl PixelCost for Metal {
    fn frame_cost(&self, frame: &TilePlan) -> u128 {
        run_cost(frame, 1)
    }
    fn tile_cost(&self, tile: &TilePlan) -> Option<u128> {
        // An X strip alone establishes no new reuse along the run.
        (tile.axes.contains(&1) && tile.tile[1].is_multiple_of(RUN_ROWS))
            .then(|| run_cost(tile, RUN_ROWS))
    }
}
impl Backend for Metal {
    type Program = Pipeline;
    type Error = Error;
    fn emit(
        &self,
        arena: &ExprArena,
        root: ExprId,
        shape: LatticeShape,
    ) -> Result<Pipeline, Error> {
        self.emit_grid(arena, root, shape, Grid::Frame)
    }
}

impl Metal {
    fn emit_grid(
        &self,
        arena: &ExprArena,
        root: ExprId,
        shape: LatticeShape,
        grid: Grid,
    ) -> Result<Pipeline, Error> {
        let (arena, root) =
            pixelflow_ir::passes::legalize_front(arena, root).map_err(CompileError::Legalize)?;
        let (arena, root) = pixelflow_ir::passes::legalize_back(&arena, root);
        let ty = self.sort.msl();
        let origin = match self.sampling {
            Sampling::Indices => "0.0f",
            Sampling::Pixels => "0.5f",
            #[cfg(feature = "schedule-experiment")]
            Sampling::Reference => "0.5f",
        };
        let [w, h] = shape.extent();
        let output = match self.destination {
            Destination::Plane => format!("device {ty}* out [[buffer(0)]]"),
            Destination::Texture => "texture2d<float, access::write> out [[texture(0)]]".into(),
        };
        let tables: String = (0..arena.buffers().len())
            .map(|i| format!("device const float* table{i} [[buffer({})]], ", i + 2))
            .collect();
        let mut code = format!(
            "#include <metal_stdlib>\nusing namespace metal;\nkernel void collapse({output}, device const float* u [[buffer(1)]], {tables}uint2 tid [[thread_position_in_grid]]) {{\n"
        );
        let mut scope = HashMap::new();
        let rows = grid.rows();
        let threads = h / rows;
        code.push_str(&format!(
            "if(tid.x >= {w}u || tid.y >= {threads}u) return;\n"
        ));
        match &grid {
            Grid::Frame => code.push_str("const uint2 p=tid;\n"),
            Grid::Runs {
                tile: [tw, th],
                axes,
            } => {
                code.push_str(&format!("const uint2 base=uint2(tid.x,tid.y*{rows}u);\nconst uint2 tile=base/uint2({tw}u,{th}u);\n"));
                // Private quotient arguments come from the grid. User slots
                // retain their original offsets in the device argument block.
                for (id, node) in arena.nodes() {
                    if let ExprNode::Uniform(slot) = node {
                        let i = usize::try_from(slot.0)?;
                        let value = match axes.get(i) {
                            Some(axis) => format!("float(tile[{axis}])"),
                            None => format!("u[{}]", i - axes.len()),
                        };
                        scope.insert((id, Sort::Real), value);
                    }
                }
                code.push_str(&format!("#pragma unroll\nfor(uint row=0;row<{rows}u;++row) {{\nconst uint2 p=base+uint2(0,row);\n"));
            }
        }
        code.push_str(&format!("const float2 xy=float2(p)+{origin};\n"));
        let result = expression(&arena, root, self.sort, &scope, &mut code)?;
        match self.destination {
            Destination::Plane => code.push_str(&format!("out[p.y*{w}u+p.x] = {result};\n}}")),
            Destination::Texture => code.push_str(&format!(
                "out.write(unpack_unorm4x8_to_float({result}).bgra, p);\n}}"
            )),
        }
        if matches!(grid, Grid::Runs { .. }) {
            code.push('}');
        }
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

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Sort {
    Real,
    Mask,
    Word,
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

type Inputs = HashMap<(ExprId, Sort), String>;

/// Each fold iteration has its own values. Only grid bindings survive a
/// change of binder. Declarations can span sibling braces, assignments stay
/// inside the path that demands them.
fn expression(
    arena: &ExprArena,
    id: ExprId,
    want: Sort,
    inputs: &Inputs,
    code: &mut String,
) -> Result<String, Error> {
    let mut scope = Scope {
        inputs,
        guards: Guards::new(),
        definitions: HashMap::new(),
        declarations: String::new(),
    };
    let mut body = String::new();
    let result = emit(arena, (id, want), Region::SCOPE, &mut scope, &mut body)?;
    code.push_str(&scope.declarations);
    code.push_str(&body);
    Ok(result)
}

struct Scope<'a> {
    inputs: &'a Inputs,
    guards: Guards<ExprId>,
    definitions: HashMap<(ExprId, Sort), Vec<(Region, String)>>,
    declarations: String,
}

impl Scope<'_> {
    fn lookup(&self, id: ExprId, sort: Sort, here: Region) -> Option<&String> {
        let key = (id, sort);
        self.inputs.get(&key).or_else(|| {
            // An earlier assignment is available exactly when its path is
            // a prefix of this one. Never speculate a read across masks.
            self.definitions
                .get(&key)?
                .iter()
                .find_map(|(at, name)| (self.guards.enclosing(*at, here) == *at).then_some(name))
        })
    }
}

/// Follow only strict operands. A nested choice always reads its predicate
/// but may skip either arm. A fold body belongs to another binding scope.
fn required(
    arena: &ExprArena,
    root: (ExprId, Sort),
    here: Region,
    scope: &Scope<'_>,
) -> HashSet<(ExprId, Sort)> {
    use ExprNode::*;
    use OpKind as Op;
    let mut pending = vec![root];
    let mut seen = HashSet::new();
    while let Some((id, sort)) = pending.pop() {
        if scope.lookup(id, sort, here).is_some() || !seen.insert((id, sort)) {
            continue;
        }
        match arena.node(id) {
            Ternary(Op::If, mask, ..) => pending.push((mask, Sort::Mask)),
            Reduce { .. } => {}
            Unary(Op::IntToFloat | Op::Float, a) => pending.push((a, Sort::Word)),
            Binary(Op::RawGather, _, index) => pending.push((index, Sort::Real)),
            Binary(Op::Shl | Op::Shr, a, _) => pending.push((a, Sort::Word)),
            Binary(Op::BitAnd | Op::BitOr | Op::IAdd, a, b) => {
                pending.extend([(a, sort), (b, sort)])
            }
            _ => pending.extend(arena.children(id).map(|child| (child, Sort::Real))),
        }
    }
    seen
}

fn emit(
    arena: &ExprArena,
    (id, want): (ExprId, Sort),
    here: Region,
    scope: &mut Scope<'_>,
    code: &mut String,
) -> Result<String, Error> {
    if let Some(name) = scope.lookup(id, want, here) {
        return Ok(name.clone());
    }
    use ExprNode::*;
    use OpKind as Op;
    let name = format!("v{}_{}_{}", id.0, want.msl(), here.0);
    let node = arena.node(id);
    let actual = match node {
        Const(Lit::Mask(_)) | Binary(Op::Lt | Op::Le | Op::Gt | Op::Ge | Op::Eq | Op::Ne, ..) => {
            Sort::Mask
        }
        Unary(Op::TruncToInt | Op::Bits, _) | Binary(Op::Shl | Op::Shr | Op::IAdd, ..) => {
            Sort::Word
        }
        Binary(Op::BitAnd | Op::BitOr, ..) if want == Sort::Word => Sort::Word,
        Binary(Op::BitAnd | Op::BitOr, ..) => Sort::Mask,
        Const(Lit::Real(_)) if want == Sort::Word => Sort::Word,
        Ternary(Op::If, ..) => want,
        _ => Sort::Real,
    };
    if actual != want {
        return Err(format!("Metal expected {want:?} at {id:?}, got {node:?}").into());
    }
    scope
        .declarations
        .push_str(&format!("{} {name};\n", want.msl()));
    scope
        .definitions
        .entry((id, want))
        .or_default()
        .push((here, name.clone()));
    let mut child = |i| emit(arena, (i, Sort::Real), here, scope, code);
    let value = match node {
        Var(0) => "xy.x".into(),
        Var(1) => "xy.y".into(),
        Var(i) => format!("float(i{i})"),
        Uniform(slot) => format!("u[{}]", slot.0),
        Const(Lit::Real(x)) if want == Sort::Word => format!("{}u", x.to_bits()),
        Const(Lit::Real(x)) => format!("as_type<float>({}u)", x.to_bits()),
        Const(Lit::Mask(m)) => m.to_string(),
        Unary(Op::IntToFloat, a) => format!(
            "float(as_type<int>({}))",
            emit(arena, (a, Sort::Word), here, scope, code)?
        ),
        Unary(Op::Float, a) => format!(
            "as_type<float>({})",
            emit(arena, (a, Sort::Word), here, scope, code)?
        ),
        Unary(op, a) => {
            let x = child(a)?;
            match op {
                Op::TruncToInt => format!("uint(int({x}))"),
                Op::Bits => format!("as_type<uint>({x})"),
                Op::Neg => format!("-{x}"),
                Op::Abs => format!("abs({x})"),
                Op::Recip => format!("(1.0f / ({x}))"),
                Op::Sqrt => format!("sqrt({x})"),
                Op::Rsqrt => format!("rsqrt({x})"),
                Op::Floor => format!("floor({x})"),
                Op::Round => format!("rint({x})"),
                Op::Ceil => format!("ceil({x})"),
                _ => return Err(format!("unsupported Metal unary {op:?}").into()),
            }
        }
        Binary(Op::RawGather, buf, idx) => {
            let Buffer(slot) = arena.node(buf) else {
                return Err("Metal gather requires a buffer".into());
            };
            let decl = &arena.buffers()[usize::from(slot.0)];
            let last = u64::from(decl.width) * u64::from(decl.height) - 1;
            format!("table{}[min(uint({}), {last}u)]", slot.0, child(idx)?)
        }
        Binary(op, a, b) if want == Sort::Word => {
            let x = emit(arena, (a, Sort::Word), here, scope, code)?;
            let symbol = match op {
                Op::Shl => "<<",
                Op::Shr => ">>",
                Op::IAdd => "+",
                Op::BitOr => "|",
                Op::BitAnd => "&",
                _ => return Err(format!("unsupported Metal word op {op:?}").into()),
            };
            let y = if matches!(op, Op::Shl | Op::Shr) {
                let Const(Lit::Real(n)) = arena.node(b) else {
                    return Err("expected constant shift".into());
                };
                if !(0.0..32.0).contains(&n) || n.fract() != 0.0 {
                    return Err("invalid shift".into());
                }
                format!("{}u", n as u32)
            } else {
                emit(arena, (b, Sort::Word), here, scope, code)?
            };
            format!("{x} {symbol} {y}")
        }
        Binary(op @ (Op::BitAnd | Op::BitOr), a, b) => {
            let x = emit(arena, (a, Sort::Mask), here, scope, code)?;
            let y = emit(arena, (b, Sort::Mask), here, scope, code)?;
            let symbol = if op == Op::BitAnd { "&&" } else { "||" };
            format!("{x} {symbol} {y}")
        }
        Binary(op, a, b) => {
            let (x, y) = (child(a)?, child(b)?);
            match op {
                Op::Min => format!("min({x},{y})"),
                Op::Max => format!("max({x},{y})"),
                _ => {
                    let symbol = match op {
                        Op::Add => "+",
                        Op::Sub => "-",
                        Op::Mul => "*",
                        Op::Div => "/",
                        Op::Lt => "<",
                        Op::Gt => ">",
                        Op::Le => "<=",
                        Op::Ge => ">=",
                        Op::Eq => "==",
                        Op::Ne => "!=",
                        _ => return Err(format!("unsupported Metal binary {op:?}").into()),
                    };
                    format!("{x} {symbol} {y}")
                }
            }
        }
        Ternary(Op::MulAdd, a, b, c) => format!("fma({},{},{})", child(a)?, child(b)?, child(c)?),
        Ternary(Op::If, m, a, b) => {
            let mask = emit(arena, (m, Sort::Mask), here, scope, code)?;
            // Both arms require these values, e.g. the background in
            // select(mask, mix(ink, alpha, back), back). Emit once here.
            let left = required(arena, (a, want), here, scope);
            let right = required(arena, (b, want), here, scope);
            let mut common: Vec<_> = left.intersection(&right).copied().collect();
            common.sort_unstable_by_key(|(id, sort)| (*id, *sort as u8));
            for (shared, sort) in common {
                emit(arena, (shared, sort), here, scope, code)?;
            }
            let [on_true, on_false] = scope.guards.split(here, m);
            code.push_str(&format!("if ({mask}) {{\n"));
            let yes = emit(arena, (a, want), on_true, scope, code)?;
            code.push_str(&format!("{name}={yes};\n}} else {{\n"));
            let no = emit(arena, (b, want), on_false, scope, code)?;
            code.push_str(&format!("{name}={no};\n}}\n"));
            return Ok(name);
        }
        Reduce {
            fold,
            lo: pixelflow_ir::Bound::Lit(lo),
            hi: pixelflow_ir::Bound::Lit(hi),
            body,
        } if fold.combine_op() == Op::Add => {
            let stride = arena.known_range(id).expect("literal range").stride();
            let i = fold.binder().var();
            code.push_str(&format!(
                "{name}=0.0f;\nfor(uint i{i}={lo}u;i{i}<{hi}u;i{i}+={stride}u) {{\n"
            ));
            let term = expression(arena, body, Sort::Real, scope.inputs, code)?;
            code.push_str(&format!("{name}+={term};\n}}\n"));
            return Ok(name);
        }
        other => return Err(format!("unsupported Metal expression {other:?}").into()),
    };
    code.push_str(&format!("{name}={value};\n"));
    Ok(name)
}

/// Verify the chosen dispatch against the frame and time both on a fixed input.
/// Reports GPU timestamps and synchronous wall times in alternating order.
#[cfg(feature = "schedule-experiment")]
pub fn compare_pixels(name: &str, kernel: &Kernel, shape: LatticeShape) -> Result<(), Error> {
    use std::time::Instant;
    let mut baseline = Program::frame_pixels(kernel, shape)?;
    let mut selected = Program::pixels(kernel, shape)?;
    let tile = selected.tile();
    let expected = baseline.collapse()?;
    let actual = selected.collapse()?;
    if let Some(i) = expected.iter().zip(actual).position(|(a, b)| a != b) {
        return Err(format!(
            "{name} {tile:?} pixel {i}: frame {} selected {}",
            expected[i], actual[i]
        )
        .into());
    }
    let mut samples = [[Vec::new(), Vec::new()], [Vec::new(), Vec::new()]];
    let mut programs = [baseline, selected];
    for round in 0..44 {
        for index in [round % 2, 1 - round % 2] {
            let start = Instant::now();
            let (_, timing) = programs[index].profile()?;
            let wall = start.elapsed();
            if round >= 4 {
                samples[index][0].push(timing.execution);
                samples[index][1].push(wall);
            }
        }
    }
    let medians = samples.map(|pair| {
        pair.map(|mut v| {
            v.sort_unstable();
            v[v.len() / 2]
        })
    });
    eprintln!("Metal {name} {tile:?} frame/selected [GPU, wall] {medians:?}");
    Ok(())
}
