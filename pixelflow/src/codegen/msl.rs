//! Portable Metal source generation. Device creation lives in the Metal runtime.
use super::{
    backend::Backend,
    metal_cost::cost_model,
    shader::{Bindings, Sort, Syntax, WideSpec, emit},
};
use crate::ir::Traversal as _;
use crate::ir::{
    ExprArena, ExprId, Kernel,
    arena::BufferDecl,
    bounds,
    kind::{OpKind, OpSet},
};
use crate::search::egraph::decision::SearchModel;
use std::{borrow::Cow, fmt::Write};
type Error = Box<dyn std::error::Error>;
/// Virtual SIMD lane width of the Metal ISA backend (4 Apple Silicon
/// SIMD-groups of 32 threads = 128 thread-per-lane vector).
pub(crate) const METAL_LANES: u32 = 128;
/// Price one product tile. Active dimensions are dispatch arguments.
pub(crate) const TILE: bounds::Axes = bounds::fixed([2 * METAL_LANES, 4]);
/// 2D tile geometry contramapped onto `METAL_LANES` linear lanes (`16 × 8 = 128`).
const TILE_2D_W: u32 = 16;
const TILE_2D_H: u32 = 8;
const TILE_2D_SHIFT: u8 = 4;

#[derive(PartialEq)]
pub(crate) enum Grid {
    Line,
    Frame,
    Product { lanes: u32, tile: [u32; 2] },
}
impl Grid {
    /// The threadgroup layout is part of the linked code. Only the number
    /// of threadgroups changes when the scheduler binds a new extent.
    pub(crate) fn dispatch_geometry(&self) -> ([u32; 2], u32) {
        match self {
            Self::Line => ([METAL_LANES, 1], METAL_LANES),
            Self::Frame => ([TILE_2D_W, TILE_2D_H], METAL_LANES),
            Self::Product { lanes, tile } => (*tile, *lanes),
        }
    }
}

pub(crate) enum Destination {
    Plane,
    Texture,
}

pub(crate) enum Sampling {
    Indices,
    Pixels,
    #[cfg(feature = "schedule-experiment")]
    Reference,
}

pub(crate) struct Metal {
    pub(crate) destination: Destination,
    pub(crate) sort: Sort,
    pub(crate) sampling: Sampling,
}
pub(crate) fn metal_search_model() -> &'static SearchModel {
    static MODEL: std::sync::LazyLock<crate::search::egraph::decision::SearchModel> =
        std::sync::LazyLock::new(|| {
            crate::search::egraph::decision::SearchModel::from_cost_model(cost_model().clone())
        });
    &MODEL
}

// Metal binds 31 buffers. Slots 0 and 1 are reserved for output and uniforms.
const FIRST_INPUT: usize = 2;
const INPUT_LIMIT: usize = 31 - FIRST_INPUT;

pub(crate) enum Input<'a> {
    Capture(Cow<'a, [f32]>),
    Plane(BufferDecl),
}

// Canonical table numbers are shared by frame and tile code. Only their
// physical bindings may change when the combined signature outgrows Metal.
pub(crate) struct Linked<'a> {
    target: &'a Metal,
    pub(crate) inputs: Vec<Input<'a>>,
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

    pub(crate) fn new(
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
    type Program = (String, Grid);
    type Error = Error;
    fn extract_rows(
        &self,
        kernel: &Kernel,
        shape: bounds::Axes,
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
        shape: bounds::Axes,
    ) -> Result<(String, Grid), Error> {
        self.emit_frame(arena, root, shape)
    }
}

impl Metal {
    pub(crate) fn pixels(destination: Destination) -> Self {
        Self {
            sort: Sort::Word,
            sampling: Sampling::Pixels,
            destination,
        }
    }

    pub(crate) fn words() -> Self {
        Self {
            sort: Sort::Word,
            ..Self::indices()
        }
    }

    pub(crate) fn indices() -> Self {
        Self {
            sort: Sort::Real,
            destination: Destination::Plane,
            sampling: Sampling::Indices,
        }
    }
}

impl Linked<'_> {
    fn emit_frame(
        &self,
        arena: &ExprArena,
        root: ExprId,
        shape: bounds::Axes,
    ) -> Result<(String, Grid), Error> {
        let ty = self.target.sort.msl();
        let center_offset = match self.target.sampling {
            Sampling::Indices => None,
            Sampling::Pixels => Some(0.5f32),
            #[cfg(feature = "schedule-experiment")]
            Sampling::Reference => Some(0.5f32),
        };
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
        } else if h == 1 {
            Grid::Line
        } else {
            Grid::Frame
        };
        let ([tile_w, tile_h], lanes) = grid.dispatch_geometry();
        let is_2d_tile = matches!(grid, Grid::Frame);
        let is_product = matches!(grid, Grid::Product { .. });
        let output = match self.target.destination {
            Destination::Plane => format!("device {ty}* out [[buffer(0)]]"),
            Destination::Texture => "texture2d<float, access::write> out [[texture(0)]]".into(),
        };
        let tables = &self.parameters;
        let mut code = format!(
            "#include <metal_stdlib>\nusing namespace metal;\n\
             static inline uint pf_idot(uint acc, uint a, uint b) {{ char4 x = as_type<char4>(a); char4 y = as_type<char4>(b); return as_type<uint>(as_type<int>(acc) + int(x.x)*int(y.x) + int(x.y)*int(y.y) + int(x.z)*int(y.z) + int(x.w)*int(y.w)); }}\n\
             static inline uint pf_udot(uint acc, uint a, uint b) {{ uchar4 x = as_type<uchar4>(a); uchar4 y = as_type<uchar4>(b); return acc + uint(x.x)*uint(y.x) + uint(x.y)*uint(y.y) + uint(x.z)*uint(y.z) + uint(x.w)*uint(y.w); }}\n\
             static inline uint pf_uidot(uint acc, uint a, uint b) {{ uchar4 x = as_type<uchar4>(a); char4 y = as_type<char4>(b); return as_type<uint>(as_type<int>(acc) + int(x.x)*int(y.x) + int(x.y)*int(y.y) + int(x.z)*int(y.z) + int(x.w)*int(y.w)); }}\n\
             "
        );
        let mut entry = format!(
            "kernel void collapse({output}, device const uint* schedule [[buffer(1)]], {tables}uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {{\n"
        );
        entry.push_str("const uint2 extent = uint2(schedule[0], schedule[1]);\n");
        entry.push_str(
            "device const float* u = reinterpret_cast<device const float*>(schedule + 2);\n",
        );
        entry.push_str(&self.aliases);
        entry.push_str(&format!(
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
        let mut px = mapped.push_binary(OpKind::Add, tgx, local_x);
        let mut py = mapped.push_binary(OpKind::Add, tgy, local_y);
        if let Some(half) = center_offset {
            let h_lit = mapped.push_lit(crate::ir::Lit::Real(half));
            px = mapped.push_binary(OpKind::Add, px, h_lit);
            py = mapped.push_binary(OpKind::Add, py, h_lit);
        }
        let mapped_root = mapped.substitute_vars_with(root, &[(0, px), (1, py)]);

        let per_tg_shape = match &grid {
            Grid::Line | Grid::Frame => bounds::fixed([lanes, 1]),
            Grid::Product { tile, .. } => bounds::fixed(*tile),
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
            MslBindings {
                arena: &mapped,
                tile: [tile_w, tile_h],
                is_2d_tile,
                destination: &self.target.destination,
            },
        )?;
        code.push_str(&body.definitions);
        code.push_str(&entry);
        code.push_str(&body.body);
        code.push_str("\n}");

        Ok((code, grid))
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

struct Msl;

struct MslBindings<'a> {
    arena: &'a ExprArena,
    tile: [u32; 2],
    is_2d_tile: bool,
    destination: &'a Destination,
}

impl Syntax for Msl {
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

    fn trunc(value: String) -> String {
        format!("uint(int({value}))")
    }
    fn int_to_float(bits: String) -> String {
        format!("float(as_type<int>({bits}))")
    }
    fn declare(line: usize, sort: Sort) -> String {
        format!("{} v{line}{{}};", sort.msl())
    }
    fn select(cond: String, [no, yes]: [String; 2]) -> String {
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
}

impl Bindings for MslBindings<'_> {
    type Syntax = Msl;
    fn search_model() -> &'static crate::search::egraph::decision::SearchModel {
        metal_search_model()
    }
    fn definition(&self, key: u64, body: &str) -> String {
        let tables: String = (0..self.arena.buffers().len())
            .map(|i| format!(", device const uint* table{i}"))
            .collect();
        format!(
            "static uint kernel_{key}(float arg0, float arg1, device const float* u{tables}) {{\n{body}\n}}\n"
        )
    }
    fn invoke(&self, key: u64, [x, y]: [String; 2]) -> String {
        let tables: String = (0..self.arena.buffers().len())
            .map(|i| format!(", table{i}"))
            .collect();
        format!("kernel_{key}({x}, {y}, u{tables})")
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
        let write = match self.destination {
            Destination::Plane => format!(
                "if (px < extent.x && py < extent.y) {{ out[py * extent.x + px] = {value}; }}"
            ),
            // A drawable supplies its own bounds, including after an aligned
            // viewport is replaced by one with a partial edge group.
            Destination::Texture => format!(
                "if (px < out.get_width() && py < out.get_height()) {{ out.write(unpack_unorm4x8_to_float({value}).bgra, uint2(px, py)); }}"
            ),
        };
        format!("{{ const uint px = {px}; const uint py = {py}; {write} }}")
    }
}

#[cfg(test)]
fn emit_msl(arena: &ExprArena, root: ExprId, sort: Sort) -> String {
    static PLANE: Destination = Destination::Plane;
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
    let dialect = MslBindings {
        arena: &mapped,
        tile: [1, 1],
        is_2d_tile: false,
        destination: &PLANE,
    };
    emit(
        mapped.term(mapped_root),
        WideSpec {
            shape: bounds::fixed([1, 1]),
            lanes: core::num::NonZeroU32::MIN,
            tg_base,
            want: sort,
            product: false,
        },
        dialect,
    )
    .unwrap()
    .body
}

#[test]
fn plane_edges_and_pitch_come_from_the_dispatch() {
    let target = Metal::words();
    let kernel = Kernel::x().add(&Kernel::y()).trunc_to_int().expression();
    let linked = Linked::new(&kernel, &target, None).unwrap();
    let emit = |extent| linked.compile(&kernel, bounds::fixed(extent)).unwrap();
    let (aligned, grid) = emit([32, 16]);
    let (partial, resized) = emit([37, 11]);
    assert_eq!(grid.dispatch_geometry(), resized.dispatch_geometry());
    assert_eq!(aligned, partial);
    assert!(aligned.contains("px < extent.x && py < extent.y"));
    assert!(aligned.contains("out[py * extent.x + px]"));
}

#[test]
fn texture_edges_are_bound_by_the_drawable() {
    let target = Metal {
        sort: Sort::Word,
        sampling: Sampling::Pixels,
        destination: Destination::Texture,
    };
    let kernel = Kernel::x().add(&Kernel::y());
    let linked = Linked::new(&kernel, &target, None).unwrap();
    let emit = |extent| linked.compile(&kernel, bounds::fixed(extent)).unwrap();
    let (aligned, grid) = emit([32, 16]);
    let (partial, resized) = emit([37, 11]);
    assert_eq!(grid.dispatch_geometry(), resized.dispatch_geometry());
    assert_eq!(aligned, partial);
    assert!(aligned.contains("px < out.get_width() && py < out.get_height()"));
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
    static PLANE: Destination = Destination::Plane;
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
            shape: bounds::fixed([METAL_LANES, 1]),
            lanes,
            tg_base: 0,
            want: Sort::Real,
            product: false,
        },
        MslBindings {
            arena: &a,
            tile: [TILE_2D_W, TILE_2D_H],
            is_2d_tile: true,
            destination: &PLANE,
        },
    )
    .unwrap()
    .body;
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
            shape: bounds::fixed([METAL_LANES, 4]),
            lanes,
            tg_base: 0,
            want: Sort::Real,
            product: false,
        },
        MslBindings {
            arena: &b,
            tile: [METAL_LANES, 4],
            is_2d_tile: false,
            destination: &PLANE,
        },
    )
    .unwrap()
    .body;
    assert!(
        body_runs.contains("float(lane)") && body_runs.contains("while (true)"),
        "expected Selection-driven row sweep over 128 lanes:\n{body_runs}"
    );
}

#[test]
fn both_shader_targets_compile_a_fold_without_a_device() {
    let kernel = Kernel::sum_over(7, |i| Kernel::x().add(i).min(&Kernel::y()));
    let mut arena = ExprArena::new();
    let root = arena.splice_term(kernel.term());
    let wgsl = super::wgsl::pixels(&arena, root, &[]).unwrap();
    let target = Metal::indices();
    let (msl, _) = Linked::new(&kernel, &target, None)
        .unwrap()
        .compile(&kernel, bounds::fixed([37, 11]))
        .unwrap();
    assert!(
        msl.contains("kernel void collapse") && msl.contains("min("),
        "{msl}"
    );
    assert!(
        wgsl.contains("@fragment") && wgsl.contains("min("),
        "{wgsl}"
    );
}
