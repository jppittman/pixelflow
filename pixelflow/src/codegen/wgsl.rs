//! One shader dialect for pixel centers and integer lattice coordinates.
use crate::codegen::shader::{Bindings, Sort, Syntax, WideSpec, emit};
use crate::ir::kind::{OpKind, OpSet};
use crate::ir::{ExprArena, ExprId, LatticeShape};

/// Guaranteed WebGPU minimum `maxUniformBufferBindingSize` (64 KiB) in `f32` scalars.
pub(super) const MAX_UNIFORM_FLOATS: usize = 65_536 / 4;

/// Guaranteed WebGPU minimum `maxStorageBuffersPerShaderStage`.
pub(super) const MIN_STORAGE_BUFFERS_PER_SHADER_STAGE: u32 = 8;

const FRAGMENT_BODY: &str = r#"@group(0) @binding(1) var<storage,read> tables: array<u32>;

@vertex fn triangle(@builtin(vertex_index) index:u32)->@builtin(position) vec4f {
    let p=array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));
    return vec4f(p[index],0,1);
}
@fragment fn pixels(@builtin(position) position:vec4f)->@location(0) vec4f {
    let xy = floor(position.xy);
"#;

/// Addressing mode for the linked scalar argument buffer in WGSL.
///
/// WGSL `var<uniform>` arrays require 16-byte element stride and a compile-time
/// length (`array<vec4f, N>`). Scalars pack four per `vec4f` whenever the argument
/// block fits the guaranteed 64 KiB uniform binding size; larger argument blocks
/// fall back to `var<storage,read> args: array<f32>`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ArgsStorage {
    /// Uniform buffer packed as `vec4s` (`>= 1`) four-float vectors.
    Uniform {
        /// Number of `vec4f` elements (`max(1, ceil(floats / 4))`).
        vec4s: usize,
    },
    /// Read-only storage buffer fallback for blocks exceeding 16,384 floats (`MAX_UNIFORM_FLOATS`).
    Storage,
}

impl ArgsStorage {
    /// Choose uniform packing when `floats` fits guaranteed uniform capacity, else storage.
    #[must_use]
    pub(crate) const fn for_count(floats: usize) -> Self {
        if floats <= MAX_UNIFORM_FLOATS {
            let vec4s = floats.div_ceil(4);
            Self::Uniform {
                vec4s: if vec4s == 0 { 1 } else { vec4s },
            }
        } else {
            Self::Storage
        }
    }

    /// Emit the WGSL `@group(0) @binding(...)` declaration for `args`.
    #[must_use]
    pub(crate) fn declaration(self, binding: u32) -> String {
        match self {
            Self::Uniform { vec4s } => {
                format!("@group(0) @binding({binding}) var<uniform> args: array<vec4f, {vec4s}>;")
            }
            Self::Storage => {
                format!("@group(0) @binding({binding}) var<storage,read> args: array<f32>;")
            }
        }
    }

    /// Emit a WGSL expression reading scalar uniform `slot`.
    #[must_use]
    pub(crate) fn read_slot(self, slot: usize) -> String {
        match self {
            Self::Uniform { .. } => format!("args[{}u][{}u]", slot >> 2, slot & 3),
            Self::Storage => format!("args[{slot}u]"),
        }
    }

    /// Whether the argument block uses `var<storage,read>` instead of `var<uniform>`.
    #[must_use]
    pub(crate) const fn is_storage(self) -> bool {
        matches!(self, Self::Storage)
    }
}

/// Negotiated WebGPU device capabilities consumed by WGSL shader emission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct WgslCaps {
    /// Device enables WGSL `shader-f16` (`enable f16;`).
    pub(crate) shader_f16: bool,
    /// Device enables WGSL `subgroups` (`enable subgroups;`).
    pub(crate) subgroups: bool,
    /// Negotiated `maxStorageBuffersPerShaderStage` limit (at least 8).
    pub(crate) max_storage_buffers_per_shader_stage: u32,
}

impl Default for WgslCaps {
    fn default() -> Self {
        Self {
            shader_f16: false,
            subgroups: false,
            max_storage_buffers_per_shader_stage: MIN_STORAGE_BUFFERS_PER_SHADER_STAGE,
        }
    }
}

impl WgslCaps {
    /// Emit WGSL `enable` directives for negotiated optional shader extensions.
    #[must_use]
    pub(crate) fn directives(&self) -> String {
        let mut out = String::new();
        if self.shader_f16 {
            out.push_str("enable f16;\n");
        }
        if self.subgroups {
            out.push_str("enable subgroups;\n");
        }
        out
    }

    /// Check that the stage's storage-buffer binding count fits the device limit.
    pub(crate) fn validate_storage_bindings(
        &self,
        bindings: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if bindings > self.max_storage_buffers_per_shader_stage as usize {
            return Err(
                "too many WebGPU storage buffer bindings for negotiated device limit".into(),
            );
        }
        Ok(())
    }
}

/// Explicit WGSL code-generation options independent of build-host platform `cfg`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct WgslOptions {
    /// Negotiated WebGPU device capabilities.
    pub(crate) caps: WgslCaps,
}

impl WgslOptions {
    /// Emit a fullscreen triangle + fragment shader using these options.
    pub(super) fn pixels(
        &self,
        arena: &ExprArena,
        root: ExprId,
        tables: &[(u32, u32)],
    ) -> Result<String, Box<dyn std::error::Error>> {
        let mut mapped = arena.clone();
        let tg_base = u64::try_from(mapped.uniforms().len()).expect("wgsl uniform overflow");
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

        let dialect = WgslBindings::with_store(
            TableBindings {
                tables,
                planes: &[],
            },
            arena,
            FragmentStore,
        );
        let storage_bindings = if dialect.args.is_storage() { 2 } else { 1 };
        self.caps.validate_storage_bindings(storage_bindings)?;
        let directives = self.caps.directives();
        let args_decl = dialect.args.declaration(0);
        let super::shader::Module { definitions, body } = emit(
            mapped.term(mapped_root),
            WideSpec {
                shape: LatticeShape::new([1, 1]),
                lanes: core::num::NonZeroU32::MIN,
                tg_base,
                want: Sort::Word,
                product: false,
            },
            dialect,
        )?;
        Ok(format!(
            "{directives}{args_decl}\n{definitions}{FRAGMENT_BODY}{body}\n}}"
        ))
    }
}

#[derive(Clone, Copy)]
pub(super) struct TableBindings<'a> {
    pub(super) tables: &'a [(u32, u32)],
    // Canonical table indices backed by individual storage bindings.
    pub(super) planes: &'a [usize],
}

pub(super) trait WgslTarget {
    fn emit_store(&self, coord: [&str; 2], value: &str) -> String;
}

struct FragmentStore;

impl WgslTarget for FragmentStore {
    fn emit_store(&self, _coord: [&str; 2], value: &str) -> String {
        format!("return unpack4x8unorm({value});")
    }
}

pub(super) struct Wgsl;

pub(super) struct WgslBindings<'a, S> {
    tables: &'a [(u32, u32)],
    planes: &'a [usize],
    buffers: &'a [crate::ir::arena::BufferDecl],
    pub(super) args: ArgsStorage,
    store: S,
}

impl<'a, S> WgslBindings<'a, S> {
    pub(super) fn with_store(bindings: TableBindings<'a>, arena: &'a ExprArena, store: S) -> Self {
        Self {
            tables: bindings.tables,
            planes: bindings.planes,
            buffers: arena.buffers(),
            args: ArgsStorage::for_count(arena.uniforms().len()),
            store,
        }
    }
}

/// Fixed-shape platform cost vector for WebGPU (WGSL).
///
/// Reflects portable 32/64-wide GPU subgroup divergence (`branch_cycles = 24`),
/// single-pipeline GPU FMA (`Mul`/`MulAdd = 4`), native SFU `inverseSqrt`,
/// `countOneBits`, and trig/exp ratios, storage-buffer `Gather`, and
/// software-emulated `UAddSat` and table/matrix ops.
pub(crate) const COST_VECTOR: crate::ir::PlatformCostVector =
    crate::ir::PlatformCostVector::NEUTRAL
        .with_op(crate::ir::OpKind::Neg, 1)
        .with_op(crate::ir::OpKind::Abs, 1)
        .with_op(crate::ir::OpKind::Mul, 4)
        .with_op(crate::ir::OpKind::MulAdd, 4)
        .with_op(crate::ir::OpKind::NegMulAdd, 4)
        .with_op(crate::ir::OpKind::Min, 4)
        .with_op(crate::ir::OpKind::Max, 4)
        .with_op(crate::ir::OpKind::Div, 14)
        .with_op(crate::ir::OpKind::Sqrt, 22)
        .with_op(crate::ir::OpKind::Rsqrt, 14)
        .with_op(crate::ir::OpKind::Recip, 14)
        .with_op(crate::ir::OpKind::Sin, 28)
        .with_op(crate::ir::OpKind::Cos, 28)
        .with_op(crate::ir::OpKind::Tan, 36)
        .with_op(crate::ir::OpKind::Asin, 44)
        .with_op(crate::ir::OpKind::Acos, 44)
        .with_op(crate::ir::OpKind::Atan, 36)
        .with_op(crate::ir::OpKind::Atan2, 36)
        .with_op(crate::ir::OpKind::Exp, 24)
        .with_op(crate::ir::OpKind::Exp2, 24)
        .with_op(crate::ir::OpKind::Ln, 28)
        .with_op(crate::ir::OpKind::Log2, 28)
        .with_op(crate::ir::OpKind::Log10, 28)
        .with_op(crate::ir::OpKind::Pow, 56)
        .with_op(crate::ir::OpKind::IMul, 4)
        .with_op(crate::ir::OpKind::Gather, 18)
        .with_op(crate::ir::OpKind::RawGather, 18)
        .with_op(crate::ir::OpKind::Lookup, 12)
        .with_op(crate::ir::OpKind::RawLookup, 12)
        .with_op(crate::ir::OpKind::Popcount, 2)
        .with_op(crate::ir::OpKind::UAddSat, 3)
        .with_op(crate::ir::OpKind::IDot, 3)
        .with_op(crate::ir::OpKind::UDot, 3)
        .with_op(crate::ir::OpKind::BitMatXor, 40)
        .with_op(crate::ir::OpKind::BitMatOr, 40)
        // `abs(a - b)` and `abs(a) > abs(b)`: WGSL has no single builtin.
        .with_absolute_fusions_as_steps()
        .with_branch_cycles(24)
        .with_guard_edge_min_work(0);

#[must_use]
pub(crate) fn cost_vector() -> &'static crate::ir::PlatformCostVector {
    &COST_VECTOR
}

pub(crate) fn search_model() -> &'static crate::search::egraph::decision::SearchModel {
    use crate::search::egraph::{CostModel, decision::SearchModel};
    static MODEL: std::sync::LazyLock<SearchModel> = std::sync::LazyLock::new(|| {
        SearchModel::from_cost_model(CostModel::from_platform_vector(*cost_vector()))
    });
    &MODEL
}

impl Syntax for Wgsl {
    const NATIVE: OpSet = OpSet::EMPTY
        .with(OpKind::Popcount)
        .with(OpKind::IDot)
        .with(OpKind::UDot);

    const LET: &str = "let ";
    const VAR: &str = "var ";
    const LOOP: &str = "loop {";
    const ROUND: &str = "round";
    const RSQRT: &str = "inverseSqrt";
    const POPCOUNT: &str = "countOneBits";
    const TO_BITS: &str = "bitcast<u32>";
    const TO_REAL: &str = "bitcast<f32>";
    const TO_SIGNED: &str = "bitcast<i32>";
    const CAST_FLOAT: &str = "f32";
    fn dot(kind: crate::codegen::program::DotKind, [acc, a, b]: [String; 3]) -> String {
        match kind {
            crate::codegen::program::DotKind::Signed => {
                format!("bitcast<u32>(bitcast<i32>({acc}) + dot4I8Packed({a}, {b}))")
            }
            crate::codegen::program::DotKind::Unsigned => {
                format!("({acc} + dot4U8Packed({a}, {b}))")
            }
            crate::codegen::program::DotKind::UnsignedSigned => {
                crate::codegen::selection::not_native("an unsigned-signed byte dot product")
            }
        }
    }

    fn trunc(value: String) -> String {
        format!("u32(i32({value}))")
    }
    fn int_to_float(bits: String) -> String {
        format!("f32(bitcast<i32>({bits}))")
    }
    fn declare(line: usize, sort: Sort) -> String {
        let ty = match sort {
            Sort::Real => "f32",
            Sort::Mask => "bool",
            Sort::Word => "u32",
        };
        format!("var v{line}:{ty};")
    }
    fn select(cond: String, [no, yes]: [String; 2]) -> String {
        format!("select({no},{yes},{cond})")
    }
    fn log10(x: String) -> String {
        format!(
            "(log2({x}) * {})",
            crate::codegen::shader::literal(core::f32::consts::LOG10_2)
        )
    }
}

impl<S: WgslTarget> Bindings for WgslBindings<'_, S> {
    type Syntax = Wgsl;
    fn search_model() -> &'static crate::search::egraph::decision::SearchModel {
        search_model()
    }
    fn definition(&self, key: u64, body: &str) -> String {
        format!("fn kernel_{key}(arg0:f32, arg1:f32) -> u32 {{\n{body}\n}}\n")
    }
    fn invoke(&self, key: u64, [x, y]: [String; 2]) -> String {
        format!("kernel_{key}({x}, {y})")
    }
    fn uniform(&self, slot: usize) -> String {
        self.args.read_slot(slot)
    }
    fn gather(&self, slot: usize, index: String) -> String {
        let (start, len) = self.tables[slot];
        if let Some(p) = self.planes.iter().position(|&i| i == slot) {
            return format!("plane{p}[min(u32({index}),{}u)]", len - 1);
        }
        format!("tables[{start}u + min(u32({index}),{}u)]", len - 1)
    }
    fn gather_2d(&self, slot: usize, x: String, y: String) -> String {
        let decl = self.buffers[slot];
        let offset =
            crate::codegen::shader::clamped_2d_index("u32", [decl.width, decl.height], [x, y]);
        let (start, _) = self.tables[slot];
        if let Some(p) = self.planes.iter().position(|&i| i == slot) {
            return format!("plane{p}[{offset}]");
        }
        format!("tables[{start}u + {offset}]")
    }
    fn store(&self, coord: [&str; 2], value: &str) -> String {
        self.store.emit_store(coord, value)
    }
}

pub(super) fn pixels(
    arena: &ExprArena,
    root: ExprId,
    tables: &[(u32, u32)],
) -> Result<String, Box<dyn std::error::Error>> {
    WgslOptions::default().pixels(arena, root, tables)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::OpKind;

    /// The word ops wrap on `u32`, and the three that read a sign do it on
    /// `i32` and come back: WGSL's `min`, `max` and `>>` are the signed ones
    /// there.
    #[test]
    fn a_word_op_is_unsigned_unless_it_reads_the_sign() {
        for (op, spelled) in [
            (OpKind::BitXor, " ^ v"),
            (OpKind::ISub, " - v"),
            (OpKind::IMul, " * v"),
            (OpKind::IMin, "bitcast<u32>(min(bitcast<i32>(v"),
            (OpKind::IMax, "bitcast<u32>(max(bitcast<i32>(v"),
            (OpKind::Sar, "bitcast<u32>(bitcast<i32>(v"),
            (OpKind::UMin, " = min(v"),
        ] {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let left = a.push_unary(OpKind::TruncToInt, x);
            let right = if op == OpKind::Sar {
                a.push_const(3.0)
            } else {
                a.push_lit(crate::ir::Lit::Int(-9))
            };
            let root = a.push_binary(op, left, right);
            let wgsl = pixels(&a, root, &[]).unwrap();
            let body = wgsl.lines().filter(|line| line.contains(spelled));
            assert_eq!(body.count(), 1, "{op:?}: {wgsl}");
        }
    }

    /// WGSL has no bit matrix product, so it arrives as eight products of
    /// words joined by the op that names it.
    #[test]
    fn a_bit_matrix_product_is_word_arithmetic() {
        for (op, join) in [(OpKind::BitMatXor, " ^ v"), (OpKind::BitMatOr, " | v")] {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let word = a.push_unary(OpKind::TruncToInt, x);
            let root = a.push_ternary(op, word, word, word);
            let wgsl = pixels(&a, root, &[]).unwrap();
            let count = |spelled| wgsl.lines().filter(|line| line.contains(spelled)).count();
            assert_eq!(count(" * v"), 8, "{op:?}: {wgsl}");
            assert_eq!(count(join), 7, "{op:?}: {wgsl}");
        }
    }

    /// Uniform buffer sizing obeys WGSL's 16-byte `vec4f` stride and guaranteed
    /// 64 KiB ceiling, falling back to read-only storage only past 16,384 floats.
    #[test]
    fn args_storage_packs_vec4f_uniforms_and_falls_back_past_64kib() {
        for (floats, expected_vec4s) in [
            (0, 1),
            (1, 1),
            (4, 1),
            (5, 2),
            (8, 2),
            (9, 3),
            (MAX_UNIFORM_FLOATS, MAX_UNIFORM_FLOATS / 4),
        ] {
            let storage = ArgsStorage::for_count(floats);
            assert_eq!(
                storage,
                ArgsStorage::Uniform {
                    vec4s: expected_vec4s
                }
            );
            assert!(!storage.is_storage());
            assert_eq!(
                storage.declaration(0),
                format!("@group(0) @binding(0) var<uniform> args: array<vec4f, {expected_vec4s}>;")
            );
        }

        let uniform = ArgsStorage::for_count(9);
        for slot in 0..9 {
            assert_eq!(
                uniform.read_slot(slot),
                format!("args[{}u][{}u]", slot >> 2, slot & 3)
            );
        }

        let overflow = ArgsStorage::for_count(MAX_UNIFORM_FLOATS + 1);
        assert_eq!(overflow, ArgsStorage::Storage);
        assert!(overflow.is_storage());
        assert_eq!(
            overflow.declaration(1),
            "@group(0) @binding(1) var<storage,read> args: array<f32>;"
        );
        assert_eq!(overflow.read_slot(16_384), "args[16384u]");
    }

    #[test]
    fn fragment_shader_uses_packed_vec4f_uniforms_and_falls_back_to_storage() {
        let mut a = ExprArena::new();
        let mut sum = a.push_var(0);
        for i in 0..6 {
            let slot = a.declare_uniform(crate::ir::Uniform::new(i as f32).decl());
            let u = a.push_uniform(slot);
            sum = a.push_binary(OpKind::Add, sum, u);
        }
        let root = a.push_unary(OpKind::TruncToInt, sum);
        let wgsl = pixels(&a, root, &[]).unwrap();
        assert!(
            wgsl.contains("@group(0) @binding(0) var<uniform> args: array<vec4f, 2>;"),
            "{wgsl}"
        );
        for slot in 0..6 {
            let access = format!("args[{}u][{}u]", slot >> 2, slot & 3);
            assert!(wgsl.contains(&access), "missing {access} in {wgsl}");
        }

        // Beyond 64 KiB (16,384 floats), fragment args fall back to read-only storage.
        let mut large = ExprArena::new();
        let x = large.push_var(0);
        let mut last = None;
        for _ in 0..=MAX_UNIFORM_FLOATS {
            last = Some(large.declare_uniform(crate::ir::Uniform::new(1.0).decl()));
        }
        let u = large.push_uniform(last.unwrap());
        let sum = large.push_binary(OpKind::Add, x, u);
        let root = large.push_unary(OpKind::TruncToInt, sum);
        let wgsl = pixels(&large, root, &[]).unwrap();
        assert!(
            wgsl.contains("@group(0) @binding(0) var<storage,read> args: array<f32>;"),
            "{wgsl}"
        );
        assert!(
            wgsl.contains(&format!("args[{MAX_UNIFORM_FLOATS}u]")),
            "{wgsl}"
        );
    }

    #[test]
    fn wgsl_caps_prepend_enable_directives_and_enforce_storage_limits() {
        let baseline = WgslCaps::default();
        assert_eq!(
            baseline.max_storage_buffers_per_shader_stage,
            MIN_STORAGE_BUFFERS_PER_SHADER_STAGE
        );
        assert_eq!(baseline.directives(), "");
        assert!(baseline.validate_storage_bindings(8).is_ok());
        assert!(baseline.validate_storage_bindings(9).is_err());

        let subgroups_only = WgslCaps {
            subgroups: true,
            ..WgslCaps::default()
        };
        assert_eq!(subgroups_only.directives(), "enable subgroups;\n");

        let full = WgslCaps {
            shader_f16: true,
            subgroups: true,
            max_storage_buffers_per_shader_stage: 16,
        };
        assert_eq!(full.directives(), "enable f16;\nenable subgroups;\n");
        assert!(full.validate_storage_bindings(16).is_ok());
        assert!(full.validate_storage_bindings(17).is_err());

        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let root = a.push_unary(OpKind::TruncToInt, x);
        let wgsl = WgslOptions { caps: full }.pixels(&a, root, &[]).unwrap();
        assert!(
            wgsl.starts_with("enable f16;\nenable subgroups;\n@group(0) @binding(0) var<uniform>"),
            "{wgsl}"
        );
    }

    /// WGSL has no builtin for an absolute difference or a comparison of
    /// magnitudes, so each op is written as its meaning: `abs` of the
    /// difference, and the relation between two `abs`.
    #[test]
    fn wgsl_writes_the_absolute_fusions_as_their_meaning() {
        for (op, relation) in [
            (OpKind::AbsLt, "<"),
            (OpKind::AbsLe, "<="),
            (OpKind::AbsGt, ">"),
            (OpKind::AbsGe, ">="),
        ] {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let y = a.push_var(1);
            let zero = a.push_const(0.0);
            let mask = a.push_binary(op, x, y);
            let distance = a.push_binary(OpKind::AbsDiff, x, y);
            let chosen = a.push_ternary(OpKind::If, mask, distance, zero);
            let root = a.push_unary(OpKind::TruncToInt, chosen);
            let wgsl = pixels(&a, root, &[]).expect("wgsl emit");
            let difference = wgsl
                .lines()
                .any(|line| line.contains("abs(") && line.contains(" - "));
            assert!(difference, "expected `abs(a - b)` for AbsDiff in:\n{wgsl}");
            let compared = wgsl.lines().any(|line| {
                line.matches("abs(").count() == 2 && line.contains(&format!(") {relation} abs("))
            });
            assert!(
                compared,
                "expected `abs(a) {relation} abs(b)` for {op:?} in:\n{wgsl}"
            );
        }
    }

    #[test]
    fn wgsl_emits_neg_mul_add_and_bitornot_mask_guard() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let four = a.push_const(4.0);
        let eight = a.push_const(8.0);
        let zero = a.push_const(0.0);
        // `NegMulAdd(x, y, 8.0)` -> `fma(-(x), y, 8.0)` shared across a positive
        // and negative arm (`Lt(x, 4.0)` true arm and `Lt(x, 8.0)` false arm),
        // triggering `BitOrNot` (`|| !`) in `Selector::guard`.
        let shared = a.push_ternary(OpKind::NegMulAdd, x, y, eight);
        let expensive = a.push_unary(OpKind::Sqrt, shared);
        let expensive = a.push_unary(OpKind::Sqrt, expensive);
        let expensive = a.push_unary(OpKind::Sqrt, expensive);
        let c1 = a.push_binary(OpKind::Lt, x, four);
        let c2 = a.push_binary(OpKind::Lt, x, eight);
        let s1 = a.push_ternary(OpKind::If, c1, expensive, zero);
        let s2 = a.push_ternary(OpKind::If, c2, zero, expensive);
        let sum = a.push_binary(OpKind::Add, s1, s2);
        let root = a.push_unary(OpKind::TruncToInt, sum);

        let wgsl = pixels(&a, root, &[]).expect("wgsl emit");
        assert!(
            wgsl.contains("fma(-("),
            "expected WGSL NegMulAdd `fma(-(` in:\n{wgsl}"
        );
        assert!(
            wgsl.contains(" || !"),
            "expected WGSL BitOrNot ` || !` for mixed-polarity demand union in:\n{wgsl}"
        );
    }

    #[test]
    fn wgsl_emits_native_sfu_transcendentals_instead_of_polynomials() {
        use crate::codegen::program::{BinaryTranscendental, UnaryTranscendental};

        for &op in UnaryTranscendental::ALL {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let root = a.push_unary(OpKind::from(op), x);
            let wgsl = pixels(&a, root, &[]).unwrap();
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
                UnaryTranscendental::Log10 => "(log2(",
            };
            assert!(
                wgsl.contains(expected),
                "{op:?} missing {expected}:\n{wgsl}"
            );
            assert!(wgsl.contains("if ("), "{op:?} must stay guarded:\n{wgsl}");
            assert!(
                !wgsl.contains("<< 23u"),
                "{op:?} expanded exp2 poly:\n{wgsl}"
            );
            assert!(
                !wgsl.contains(">> 23u"),
                "{op:?} expanded log2 poly:\n{wgsl}"
            );
            assert!(
                !wgsl.contains("fma("),
                "{op:?} expanded Horner poly:\n{wgsl}"
            );
            if op == UnaryTranscendental::Log10 {
                assert!(
                    !wgsl.contains("log10("),
                    "WGSL has no log10 builtin:\n{wgsl}"
                );
            }
            if matches!(
                op,
                UnaryTranscendental::Atan | UnaryTranscendental::Exp | UnaryTranscendental::Exp2
            ) {
                assert!(
                    wgsl.contains("0x7fffffffu"),
                    "{op:?} NaN guard must use integer bit check immune to fast-math:\n{wgsl}"
                );
            }
        }

        for &op in BinaryTranscendental::ALL {
            let mut a = ExprArena::new();
            let (x, y) = (a.push_var(0), a.push_var(1));
            let root = a.push_binary(OpKind::from(op), y, x);
            let wgsl = pixels(&a, root, &[]).unwrap();
            let expected = match op {
                BinaryTranscendental::Atan2 => "atan2(",
            };
            assert!(
                wgsl.contains(expected),
                "{op:?} missing {expected}:\n{wgsl}"
            );
            assert!(wgsl.contains("if ("), "{op:?} must stay guarded:\n{wgsl}");
            assert!(
                !wgsl.contains("fma("),
                "{op:?} expanded polynomial:\n{wgsl}"
            );
        }

        // Pow emits guarded native log2 + exp2 rather than software polynomials.
        let mut a = ExprArena::new();
        let (x, y) = (a.push_var(0), a.push_var(1));
        let root = a.push_binary(OpKind::Pow, x, y);
        let wgsl = pixels(&a, root, &[]).unwrap();
        assert!(wgsl.contains("log2(") && wgsl.contains("exp2("), "{wgsl}");
        assert!(
            !wgsl.contains("<< 23u") && !wgsl.contains(">> 23u"),
            "{wgsl}"
        );
    }

    #[test]
    fn wgsl_gather_2d_clamps_axes_directly_without_float_row_multiply() {
        use crate::ir::arena::{BufferDecl, BufferIdentity};

        let mut a = ExprArena::new();
        let (x, y) = (a.push_var(0), a.push_var(1));
        let table = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 5,
            height: 3,
        });
        let root = a.push_gather(table, x, y);
        let wgsl = pixels(&a, root, &[(0, 15)]).unwrap();
        assert!(
            wgsl.contains("tables[0u + min(u32(clamp(floor("),
            "expected 2D clamped gather:\n{wgsl}"
        );
        assert!(
            wgsl.contains("),2u) * 5u + min(u32(clamp(floor("),
            "expected integer row stride * 5u + clamped x:\n{wgsl}"
        );
        assert!(
            wgsl.contains("),4u)]"),
            "expected width-1 clamp 4u:\n{wgsl}"
        );
        // No 1D float index arithmetic (`floor(y) * 5.0 + floor(x)`).
        assert!(
            !wgsl.contains(" * 0x1.400000p2f"),
            "unexpected float width multiply:\n{wgsl}"
        );
    }
}
