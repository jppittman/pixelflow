//! One shader dialect for pixel centers and integer lattice coordinates.
use crate::shader::{Dialect, Sort, sample};
use pixelflow_ir::kind::{OpKind, OpSet};
use pixelflow_ir::{ExprArena, ExprId};

/// Guaranteed WebGPU minimum `maxUniformBufferBindingSize` (64 KiB) in `f32` scalars.
pub const MAX_UNIFORM_FLOATS: usize = 65_536 / 4;

/// Number of vertically adjacent samples evaluated per thread when multi-row runs are active.
pub const RUN_ROWS: u32 = 4;

/// Guaranteed WebGPU minimum `maxStorageBuffersPerShaderStage`.
pub const MIN_STORAGE_BUFFERS_PER_SHADER_STAGE: u32 = 8;

/// Feature bit for WebGPU `shader-f16` (`enable f16;`), shared across the `webgpu` WASI bridge.
pub const CAP_SHADER_F16: u32 = 1 << 0;

/// Feature bit for WebGPU `subgroups` (`enable subgroups;`), shared across the `webgpu` WASI bridge.
pub const CAP_SUBGROUPS: u32 = 1 << 1;

/// Feature bit for WebGPU `bgra8unorm-storage`, shared across the `webgpu` WASI bridge.
pub const CAP_BGRA8UNORM_STORAGE: u32 = 1 << 2;

/// Flag ORed into `pf_wg_link`'s `kind` parameter when `args` falls back to `var<storage,read>`.
pub const KIND_ARGS_STORAGE: u32 = 1 << 8;

const FRAGMENT_BODY: &str = r#"@group(0) @binding(1) var<storage,read> tables: array<u32>;

@vertex fn triangle(@builtin(vertex_index) index:u32)->@builtin(position) vec4f {
    let p=array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));
    return vec4f(p[index],0,1);
}
@fragment fn pixels(@builtin(position) xy:vec4f)->@location(0) vec4f {
"#;

/// Addressing mode for the linked scalar argument buffer in WGSL.
///
/// WGSL `var<uniform>` arrays require 16-byte element stride and a compile-time
/// length (`array<vec4f, N>`). Scalars pack four per `vec4f` whenever the argument
/// block fits the guaranteed 64 KiB uniform binding size; larger argument blocks
/// fall back to `var<storage,read> args: array<f32>`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArgsStorage {
    /// Uniform buffer packed as `vec4s` (`>= 1`) four-float vectors.
    Uniform {
        /// Number of `vec4f` elements (`max(1, ceil(floats / 4))`).
        vec4s: usize,
    },
    /// Read-only storage buffer fallback for blocks exceeding [`MAX_UNIFORM_FLOATS`].
    Storage,
}

impl ArgsStorage {
    /// Choose uniform packing when `floats` fits guaranteed uniform capacity, else storage.
    #[must_use]
    pub const fn for_count(floats: usize) -> Self {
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
    pub fn declaration(self, binding: u32) -> String {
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
    pub fn read_slot(self, slot: usize) -> String {
        match self {
            Self::Uniform { .. } => format!("args[{}u][{}u]", slot >> 2, slot & 3),
            Self::Storage => format!("args[{slot}u]"),
        }
    }

    /// Bit flag ORed into `pf_wg_link`'s `kind` parameter so host layout matches the shader.
    #[must_use]
    pub const fn kind_flag(self) -> u32 {
        match self {
            Self::Uniform { .. } => 0,
            Self::Storage => KIND_ARGS_STORAGE,
        }
    }

    /// Whether the argument block uses `var<storage,read>` instead of `var<uniform>`.
    #[must_use]
    pub const fn is_storage(self) -> bool {
        matches!(self, Self::Storage)
    }
}

/// Negotiated WebGPU device capabilities relevant to WGSL shader emission.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WgslCaps {
    /// Device enables WGSL `shader-f16` (`enable f16;`).
    pub shader_f16: bool,
    /// Device enables WGSL `subgroups` (`enable subgroups;`).
    pub subgroups: bool,
    /// Device enables `bgra8unorm-storage` textures.
    pub bgra8unorm_storage: bool,
    /// Negotiated `maxStorageBuffersPerShaderStage` limit (at least [`MIN_STORAGE_BUFFERS_PER_SHADER_STAGE`]).
    pub max_storage_buffers_per_shader_stage: u32,
}

impl Default for WgslCaps {
    fn default() -> Self {
        Self {
            shader_f16: false,
            subgroups: false,
            bgra8unorm_storage: false,
            max_storage_buffers_per_shader_stage: MIN_STORAGE_BUFFERS_PER_SHADER_STAGE,
        }
    }
}

impl WgslCaps {
    /// Decode capabilities reported across the `webgpu` WASI bridge.
    #[must_use]
    pub const fn from_device_caps(feature_bits: u32, max_storage_buffers: u32) -> Self {
        let limit = if max_storage_buffers < MIN_STORAGE_BUFFERS_PER_SHADER_STAGE {
            MIN_STORAGE_BUFFERS_PER_SHADER_STAGE
        } else {
            max_storage_buffers
        };
        Self {
            shader_f16: (feature_bits & CAP_SHADER_F16) != 0,
            subgroups: (feature_bits & CAP_SUBGROUPS) != 0,
            bgra8unorm_storage: (feature_bits & CAP_BGRA8UNORM_STORAGE) != 0,
            max_storage_buffers_per_shader_stage: limit,
        }
    }

    /// Encode optional feature flags into the bitmask shared with `runtime.js`.
    #[must_use]
    pub const fn feature_bits(&self) -> u32 {
        let mut bits = 0;
        if self.shader_f16 {
            bits |= CAP_SHADER_F16;
        }
        if self.subgroups {
            bits |= CAP_SUBGROUPS;
        }
        if self.bgra8unorm_storage {
            bits |= CAP_BGRA8UNORM_STORAGE;
        }
        bits
    }

    /// Enable the `shader-f16` capability (`enable f16;`).
    #[must_use]
    pub const fn with_f16(mut self) -> Self {
        self.shader_f16 = true;
        self
    }

    /// Enable the `subgroups` capability (`enable subgroups;`).
    #[must_use]
    pub const fn with_subgroups(mut self) -> Self {
        self.subgroups = true;
        self
    }

    /// Enable the `bgra8unorm-storage` capability.
    #[must_use]
    pub const fn with_bgra8unorm_storage(mut self) -> Self {
        self.bgra8unorm_storage = true;
        self
    }

    /// Set the negotiated `maxStorageBuffersPerShaderStage` limit (clamped to at least 8).
    #[must_use]
    pub const fn with_max_storage_buffers(mut self, limit: u32) -> Self {
        self.max_storage_buffers_per_shader_stage = if limit < MIN_STORAGE_BUFFERS_PER_SHADER_STAGE
        {
            MIN_STORAGE_BUFFERS_PER_SHADER_STAGE
        } else {
            limit
        };
        self
    }

    /// Emit WGSL `enable` directives for negotiated optional shader extensions.
    #[must_use]
    pub fn directives(&self) -> String {
        let mut out = String::new();
        if self.shader_f16 {
            out.push_str("enable f16;\n");
        }
        if self.subgroups {
            out.push_str("enable subgroups;\n");
        }
        out
    }
}

/// Number of vertically adjacent samples each 2D compute invocation evaluates.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum VerticalRuns {
    /// One sample per invocation.
    #[default]
    Single,
    /// [`RUN_ROWS`] vertically adjacent samples per invocation, hoisting
    /// X-invariant work when the 2D lattice height is a multiple of [`RUN_ROWS`].
    Multi,
}

impl VerticalRuns {
    /// Target rows per 2D compute invocation.
    #[must_use]
    pub const fn rows(self) -> u32 {
        match self {
            Self::Single => 1,
            Self::Multi => RUN_ROWS,
        }
    }
}

/// Explicit WGSL code-generation options independent of build-host platform `cfg`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WgslOptions {
    /// Negotiated WebGPU device capabilities.
    pub caps: WgslCaps,
    /// Vertical run strategy for 2D compute shaders.
    pub runs: VerticalRuns,
}

impl WgslOptions {
    /// Set the negotiated WebGPU capabilities.
    #[must_use]
    pub const fn with_caps(mut self, caps: WgslCaps) -> Self {
        self.caps = caps;
        self
    }

    /// Set the vertical run strategy for compute shaders.
    #[must_use]
    pub const fn with_runs(mut self, runs: VerticalRuns) -> Self {
        self.runs = runs;
        self
    }

    /// Emit a fullscreen triangle + fragment shader using these options.
    pub(super) fn pixels(
        &self,
        arena: &ExprArena,
        root: ExprId,
        tables: &[(u32, u32)],
    ) -> Result<String, Box<dyn std::error::Error>> {
        let dialect = Wgsl::for_arena(
            TableBindings {
                tables,
                planes: &[],
            },
            arena,
        );
        let directives = self.caps.directives();
        let args_decl = dialect.args.declaration(0);
        let shader = sample(arena, root, dialect, Sort::Word)?;
        Ok(format!(
            "{directives}{args_decl}\n{FRAGMENT_BODY}{}\nreturn unpack4x8unorm({});\n}}",
            shader.body, shader.value
        ))
    }
}

#[derive(Clone, Copy)]
pub(super) struct TableBindings<'a> {
    pub(super) tables: &'a [(u32, u32)],
    // Canonical table indices backed by individual storage bindings.
    pub(super) planes: &'a [usize],
}

pub(super) struct Wgsl<'a> {
    tables: &'a [(u32, u32)],
    planes: &'a [usize],
    pub(super) args: ArgsStorage,
}

impl<'a> Wgsl<'a> {
    pub(super) fn for_arena(bindings: TableBindings<'a>, arena: &ExprArena) -> Self {
        Self {
            tables: bindings.tables,
            planes: bindings.planes,
            args: ArgsStorage::for_count(arena.uniforms().len()),
        }
    }
}

/// Fixed-shape platform cost vector for WebGPU (WGSL).
///
/// Reflects portable 32/64-wide GPU subgroup divergence (`branch_cycles = 24`),
/// single-pipeline GPU FMA (`Mul`/`MulAdd = 4`), native SFU `inverseSqrt`,
/// `countOneBits`, and trig/exp ratios, storage-buffer `Gather`, and
/// software-emulated `UAddSat` and table/matrix ops.
pub(crate) const COST_VECTOR: pixelflow_ir::PlatformCostVector =
    pixelflow_ir::PlatformCostVector::NEUTRAL
        .with_op(pixelflow_ir::OpKind::Neg, 1)
        .with_op(pixelflow_ir::OpKind::Abs, 1)
        .with_op(pixelflow_ir::OpKind::Mul, 4)
        .with_op(pixelflow_ir::OpKind::MulAdd, 4)
        .with_op(pixelflow_ir::OpKind::Min, 4)
        .with_op(pixelflow_ir::OpKind::Max, 4)
        .with_op(pixelflow_ir::OpKind::Div, 14)
        .with_op(pixelflow_ir::OpKind::Sqrt, 22)
        .with_op(pixelflow_ir::OpKind::Rsqrt, 14)
        .with_op(pixelflow_ir::OpKind::Recip, 14)
        .with_op(pixelflow_ir::OpKind::Sin, 28)
        .with_op(pixelflow_ir::OpKind::Cos, 28)
        .with_op(pixelflow_ir::OpKind::Tan, 36)
        .with_op(pixelflow_ir::OpKind::Asin, 44)
        .with_op(pixelflow_ir::OpKind::Acos, 44)
        .with_op(pixelflow_ir::OpKind::Atan, 36)
        .with_op(pixelflow_ir::OpKind::Atan2, 36)
        .with_op(pixelflow_ir::OpKind::Exp, 24)
        .with_op(pixelflow_ir::OpKind::Exp2, 24)
        .with_op(pixelflow_ir::OpKind::Ln, 28)
        .with_op(pixelflow_ir::OpKind::Log2, 28)
        .with_op(pixelflow_ir::OpKind::Log10, 28)
        .with_op(pixelflow_ir::OpKind::Pow, 56)
        .with_op(pixelflow_ir::OpKind::IMul, 4)
        .with_op(pixelflow_ir::OpKind::Gather, 18)
        .with_op(pixelflow_ir::OpKind::RawGather, 18)
        .with_op(pixelflow_ir::OpKind::Lookup, 12)
        .with_op(pixelflow_ir::OpKind::RawLookup, 12)
        .with_op(pixelflow_ir::OpKind::Popcount, 2)
        .with_op(pixelflow_ir::OpKind::UAddSat, 3)
        .with_op(pixelflow_ir::OpKind::BitMatXor, 40)
        .with_op(pixelflow_ir::OpKind::BitMatOr, 40)
        .with_branch_cycles(24)
        .with_guard_edge_min_work(0);

#[must_use]
pub(crate) fn cost_vector() -> &'static pixelflow_ir::PlatformCostVector {
    &COST_VECTOR
}

impl Dialect for Wgsl<'_> {
    const NATIVE: OpSet = OpSet::EMPTY.with(OpKind::Popcount);
    const LET: &str = "let ";
    const VAR: &str = "var ";
    const LOOP: &str = "loop {";
    const ROUND: &str = "round";
    const RSQRT: &str = "inverseSqrt";
    const POPCOUNT: &str = "countOneBits";
    const TO_BITS: &str = "bitcast<u32>";
    const TO_REAL: &str = "bitcast<f32>";
    const TO_SIGNED: &str = "bitcast<i32>";
    fn cost_vector() -> &'static pixelflow_ir::PlatformCostVector {
        cost_vector()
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
    fn select(no: String, yes: String, cond: String) -> String {
        format!("select({no},{yes},{cond})")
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
    use pixelflow_ir::OpKind;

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
                a.push_lit(pixelflow_ir::Lit::Int(-9))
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
            assert_eq!(storage.kind_flag(), 0);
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
        assert_eq!(overflow.kind_flag(), KIND_ARGS_STORAGE);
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
            let slot = a.declare_uniform(pixelflow_ir::Uniform::new(i as f32).decl());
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
            last = Some(large.declare_uniform(pixelflow_ir::Uniform::new(1.0).decl()));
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
    fn wgsl_caps_round_trip_and_prepend_enable_directives() {
        let baseline = WgslCaps::default();
        assert_eq!(baseline.feature_bits(), 0);
        assert_eq!(
            baseline.max_storage_buffers_per_shader_stage,
            MIN_STORAGE_BUFFERS_PER_SHADER_STAGE
        );
        assert_eq!(baseline.directives(), "");

        // Host limits below WebGPU's guaranteed minimum clamp to 8.
        let clamped = WgslCaps::from_device_caps(CAP_SUBGROUPS, 4);
        assert!(clamped.subgroups);
        assert!(!clamped.shader_f16);
        assert!(!clamped.bgra8unorm_storage);
        assert_eq!(
            clamped.max_storage_buffers_per_shader_stage,
            MIN_STORAGE_BUFFERS_PER_SHADER_STAGE
        );
        assert_eq!(clamped.directives(), "enable subgroups;\n");

        let full = WgslCaps::default()
            .with_f16()
            .with_subgroups()
            .with_bgra8unorm_storage()
            .with_max_storage_buffers(16);
        assert_eq!(WgslCaps::from_device_caps(full.feature_bits(), 16), full);
        assert_eq!(full.directives(), "enable f16;\nenable subgroups;\n");

        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let root = a.push_unary(OpKind::TruncToInt, x);
        let wgsl = WgslOptions::default()
            .with_caps(full)
            .pixels(&a, root, &[])
            .unwrap();
        assert!(
            wgsl.starts_with("enable f16;\nenable subgroups;\n@group(0) @binding(0) var<uniform>"),
            "{wgsl}"
        );
    }
}
