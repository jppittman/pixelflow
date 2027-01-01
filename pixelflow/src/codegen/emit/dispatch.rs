//! Host executable linkage for a selected CPU tier.
#[cfg(feature = "schedule-model")]
pub use crate::codegen::pipeline::compile_rows_with_schedule;
#[path = "executable.rs"]
mod executable;
use super::{CompileError, emit::*, isa};
use crate::ir::kind::{OpKind, OpSet};
pub use executable::{CompiledKernel, Page, StaticKernel};

/// The executable and static traffic counts for one compiled program.
/// [`crate::codegen::lattice::compile`] returns these together for measurement.
pub struct CompileResult {
    /// The executable code.
    pub code: CompiledKernel,
    /// Frame slots minted: every slot a value or block parameter lives in.
    pub spill_count: u64,
    /// The frame's size in bytes, capped at 2 MiB: the encoders address a slot
    /// through a disp32 / imm12.
    pub frame_bytes: u64,
    /// Values computed outside a loop and read inside it: the values that
    /// live to a loop's latch.
    pub hoisted_values: u64,
    /// What was emitted, per scope of the nest — the static half of a cost
    /// model's inputs. Counted, never optimized: see [`EmitTraffic`].
    pub traffic: EmitTraffic,
}

// =============================================================================
// The one place a target decides anything
// =============================================================================

pub(crate) fn supports_half(target: isa::Target, batches: u32) -> bool {
    target.isa() == Isa::Neon && half_batches(batches)
}

static EMISSIONS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// Process-wide number of native machine emissions started, including unsuccessful attempts.
/// For runtime isolation checks, compare snapshots in a dedicated process.
#[must_use]
pub fn emission_count() -> usize {
    EMISSIONS.load(core::sync::atomic::Ordering::Relaxed)
}

impl Link<'_> {
    /// Both AOT and JIT lower a completed schedule. The emitter owns
    /// instruction selection, register allocation and assembly only.
    pub(crate) fn machine<M: Prices + ColumnPrices>(
        self,
        target: isa::Target,
        schedule: crate::codegen::schedule::Ready,
        prices: &M,
    ) -> Result<Machine, CompileError> {
        EMISSIONS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        self.select_machine(target.isa(), schedule, prices)
    }
}

/// Compute the fixed-shape platform cost vector for `target`: its tier's base
/// vector with each enabled optional CPU feature's native price applied.
#[must_use]
fn build_cost_vector(target: isa::Target) -> crate::ir::PlatformCostVector {
    let base = base_cost(target.isa());
    target.features().fold(base, apply_feature_cost)
}

/// Apply the native op cost unlocked by one optional CPU [`Feature`]. Mirrors
/// [`feature_ops`].
const fn apply_feature_cost(
    vec: crate::ir::PlatformCostVector,
    feature: Feature,
) -> crate::ir::PlatformCostVector {
    match feature {
        // `vgf2p8affineqb` computes BitMatXor in one vector instruction.
        Feature::Gfni => vec.with_op(OpKind::BitMatXor, 5),
        // `vpopcntd` computes 16-lane Popcount in one 512-bit vector instruction.
        Feature::Vpopcntdq => vec.with_op(OpKind::Popcount, 3),
        // `sdot`/`udot` accumulate a 4-byte dot product in one instruction.
        // The mixed product has none: `legalize_back` writes it as two signed
        // ones, an exclusive or, a shift and an add (`MixedDot::ThroughSigned`),
        // and this is what those cost.
        Feature::DotProd => vec
            .with_op(OpKind::IDot, 4)
            .with_op(OpKind::UDot, 4)
            .with_op(OpKind::UIDot, 11),
    }
}

/// Fixed-shape platform cost vector for `target` (including any enabled
/// optional CPU features such as GFNI and VPOPCNTDQ).
#[must_use]
pub(crate) fn cost_vector(target: isa::Target) -> &'static crate::ir::PlatformCostVector {
    static VECTORS: [std::sync::OnceLock<crate::ir::PlatformCostVector>; isa::Target::SLOT_COUNT] =
        [const { std::sync::OnceLock::new() }; isa::Target::SLOT_COUNT];
    VECTORS[target.slot_index()].get_or_init(|| build_cost_vector(target))
}

pub(crate) fn native_schedule(target: isa::Target) -> crate::codegen::schedule::Native {
    use crate::codegen::program::XorLayout;
    let xor = match target.isa() {
        Isa::Neon => XorLayout::Nibbles,
        Isa::Avx2 | Isa::Avx512 => XorLayout::Rows,
    };
    crate::codegen::schedule::Native::cpu(native_ops(target), xor)
}

/// The optional word ops `target` has an instruction for: its tier's
/// (its ISA instruction set) and each of its features'.
#[must_use]
pub(crate) fn native_ops(target: isa::Target) -> OpSet {
    let tier = tier_ops(target.isa());
    target.features().map(feature_ops).fold(tier, OpSet::union)
}

impl Machine {
    /// Map the code executable: the JIT's ending. Only for the host's tier.
    pub(crate) fn load(self) -> Result<CompileResult, CompileError> {
        let code = unsafe { executable::CompiledKernel::from_code(&self.code)? };
        Ok(CompileResult {
            code,
            spill_count: self.spill_count,
            frame_bytes: self.frame_bytes,
            hoisted_values: self.hoisted_values,
            traffic: self.traffic,
        })
    }
}
