//! Ahead-of-time kernels: a closed [`Kernel`]'s compile, done at build time
//! for every tier, linked into the binary, and made the compile of that
//! kernel again in the process that runs it.
//!
//! **What linked code means.** Nothing new. [`compile`] runs the JIT's own
//! pipeline (`pipeline::rows_machine`) with the target named rather than
//! detected, and emission is a function of the kernel, the shape and the
//! target alone. So the law is: **for one target, linked bytes are the JIT's
//! row entry for the same kernel and shape, byte for byte.**
//! [`crate::codegen::linker::register_static_units`] installs them into
//! [`crate::codegen::linker::LinkRegistry::global`] under that kernel's key. The bytes
//! are the kernel's compile, and the kernel is still the only thing anyone
//! reads:
//! its tables and uniforms are bound by the `Manifold` that runs the code,
//! exactly as for code emitted in-process. There is no second way to run a
//! kernel, and nothing reads the bytes but the CPU.
//!
//! **Why every tier.** The tier is decided at startup by CPUID
//! (docs/codegen/2026-09-22-the-isa-is-decided-at-startup.md), so build time
//! cannot choose one. It emits all of them, and the target's seam
//! (`__static_tiers!`) links the ones its architecture can run.
//!
//! **Why no optional feature.** A binary runs on hosts the build never saw, so each
//! tier's code is emitted for the tier's guaranteed target
//! (`Isa::guaranteed`): it holds no instruction a host of that tier may lack.
//! A process whose own target has a feature runs the linked code all the
//! same, and there the bytes are not the ones its JIT would emit. The values
//! are: the two targets start from one optimized program, and a feature
//! only changes how an op that is exact on every bit pattern is computed.

use std::fmt;

use crate::ir::{Kernel, LatticeShape};

use crate::codegen::error::CompileError;
use crate::codegen::isa::Isa;
use crate::codegen::linker::{
    AbiKind, ExtentSpec, IsaTag, LinkerError, NativeImpl, ObjectArch, ObjectCodeEntry,
    StaticArtifact,
};

/// A tier of linked code: internal representation behind [`LinkedTiers`].
pub(crate) type LinkedTier = (IsaTag, crate::codegen::emit::StaticKernel);

/// Opaque handle to build-time linked native code for a `StaticUnitDesc`.
///
/// Constructed only by `__static_tiers!`. Exposes no tier identity, count,
/// or machine bytes.
#[derive(Clone, Copy)]
pub struct LinkedTiers(&'static [LinkedTier]);

impl fmt::Debug for LinkedTiers {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("LinkedTiers(..)")
    }
}

impl LinkedTiers {
    /// Wrap the target's linked static tiers. Not public API: only
    /// `__static_tiers!` and generated resident tables call this.
    #[doc(hidden)]
    #[must_use]
    pub const fn __from_raw(
        tiers: &'static [(IsaTag, crate::codegen::emit::StaticKernel)],
    ) -> Self {
        Self(tiers)
    }

    #[cfg(test)]
    pub(crate) const fn empty() -> Self {
        Self(&[])
    }

    pub(crate) const fn as_slice(self) -> &'static [LinkedTier] {
        self.0
    }
}

/// A kernel's row entry at one shape, compiled at build time for every tier.
#[derive(Debug)]
pub struct Artifact {
    /// The lattice extent the code's loops run over, `[x, y]`.
    pub extent: [u32; 2],
    /// The compile cache's key for this kernel and shape
    /// ([`key_digest`](crate::codegen::jit_cache::key_digest)): what
    /// [`crate::codegen::linker::LinkRegistry::install_compiled`] checks.
    pub digest: u64,
    /// One `KernelFn` per tier, as position-independent bytes that must be
    /// placed on a 4 KiB boundary.
    pub tiers: Vec<(IsaTag, Vec<u8>)>,
}

impl Artifact {
    /// Pair this AOT artifact's source `kernel` with its portable
    /// [`StaticArtifact`] descriptor (contract + `v1alpha4` wire IR + direct
    /// dependencies).
    #[must_use]
    pub fn to_static_artifact(&self, kernel: &Kernel) -> StaticArtifact {
        StaticArtifact::from_kernel(kernel)
    }

    /// Look up the emitted machine-code bytes for `isa`, if present.
    #[must_use]
    pub fn tier_bytes(&self, isa: IsaTag) -> Option<&[u8]> {
        self.tiers
            .iter()
            .find_map(|(tier, bytes)| (*tier == isa).then_some(bytes.as_slice()))
    }

    /// Extract all tiers compatible with `arch` as [`ObjectCodeEntry`] records
    /// ready for native `.o` emission.
    #[must_use]
    pub fn code_entries(&self, arch: ObjectArch) -> Vec<ObjectCodeEntry> {
        let extent = ExtentSpec::Fixed(self.extent);
        self.tiers
            .iter()
            .filter_map(|(tier, bytes)| {
                let isa = *tier;
                arch.accepts_isa(isa).then(|| ObjectCodeEntry {
                    isa,
                    abi: AbiKind::Collapse,
                    extent,
                    code: bytes.clone(),
                })
            })
            .collect()
    }
}

/// Why a kernel has no ahead-of-time form.
#[derive(Debug)]
pub struct AotError {
    /// The tier whose pipeline refused it.
    pub isa: IsaTag,
    /// What it reported.
    pub error: CompileError,
}

impl fmt::Display for AotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "compiling for {} failed: {:?}",
            Isa::from(self.isa).name(),
            self.error
        )
    }
}

impl std::error::Error for AotError {}

/// Compile `kernel`'s row entry at `extent` for every tier, using only what
/// the tier guarantees.
///
/// The code reads what any compile of `kernel` reads — its tables and
/// uniforms, bound by the `Manifold` that runs it — so nothing but the code
/// and the key it belongs to leaves the build.
///
/// # Errors
///
/// Whatever a tier's pipeline refuses.
///
/// # Panics
///
/// On a zero extent, which has no sample to compute.
pub fn compile(kernel: &Kernel, extent: [u32; 2]) -> Result<Artifact, AotError> {
    let shape = LatticeShape::new(extent);
    let mut search = crate::search::runtime::RowSearch::for_kernel(kernel, shape)
        .with_oracle(crate::codegen::linker::LinkRegistry::global());
    let tiers = Isa::ALL
        .into_iter()
        .map(|isa| {
            let (machine, tables) = crate::codegen::pipeline::rows_machine(
                isa.guaranteed(),
                &mut search,
                &kernel.link_signature().expanded,
            )
            .map_err(|error| AotError {
                isa: IsaTag::from(isa),
                error,
            })?;
            assert_eq!(
                tables,
                kernel.link_signature().expanded.buffers.len(),
                "the row entry reads the tables its link declares"
            );
            Ok((IsaTag::from(isa), machine.code))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Artifact {
        extent,
        digest: crate::codegen::jit_cache::key_digest(kernel, shape),
        tiers,
    })
}

/// Convert a build-time linked tier into a validated [`NativeImpl`] at `extent`.
pub(crate) fn linked_tier_to_native_impl(
    tier: LinkedTier,
    extent: ExtentSpec,
) -> Result<NativeImpl, LinkerError> {
    let (isa, code) = tier;
    code.to_native_impl(isa, extent)
}

/// Identifier for a same-build, host-specific library, including optional CPU features.
#[must_use]
pub(crate) fn host_slot() -> usize {
    crate::codegen::isa::target().slot_index()
}

/// Reconnect one resident entry without copying, mapping or compiling code.
///
/// # Safety
/// The native text and table count must be paired by the same trusted build
/// that emitted the entry. Never link an image supplied at runtime.
#[must_use]
pub unsafe fn resident(
    slot: usize,
    code: crate::codegen::emit::StaticKernel,
    tables: usize,
) -> crate::codegen::emit::CompiledKernel {
    assert_eq!(slot, host_slot(), "incompatible scene CPU target");
    code.compiled(tables)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::emit::native_ops;
    use crate::codegen::isa::{self, Feature, Target};
    use crate::ir::{BitMatrix, Bits, Int, OpKind};

    const MIX: [u32; 2] = [0x9e37_79b1, 0x5bd1_e995];
    const EXTENT: [u32; 2] = [64, 1024];

    /// A word with no pattern, from an index.
    fn mixed(index: u32) -> u32 {
        let spread = index.wrapping_mul(MIX[0]);
        (spread ^ spread >> 15).wrapping_mul(MIX[1])
    }

    /// [`mixed`], as a kernel of an integer-valued index.
    fn mixed_kernel(index: &Kernel) -> Bits {
        let times = |word: Bits, by: u32| word.int().mul(&Int::constant(by as i32)).bits();
        let spread = times(index.trunc_to_int(), MIX[0]);
        times(spread.xor(&spread.shr(15)), MIX[1])
    }

    /// Whose matrix a lane is given.
    #[derive(Clone, Copy, Debug)]
    enum Matrix {
        /// One for each lattice row.
        ByRow,
        /// One for each sample.
        ByLane,
    }

    /// The index of the matrix's first word at `(x, y)`; its second follows.
    fn matrix_index(matrix: Matrix, [x, y]: [u32; 2]) -> u32 {
        match matrix {
            Matrix::ByRow => 2 * y,
            Matrix::ByLane => 2 * (x + EXTENT[0] * y),
        }
    }

    type Product = fn(&BitMatrix, &Bits) -> Bits;

    /// A pseudorandom matrix by a pseudorandom word at every sample.
    fn product_kernel(matrix: Matrix, product: Product) -> Kernel {
        let two = Kernel::constant(2.0);
        let sample = Kernel::x().add(&Kernel::y().mul(&Kernel::constant(EXTENT[0] as f32)));
        let first = match matrix {
            Matrix::ByRow => Kernel::y().mul(&two),
            Matrix::ByLane => sample.mul(&two),
        };
        let second = first.add(&Kernel::constant(1.0));
        let matrix = BitMatrix::from_words([first, second].map(|index| mixed_kernel(&index)));
        product(
            &matrix,
            &mixed_kernel(&sample).xor(&Bits::constant(u32::MAX)),
        )
        .into_kernel()
    }

    /// How many bits of a pseudorandom word are set, at every sample.
    fn count_kernel() -> Kernel {
        let sample = Kernel::x().add(&Kernel::y().mul(&Kernel::constant(EXTENT[0] as f32)));
        mixed_kernel(&sample).popcount().bits().into_kernel()
    }

    /// `kernel`'s row entry for `target`.
    fn emitted(kernel: &Kernel, target: Target) -> crate::codegen::emit::Machine {
        let shape = LatticeShape::new(EXTENT);
        let mut search = crate::search::runtime::RowSearch::new(kernel.term(), shape)
            .with_oracle(crate::codegen::linker::LinkRegistry::global());
        let (machine, _) = crate::codegen::pipeline::rows_machine(
            target,
            &mut search,
            &kernel.link_signature().expanded,
        )
        .expect("the kernel compiles");
        machine
    }

    /// `kernel` at every sample, by its row entry for `target`.
    fn evaluated(kernel: &Kernel, target: Target) -> Vec<u32> {
        let code = emitted(kernel, target).load().expect("maps").code;
        let mut out = vec![0.0f32; (EXTENT[0] * EXTENT[1]) as usize];
        let (uniforms, origin) = ([0.0f32; 1], [0.0f32; 2]);
        let ctx = [uniforms.as_ptr(), origin.as_ptr()];
        // SAFETY: the kernel reads no table and declares no uniform, the
        // origin is two floats, and `out` holds the extent at a pitch of its
        // width.
        unsafe { code.call(ctx.as_ptr(), out.as_mut_ptr(), EXTENT[0] as usize) };
        out.into_iter().map(f32::to_bits).collect()
    }

    const XOR: (Product, fn(u32, u32) -> u32) = (BitMatrix::xor_of_ands, |a, b| a ^ b);
    const OR: (Product, fn(u32, u32) -> u32) = (BitMatrix::or_of_ands, |a, b| a | b);

    /// Every target of [`isa::runnable_here`] computes both products as they
    /// are defined: bit `r` of a byte joins, over `c`, the matrix's entry
    /// `(r, c)` and the byte's bit `c`. A thousand pseudorandom matrices the
    /// lanes share and sixty-five thousand they do not, each by random words.
    /// The targets without GFNI are the word expansion, so this holds
    /// the instruction to it and both to the definition.
    #[test]
    fn every_target_computes_the_bit_matrix_products() {
        for matrix in [Matrix::ByRow, Matrix::ByLane] {
            for (rule, (product, join)) in [("xor", XOR), ("or", OR)] {
                let kernel = product_kernel(matrix, product);
                let expected: Vec<u32> = (0..EXTENT[1])
                    .flat_map(|y| (0..EXTENT[0]).map(move |x| [x, y]))
                    .map(|at @ [x, y]| {
                        let first = matrix_index(matrix, at);
                        let columns = u64::from(mixed(first)) | u64::from(mixed(first + 1)) << 32;
                        let operand = !mixed(x + EXTENT[0] * y);
                        (0..32)
                            .filter(|bit| operand >> bit & 1 == 1)
                            .fold(0, |sum, bit| {
                                let (byte, column) = (bit / 8, bit % 8);
                                let picked = (columns >> (8 * column)) as u32 & 0xff;
                                join(sum, picked << (8 * byte))
                            })
                    })
                    .collect();
                for target in isa::runnable_here() {
                    let got = evaluated(&kernel, target);
                    assert!(got == expected, "{rule}, {matrix:?}, {target}");
                }
            }
        }
    }

    /// Every target of [`isa::runnable_here`] counts bits as Rust does, by
    /// `vpopcntd` or by the word expansion.
    #[test]
    fn every_target_counts_bits() {
        let expected: Vec<u32> = (0..EXTENT[0] * EXTENT[1])
            .map(|sample| mixed(sample).count_ones())
            .collect();
        for target in isa::runnable_here() {
            assert!(evaluated(&count_kernel(), target) == expected, "{target}");
        }
    }

    /// Whether `code` holds `vgf2p8affineqb` between registers, under either
    /// prefix: map `0F3A`, `66`, `W1`, opcode `CE`.
    fn holds_an_affine(code: &[u8]) -> bool {
        const MAP_0F3A: u8 = 3;
        let w1_66 = |byte: u8| byte & 0x83 == 0x81;
        let vex = code
            .windows(4)
            .any(|w| w[0] == 0xc4 && w[1] & 0x1f == MAP_0F3A && w1_66(w[2]) && w[3] == 0xce);
        let evex = code
            .windows(5)
            .any(|w| w[0] == 0x62 && w[1] & 0x0f == MAP_0F3A && w1_66(w[2]) && w[4] == 0xce);
        vex || evex
    }

    /// Whether `code` holds `vpopcntd zmm, zmm`: llvm-mc's
    /// `62 f2 7d 48 55 c2`, with the bits that name registers left out.
    fn holds_a_popcnt(code: &[u8]) -> bool {
        code.windows(6).any(|w| {
            w[0] == 0x62 && w[1] & 0x0f == 2 && w[2..5] == [0x7d, 0x48, 0x55] && w[5] >= 0xc0
        })
    }

    type Holds = fn(&[u8]) -> bool;

    /// Each kernel an optional feature may serve, by the op it computes, the
    /// feature that does, and the search for its instruction. GFNI serves only
    /// the XOR product.
    fn dot_kernel(op: OpKind) -> Kernel {
        let mut a = crate::ir::ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let acc = a.push_unary(OpKind::Bits, x);
        let lhs = a.push_unary(OpKind::Bits, y);
        let rhs = a.push_unary(OpKind::Bits, x);
        let dot = a.push_ternary(op, acc, lhs, rhs);
        let root = a.push_unary(OpKind::Float, dot);
        Kernel::from_parts(a, root)
    }

    fn holds_neon_dot(code: &[u8], opcode: u32) -> bool {
        const MASK: u32 = 0xFFE0_FC00;
        code.as_chunks::<4>()
            .0
            .iter()
            .any(|&word| (u32::from_le_bytes(word) & MASK) == opcode)
    }

    fn holds_sdot(code: &[u8]) -> bool {
        holds_neon_dot(code, 0x4E80_9400)
    }

    fn holds_udot(code: &[u8]) -> bool {
        holds_neon_dot(code, 0x6E80_9400)
    }

    fn served() -> Vec<(OpKind, Kernel, Option<Feature>, Holds)> {
        let affine: Holds = holds_an_affine;
        let mut cases = vec![
            (
                OpKind::Popcount,
                count_kernel(),
                Some(Feature::Vpopcntdq),
                holds_a_popcnt as _,
            ),
            (
                OpKind::IDot,
                dot_kernel(OpKind::IDot),
                Some(Feature::DotProd),
                holds_sdot as _,
            ),
            (
                OpKind::UDot,
                dot_kernel(OpKind::UDot),
                Some(Feature::DotProd),
                holds_udot as _,
            ),
            (
                OpKind::UIDot,
                dot_kernel(OpKind::UIDot),
                Some(Feature::DotProd),
                holds_sdot as _,
            ),
        ];
        for matrix in [Matrix::ByRow, Matrix::ByLane] {
            let [xor, or] = [XOR.0, OR.0].map(|product| product_kernel(matrix, product));
            cases.push((OpKind::BitMatXor, xor, Some(Feature::Gfni), affine));
            cases.push((OpKind::BitMatOr, or, None, affine));
        }
        cases
    }

    /// Linked code runs on hosts the build never saw, so it holds no
    /// instruction beyond its tier's guarantee, whatever this host has. A
    /// target holds a feature's instruction exactly when it has the feature
    /// that serves the kernel, so the search is not vacuous.
    #[test]
    fn an_optional_instruction_is_emitted_only_for_a_target_with_its_feature() {
        for (op, kernel, feature, holds) in served() {
            for (isa, code) in compile(&kernel, EXTENT).expect("compiles").tiers {
                assert!(!holds(&code), "{op:?} linked for {isa:?}");
            }
            for (_, name) in isa::PROFILES {
                let target = Target::parse(name).expect("a target");
                let has = target.features().any(|has| Some(has) == feature);
                let code = emitted(&kernel, target).code;
                assert_eq!(holds(&code), has, "{op:?} for {target}");
            }
        }
    }

    /// Every op a feature adds is one [`served`] emits, so the test above
    /// reaches its encoder for each profile on any host. Without it, an op
    /// marked native with no encoder panics first on a CPU with the feature.
    #[test]
    fn every_op_a_feature_adds_is_emitted_by_a_test() {
        let cases = served();
        for (_, name) in isa::PROFILES {
            let target = Target::parse(name).expect("a target");
            let guaranteed = native_ops(target.isa().guaranteed());
            for op in native_ops(target).iter() {
                let tested = cases.iter().any(|&(case, ..)| case == op);
                assert!(guaranteed.contains(op) || tested, "{op:?} on {target}");
            }
        }
    }

    /// Whether `code` holds a NEON 1-register `TBL Vd.16B, {Vn.16B}, Vm.16B`:
    /// fixed bits `0100_1110_000m_mmmm_0000_00nn_nnnd_dddd`.
    fn holds_neon_tbl(code: &[u8]) -> bool {
        const MASK: u32 = 0xFFE0_FC00;
        const OPCODE: u32 = 0x4E00_0000;
        code.as_chunks::<4>()
            .0
            .iter()
            .any(|&w| u32::from_le_bytes(w) & MASK == OPCODE)
    }

    /// On NEON, a lane-invariant product (`ByRow`) compiles to `TBL` nibble
    /// lookups, while a per-lane `BitMatOr` (`ByLane`) and `BitMatXor` lower to
    /// word arithmetic.
    #[test]
    fn neon_bitmat_uses_tbl_only_when_matrix_is_lane_invariant() {
        for (matrix, product, uses_tbl) in [
            (Matrix::ByRow, OR.0, true),
            (Matrix::ByLane, OR.0, false),
            (Matrix::ByRow, XOR.0, true),
            (Matrix::ByLane, XOR.0, false),
        ] {
            let kernel = product_kernel(matrix, product);
            let code = emitted(&kernel, Isa::Neon.guaranteed()).code;
            assert_eq!(holds_neon_tbl(&code), uses_tbl, "{matrix:?}");
        }
    }

    /// The law: for one target, linked bytes are the JIT's. The process's own
    /// target is its tier's guaranteed one unless it has an optional feature,
    /// and then only a kernel the feature serves is emitted differently.
    #[test]
    fn linked_bytes_are_the_jits_for_the_same_target() {
        let shape = LatticeShape::new(EXTENT);
        let running = isa::target();
        for (_, kernel, feature, _) in served() {
            let jit = crate::codegen::jit_cache::compile(&kernel, shape).expect("compiles");
            let linked = compile(&kernel, EXTENT).expect("compiles").tiers;
            let (_, linked) = linked
                .into_iter()
                .find(|&(isa, _)| isa == IsaTag::from(running.isa()))
                .expect("every tier is emitted");
            assert!(jit.kernel.as_bytes() == emitted(&kernel, running).code);
            let differs = running.features().any(|has| Some(has) == feature);
            assert_eq!(jit.kernel.as_bytes() != linked, differs);
        }
    }
}
