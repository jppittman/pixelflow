//! Pre-release `v1alpha5` KernelRef ABI and host discovery types.
//!
//! This module defines the explicit, versioned binary and semantic interface
//! between PixelFlow's IR, static/dynamic linkers, AOT `.o`/`.a`/`.so`/`.dylib`
//! artifacts, and host FFI callers (`docs/compiler/2026-12-26-kernel-ref-abi.md`).
//!
//! ## Release-switch versioning
//!
//! [`ABI_VERSION`] is currently `AbiVersion { major: 1, stage: AbiStage::Alpha(5) }`
//! (`v1alpha5`). Exact version equality is enforced at every wire and C-ABI
//! boundary:
//! - During `Alpha(n)`, breaking schema changes bump `n` and reject older alpha
//!   artifacts loudly with [`LinkerError::VersionMismatch`].
//! - Flipping [`ABI_VERSION`] to `AbiStage::Stable` changes its encoded
//!   [`ABI_VERSION_TAG`] automatically, invalidating all pre-release artifacts
//!   and freezing the `v1` binary layout.
//!
//! Pure data: zero `target_arch`/`target_os` checks.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;
use core::hash::{Hash, Hasher};

use crate::ir::arena::{Axis, BindingStage, BufferDecl, ExprArena, UniformDecl};
use crate::ir::dag::{Node, SideTable};
use crate::ir::expr::ExprData;
use crate::ir::fold::FoldHeader;
use crate::ir::kernel::Kernel;
use crate::ir::key::{KernelKey, fnv1a64};
use crate::ir::kind::{OpKind, OpMap};
use crate::ir::lit::Lit;
use crate::ir::operations::{OperationMatrix, OperationSummary, ROWS};
use crate::ir::term::Term;
use crate::ir::variance::{self, Variance};

/// 4-byte magic prefix for PixelFlow linker wire envelopes (`"PFLK"`).
pub const ABI_MAGIC: [u8; 4] = *b"PFLK";

/// Exported C symbol name for the active [`CManifest`] in `.o`/`.so`/`.dylib` artifacts.
///
/// On Mach-O, object writers prepend `_` automatically so `dlsym(handle, MANIFEST_SYMBOL)`
/// resolves directly to this symbol.
pub const MANIFEST_SYMBOL: &str = "pixelflow_manifest_v1alpha5";

/// Required byte alignment for every emitted native [`KernelFn`] code blob
/// (4 KiB, required by AArch64 `AdrpAdd` constant-pool page-delta patching).
pub const KERNEL_CODE_ALIGN: usize = 4096;

/// Bit 0 of [`ExternalKernelDesc::flags`]: `.pixelflow` payload carries a
/// Static-Link wire IR body.
pub const FLAG_HAS_IR_BODY: u32 = 1 << 0;

/// Bit 1 of [`ExternalKernelDesc::flags`]: `.pixelflow` payload carries a
/// sparse [`CostMatrix`].
pub const FLAG_HAS_COST_MATRIX: u32 = 1 << 1;

/// Bit 2 of [`ExternalKernelDesc::flags`]: `.pixelflow` payload carries a
/// non-empty spatial [`Factorization`].
pub const FLAG_HAS_FACTORIZATION: u32 = 1 << 2;

/// Bit distinguishing pre-release alpha tags from stable tags in the compact
/// `u32` ABI version encoding.
const ALPHA_STAGE_BIT: u32 = 0x8000;

/// SplitMix64 finalizer constants for avalanching 64-bit FNV-1a digests.
const MIX_ODD_A: u64 = 0xbf58_476d_1ce4_e5b9;
const MIX_ODD_B: u64 = 0x94d0_49bb_1331_11eb;
const MIX_SHIFT_A: u32 = 30;
const MIX_SHIFT_B: u32 = 27;
const MIX_SHIFT_C: u32 = 31;

/// SplitMix64 finalizer used to avalanche 64-bit FNV-1a digests.
#[must_use]
const fn mix64(mut h: u64) -> u64 {
    h ^= h >> MIX_SHIFT_A;
    h = h.wrapping_mul(MIX_ODD_A);
    h ^= h >> MIX_SHIFT_B;
    h = h.wrapping_mul(MIX_ODD_B);
    h ^= h >> MIX_SHIFT_C;
    h
}

/// Pre-release vs. frozen release stage of the KernelRef ABI.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AbiStage {
    /// Pre-release alpha iteration `n` (`1..=0x7FFF`). Breaking changes are
    /// allowed by bumping `n`; exact match is enforced.
    Alpha(u16),
    /// Frozen stable release for the major version.
    Stable,
}

/// Version identifier for the PixelFlow KernelRef ABI.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AbiVersion {
    /// Major ABI version (e.g. `1`).
    pub major: u16,
    /// Release stage (`Alpha(1)` for `v1alpha1`, `Stable` for `v1`).
    pub stage: AbiStage,
}

impl AbiVersion {
    /// Encode this version into a compact `u32` tag for `#[repr(C)]` headers
    /// and wire envelopes.
    ///
    /// Layout: `(major << 16) | stage_bits`, where `Stable` uses `0x0000` and
    /// `Alpha(n)` uses `0x8000 | (n & 0x7FFF)`. Flipping `Alpha(1)` to
    /// `Stable` changes the tag from `0x0001_8001` to `0x0001_0000`.
    #[must_use]
    pub const fn to_u32(self) -> u32 {
        let low = match self.stage {
            AbiStage::Stable => 0,
            AbiStage::Alpha(n) => ALPHA_STAGE_BIT | ((n as u32) & 0x7FFF),
        };
        ((self.major as u32) << 16) | low
    }

    /// Decode a compact `u32` tag back into an [`AbiVersion`], or `None` if
    /// reserved stage bits are set or `Alpha(0)` is encoded.
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        let major = (raw >> 16) as u16;
        let low = raw & 0xFFFF;
        if low == 0 {
            return Some(Self {
                major,
                stage: AbiStage::Stable,
            });
        }
        if (low & ALPHA_STAGE_BIT) != 0 {
            let alpha = (low & 0x7FFF) as u16;
            if alpha == 0 {
                return None;
            }
            return Some(Self {
                major,
                stage: AbiStage::Alpha(alpha),
            });
        }
        None
    }

    /// Verify that `found` matches `self` exactly.
    ///
    /// # Errors
    ///
    /// Returns [`LinkerError::VersionMismatch`] if `found != self`.
    pub const fn check(self, found: Self) -> Result<(), LinkerError> {
        if self.to_u32() == found.to_u32() {
            Ok(())
        } else {
            Err(LinkerError::VersionMismatch {
                expected: self,
                found_raw: found.to_u32(),
            })
        }
    }

    /// Verify that a raw wire or C-ABI `u32` version tag matches `self`
    /// exactly.
    ///
    /// # Errors
    ///
    /// Returns [`LinkerError::VersionMismatch`] if `found_raw != self.to_u32()`.
    pub const fn check_u32(self, found_raw: u32) -> Result<(), LinkerError> {
        if self.to_u32() == found_raw {
            Ok(())
        } else {
            Err(LinkerError::VersionMismatch {
                expected: self,
                found_raw,
            })
        }
    }
}

impl fmt::Display for AbiVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.stage {
            AbiStage::Alpha(n) => write!(f, "v{}alpha{n}", self.major),
            AbiStage::Stable => write!(f, "v{}", self.major),
        }
    }
}

/// Active ABI version: `v1alpha5`. `v1alpha2` came when
/// `CostMatrixEntry::count` widened from `u32` to `u128` to match
/// `OperationMatrix`; `v1alpha3` when a uniform's schema, its canonical node
/// and the object metadata gained the set of values it admits. Bytes written
/// before that hold no such field, and read as the new layout they would be
/// taken apart at the wrong offsets, so they are refused by version.
///
/// `v1alpha4` came when a signature's range began to name every sort. Before
/// it, a kernel whose root was a word op outside `IAdd`, the shifts, `Bits`
/// and `TruncToInt`, an `If`, a `BitAnd`/`BitOr`, a fold or a reference was
/// signed `Real` whatever it produced. The range is hashed into
/// [`PortableKey`], which is the name a `Ref` crosses a link by, so the same
/// kernel has a different key on each side of the change and the two are
/// kept apart by version.
///
/// `v1alpha5` adds spatial Ashenhurst–Curtis [`Factorization`] to [`Contract`]
/// and the `.pixelflow` metadata layout (`FLAG_HAS_FACTORIZATION`).
///
/// Flipping `stage` to [`AbiStage::Stable`] is the single release switch that
/// promotes the ABI to frozen `v1` and rejects all pre-release artifacts.
pub const ABI_VERSION: AbiVersion = AbiVersion {
    major: 1,
    stage: AbiStage::Alpha(5),
};

/// Compact `u32` representation of [`ABI_VERSION`] for `#[repr(C)]` descriptors.
pub const ABI_VERSION_TAG: u32 = ABI_VERSION.to_u32();

/// External C-ABI calling convention for a collapsed native kernel.
///
/// One signature on every target, because the loop nest, the coordinates, and
/// the lane width are all inside the emitted code:
///
/// - `ctx`: a valid read-only pointer table (`[uniforms]` or
///   `[uniforms, tables_dir]`) live for the duration of the call
///   (`rdi` under SysV, `x0` under AAPCS64).
/// - `out`: a writable dense output plane of at least `height * width`
///   `f32` elements (`rsi` / `x1`).
///
/// # Safety
///
/// Callers must uphold the pointer validity, alignment, and extent bounds above.
pub type KernelFn = unsafe extern "C" fn(ctx: *const *const f32, out: *mut f32);

/// Target CPU ISA tag carried by native realizations and C descriptors.
///
/// Pure data: host ISA detection lives in `crate::codegen::isa`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IsaTag {
    /// x86-64 AVX2 + FMA.
    Avx2 = 1,
    /// x86-64 AVX-512F.
    Avx512 = 2,
    /// AArch64 NEON.
    Neon = 3,
}

impl IsaTag {
    /// Decode from its C-ABI byte representation.
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Avx2),
            2 => Some(Self::Avx512),
            3 => Some(Self::Neon),
            _ => None,
        }
    }

    /// Whether a host running `self` can execute machine code emitted for `code_isa`.
    #[must_use]
    pub const fn can_execute(self, code_isa: Self) -> bool {
        matches!(
            (self, code_isa),
            (Self::Avx2, Self::Avx2)
                | (Self::Avx512, Self::Avx512 | Self::Avx2)
                | (Self::Neon, Self::Neon)
        )
    }
}

/// Calling-convention kind for a native realization.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AbiKind {
    /// Whole-lattice C ABI: `KernelFn(ctx, out)`.
    Collapse = 1,
    /// Reserved (L5): internal SIMD-batch kernel-to-kernel call ABI.
    BatchCall = 2,
}

impl AbiKind {
    /// Decode from its C-ABI byte representation.
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Collapse),
            2 => Some(Self::BatchCall),
            _ => None,
        }
    }
}

/// Lattice extent specialization for a native realization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExtentSpec {
    /// Specialized for a fixed `[width, height]` lattice extent.
    Fixed([u32; 2]),
    /// Runtime-dynamic extent passed via `ctx` (reserved).
    Dynamic,
}

impl ExtentSpec {
    /// C-ABI discriminant for [`Self::Fixed`].
    pub const KIND_FIXED: u8 = 0;
    /// C-ABI discriminant for [`Self::Dynamic`].
    pub const KIND_DYNAMIC: u8 = 1;

    /// Convert to `(extent_kind, extent)` for [`CEntryPoint`].
    #[must_use]
    pub const fn to_c(self) -> (u8, [u32; 2]) {
        match self {
            Self::Fixed(ext) => (Self::KIND_FIXED, ext),
            Self::Dynamic => (Self::KIND_DYNAMIC, [0, 0]),
        }
    }

    /// Decode from [`CEntryPoint`]'s `(extent_kind, extent)` fields.
    #[must_use]
    pub const fn from_c(kind: u8, extent: [u32; 2]) -> Option<Self> {
        match kind {
            Self::KIND_FIXED => Some(Self::Fixed(extent)),
            Self::KIND_DYNAMIC if extent[0] == 0 && extent[1] == 0 => Some(Self::Dynamic),
            _ => None,
        }
    }
}

/// Portable 64-bit structural + ABI identity of a kernel unit.
///
/// Unlike [`crate::ir::KernelKey`], `PortableKey` never hashes
/// process-local minted [`BufferIdentity`](crate::ir::arena::BufferIdentity)
/// or [`UniformIdentity`](crate::ir::arena::UniformIdentity) values: it
/// digests the ABI version, typed signature, canonical node stream (with
/// callees named by their own `PortableKey`), buffer extents, and uniform
/// defaults/sorts.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct PortableKey(u64);

impl PortableKey {
    pub(super) fn of_ref(r: &crate::ir::KernelRef) -> Self {
        r.import().map_or_else(
            || Contract::from_kernel(r.kernel()).portable_key,
            Self::from_bits,
        )
    }

    /// Construct from raw digest bits.
    #[must_use]
    pub const fn from_bits(bits: u64) -> Self {
        Self(bits)
    }

    /// Return the underlying 64-bit digest.
    #[must_use]
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// Derive a stable portable key from the ABI version, typed signature, and
    /// canonical node stream (where `Ref`/`Apply` carry callee `PortableKey`s).
    #[must_use]
    pub fn derive(abi_version: AbiVersion, signature: &KernelSignature, nodes: &[u8]) -> Self {
        let mut buf = Vec::with_capacity(64 + nodes.len());
        buf.extend_from_slice(&ABI_MAGIC);
        buf.extend_from_slice(&abi_version.to_u32().to_le_bytes());
        signature.encode_for_digest(&mut buf);
        buf.extend_from_slice(&(nodes.len() as u64).to_le_bytes());
        buf.extend_from_slice(nodes);
        Self(mix64(fnv1a64(&buf)))
    }
}

impl fmt::Debug for PortableKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PortableKey({:#018x})", self.0)
    }
}

impl fmt::Display for PortableKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

/// Domain sort of a kernel's input coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DomainSort {
    /// Continuous 2D real plane `R²`.
    R2,
    /// Discrete 2D integer grid `Z²`.
    Z2,
    /// Bounded 2D lattice of `[width, height]` samples.
    Lattice([u32; 2]),
}

pub use crate::ir::store::{FieldSort, RangeSort};

/// Sort of a declared uniform slot.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UniformSort {
    /// Arbitrary `f32` scalar parameter.
    Real = 0,
    /// Non-negative integer count parameter (`0..=2²⁴`), usable as a fold bound.
    Count = 1,
}

impl UniformSort {
    /// Decode from wire byte.
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Real),
            1 => Some(Self::Count),
            _ => None,
        }
    }
}

/// Decode a uniform's [`BindingStage`] from its wire/metadata byte tag.
///
/// Only [`BindingStage::Schedule`] and [`BindingStage::Frame`] are valid for a
/// declared uniform slot (`Static` is a literal and `Evaluation` is a lane
/// coordinate/binder).
#[must_use]
pub(crate) const fn uniform_stage_from_u8(raw: u8) -> Option<BindingStage> {
    match BindingStage::from_u8(raw) {
        Some(stage @ (BindingStage::Schedule | BindingStage::Frame)) => Some(stage),
        _ => None,
    }
}

/// Portable schema for one uniform slot (no process-local minted identity).
#[derive(Clone, Copy, Debug)]
pub struct UniformSchema {
    /// Semantic sort of the uniform slot.
    pub sort: UniformSort,
    /// Optional default value bound when no caller block supplies one; `None`
    /// when a caller block must provide a value.
    pub default: Option<f32>,
    /// Portable admitted value set for this uniform slot.
    pub admits: crate::ir::arena::Admits,
    /// When this uniform is supplied (`Frame` for ordinary uniforms,
    /// `Schedule` for loop-bound / schedule parameters).
    pub stage: BindingStage,
}

impl UniformSchema {
    /// Construct a real-sorted frame-stage uniform schema with `default`.
    #[must_use]
    pub const fn real(default: Option<f32>) -> Self {
        Self {
            sort: UniformSort::Real,
            default,
            admits: crate::ir::arena::Admits::Finite,
            stage: BindingStage::Frame,
        }
    }

    /// Construct a count-sorted frame-stage uniform schema with `default`.
    #[must_use]
    pub const fn count(default: Option<f32>) -> Self {
        Self {
            sort: UniformSort::Count,
            default,
            admits: crate::ir::arena::Admits::Finite,
            stage: BindingStage::Frame,
        }
    }

    /// Construct a schedule-stage count uniform schema with `default`.
    #[must_use]
    pub const fn schedule(default: Option<f32>) -> Self {
        Self {
            sort: UniformSort::Count,
            default,
            admits: crate::ir::arena::Admits::Count([0, crate::ir::fold::Fold::EXACT_BOUND as u32]),
            stage: BindingStage::Schedule,
        }
    }

    /// Project a process-local [`UniformDecl`] into a portable schema,
    /// preserving its admitted domain and binding stage without any
    /// process-local identity.
    #[must_use]
    pub fn from_decl(decl: UniformDecl) -> Self {
        let admits = decl.id.admits();
        let sort = match admits {
            crate::ir::arena::Admits::Count(_) | crate::ir::arena::Admits::Whole(_) => {
                UniformSort::Count
            }
            crate::ir::arena::Admits::Finite | crate::ir::arena::Admits::Within(_) => {
                UniformSort::Real
            }
        };
        Self {
            sort,
            default: decl.default,
            admits,
            stage: decl.id.stage(),
        }
    }

    const fn default_bits(self) -> Option<u32> {
        match self.default {
            Some(v) => Some(v.to_bits()),
            None => None,
        }
    }
}

impl PartialEq for UniformSchema {
    fn eq(&self, other: &Self) -> bool {
        self.sort == other.sort
            && self.default_bits() == other.default_bits()
            && self.admits.canonical_bits() == other.admits.canonical_bits()
            && self.stage == other.stage
    }
}

impl Eq for UniformSchema {}

impl PartialOrd for UniformSchema {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for UniformSchema {
    fn cmp(&self, other: &Self) -> Ordering {
        self.sort
            .cmp(&other.sort)
            .then_with(|| self.default_bits().cmp(&other.default_bits()))
            .then_with(|| {
                self.admits
                    .canonical_bits()
                    .cmp(&other.admits.canonical_bits())
            })
            .then_with(|| self.stage.cmp(&other.stage))
    }
}

impl Hash for UniformSchema {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.sort.hash(state);
        self.default_bits().hash(state);
        self.admits.canonical_bits().hash(state);
        self.stage.hash(state);
    }
}

/// Portable schema for one bound buffer slot (extents only, no minted identity).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BufferSchema {
    /// X extent (samples per row).
    pub width: u32,
    /// Y extent (number of rows).
    pub height: u32,
}

impl BufferSchema {
    /// Project a process-local [`BufferDecl`] into a portable schema.
    #[must_use]
    pub const fn from_decl(decl: BufferDecl) -> Self {
        Self {
            width: decl.width,
            height: decl.height,
        }
    }
}

/// Typed I/O and slot schema carried on a [`Contract`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KernelSignature {
    /// Input coordinate domain sort.
    pub domain: DomainSort,
    /// Output value sort.
    pub range: RangeSort,
    /// Uniform slots in dense ABI order.
    pub uniforms: Vec<UniformSchema>,
    /// Buffer slots in dense ABI order.
    pub buffers: Vec<BufferSchema>,
}

impl KernelSignature {
    /// Append a deterministic byte encoding of this signature for digesting.
    pub(crate) fn encode_for_digest(&self, out: &mut Vec<u8>) {
        match self.domain {
            DomainSort::R2 => out.push(0),
            DomainSort::Z2 => out.push(1),
            DomainSort::Lattice([w, h]) => {
                out.push(2);
                out.extend_from_slice(&w.to_le_bytes());
                out.extend_from_slice(&h.to_le_bytes());
            }
        }
        match &self.range {
            RangeSort::Real => out.push(0),
            RangeSort::Int => out.push(1),
            RangeSort::Mask => out.push(2),
            RangeSort::Record(fields) => {
                out.push(3);
                out.extend_from_slice(&(fields.len() as u32).to_le_bytes());
                for field in fields {
                    out.push(match field {
                        FieldSort::Real => 0,
                        FieldSort::Int => 1,
                        FieldSort::Mask => 2,
                    });
                }
            }
        }
        out.extend_from_slice(&(self.uniforms.len() as u32).to_le_bytes());
        for u in &self.uniforms {
            out.push(u.sort as u8);
            match u.default {
                Some(v) => {
                    out.push(1);
                    out.extend_from_slice(&v.to_bits().to_le_bytes());
                }
                None => out.push(0),
            }
            out.push(u.stage.to_u8());
        }
        out.extend_from_slice(&(self.buffers.len() as u32).to_le_bytes());
        for b in &self.buffers {
            out.extend_from_slice(&b.width.to_le_bytes());
            out.extend_from_slice(&b.height.to_le_bytes());
        }
    }
}

/// Output variance and formal-coordinate pullback summary for a kernel unit.
///
/// Allows downstream analysis and extraction to compute exact dependencies for
/// `Ref` and `Apply` nodes in O(1) — including opaque native units whose IR
/// body is absent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DependencySummary {
    /// Free variable dependencies of the kernel's output.
    pub variance: Variance,
    /// Per-axis cofactor masks (`[X_cofactor, Y_cofactor]`): the variables
    /// whose presence in a caller's warp argument flows into the output.
    pub cofactors: [Variance; 2],
}

impl DependencySummary {
    /// Derive a dependency summary directly from a kernel's output [`Variance`].
    #[must_use]
    pub const fn from_variance(variance: Variance) -> Self {
        let cx = if variance.depends_on_x() {
            Variance::X
        } else {
            Variance::CONST
        };
        let cy = if variance.depends_on_y() {
            Variance::Y
        } else {
            Variance::CONST
        };
        Self {
            variance,
            cofactors: [cx, cy],
        }
    }

    /// Pull back this kernel's dependencies through a coordinate warp `[cx, cy]`.
    ///
    /// Computes `(variance \ {X, Y}) ∪ (cx if reads X) ∪ (cy if reads Y)`.
    #[must_use]
    pub const fn pullback(self, warp: [Variance; 2]) -> Variance {
        let mut pulled = self.variance.without(Variance::COORDS);
        if !self.cofactors[0].is_const() {
            pulled = pulled.union(warp[0]);
        }
        if !self.cofactors[1].is_const() {
            pulled = pulled.union(warp[1]);
        }
        pulled
    }
}

/// One non-zero entry `M[projection, op] = count` in a sparse [`CostMatrix`].
///
/// Strictly the sparse `v1alpha4` wire representation of one cell of
/// `OperationMatrix`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CostMatrixEntry {
    /// Spatial variance projection `S` (`CONST`, `X`, `Y`, or `COORDS`).
    pub projection: Variance,
    /// Operation kind counted at `projection`.
    pub op: OpKind,
    /// Exact multiplicity of `op` at `projection` (matching `OperationMatrix`'s `u128` cells).
    pub count: u128,
}

/// Sparse `v1alpha4` wire representation of `OperationMatrix` plus native call overhead.
///
/// Mirrors `docs/compiler/2026-12-22-expression-cost-is-a-matrix.md`: lets
/// extraction price a `Ref` as `vᵀ M w` (plus call overhead) for any lattice
/// shape or target without re-walking the referent's IR DAG, while preserving
/// fold trip counts via [`OperationSummary::from_linked`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct CostMatrix {
    /// Non-zero `(projection, op) -> count` entries in canonical [`ROWS`] × [`OpKind`] order.
    pub entries: Vec<CostMatrixEntry>,
    /// Fixed per-call overhead (in abstract cost units) when invoked as a call.
    pub call_overhead: u32,
}

impl CostMatrix {
    /// Losslessly convert a dense `OperationMatrix` plus `call_overhead` into
    /// its canonical sparse `v1alpha4` [`CostMatrix`] representation.
    #[must_use]
    pub fn from_operation_matrix(matrix: &OperationMatrix, call_overhead: u32) -> Self {
        let mut entries = Vec::new();
        for projection in ROWS {
            for (op, &count) in matrix.row(projection).iter() {
                if count != 0 {
                    entries.push(CostMatrixEntry {
                        projection,
                        op,
                        count,
                    });
                }
            }
        }
        Self {
            entries,
            call_overhead,
        }
    }

    /// Losslessly reconstruct the dense `OperationMatrix` represented by this
    /// sparse [`CostMatrix`].
    ///
    /// # Panics
    ///
    /// Panics if any entry carries a non-spatial projection or duplicate entries
    /// overflow `u128`. Decoded metadata payloads validate both invariants on
    /// decode so this conversion is panic-free for wire-decoded contracts.
    #[must_use]
    pub fn to_operation_matrix(&self) -> OperationMatrix {
        let mut matrix = OperationMatrix::default();
        for entry in &self.entries {
            matrix
                .record(entry.projection, entry.op, entry.count)
                .expect("CostMatrix entry overflows OperationMatrix");
        }
        matrix
    }

    /// Build a sparse [`CostMatrix`] from `term` via
    /// [`OperationSummary::from_linked`], preserving fold trip counts (using
    /// [`crate::search::egraph::DEFAULT_UNKNOWN_TRIPS`] for dynamic bounds).
    #[must_use]
    pub fn from_term(term: Term<'_>) -> Self {
        Self::from_term_with_trips(term, |header| {
            header
                .known_range()
                .map_or(crate::search::egraph::DEFAULT_UNKNOWN_TRIPS, |r| r.len())
        })
    }

    /// Build a sparse [`CostMatrix`] from `term` via
    /// [`OperationSummary::from_linked`], using `trips` to assign fold trip counts.
    #[must_use]
    pub fn from_term_with_trips(term: Term<'_>, trips: impl FnMut(FoldHeader) -> u64) -> Self {
        let mut arena = ExprArena::new();
        let root = arena.splice_term(term);
        let (arena, root) = if arena.at(root).names_a_kernel() {
            let root = crate::ir::passes::expand_refs(&mut arena, root);
            arena.compact(root)
        } else {
            (arena, root)
        };
        let matrix = OperationSummary::from_linked(&arena, root).matrix(trips);
        Self::from_operation_matrix(&matrix, 0)
    }
}

/// One non-zero `(op, count)` entry inside a [`FactorCut`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CutOpCount {
    /// Operation kind lifted into this cut.
    pub op: OpKind,
    /// Exact multiplicity of `op` in this cut (matching `OperationMatrix`).
    pub count: u128,
}

/// One canonical Ashenhurst–Curtis cut in a kernel's [`Factorization`].
///
/// Represents all hoistable work at a strict spatial `bound_set`
/// (`CONST`, `X`, or `Y`), crossing into broader scopes through a non-empty
/// intermediate wire record (`wire_fields`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FactorCut {
    /// Strict spatial bound set (`CONST`, `X`, or `Y`).
    pub bound_set: Variance,
    /// Non-empty tuple of scalar sorts carried across the cut seam.
    pub wire_fields: Vec<FieldSort>,
    /// Non-zero operations owned by this cut, in canonical `OpKind` order.
    pub ops: Vec<CutOpCount>,
}

/// Canonical order of strict spatial bound sets (`CONST < X < Y`).
pub(crate) const STRICT_SPATIAL_BOUNDS: [Variance; 3] = [Variance::CONST, Variance::X, Variance::Y];

/// Map a strict spatial [`Variance`] (`CONST`, `X`, or `Y`) to its canonical
/// bucket index (`0`, `1`, or `2`).
#[must_use]
pub(crate) const fn strict_bound_index(bound_set: Variance) -> Option<usize> {
    match bound_set {
        Variance::CONST => Some(0),
        Variance::X => Some(1),
        Variance::Y => Some(2),
        _ => None,
    }
}

/// Whether `op` is a bare leaf kind (not an arithmetic/computational op).
const fn is_leaf_op(op: OpKind) -> bool {
    matches!(
        op,
        OpKind::Var | OpKind::Const | OpKind::Param | OpKind::Uniform | OpKind::Buffer
    )
}

/// Canonical Ashenhurst–Curtis spatial factorization carried on a [`Contract`].
///
/// Holds at most one [`FactorCut`] per strict spatial bound set in canonical
/// order (`CONST < X < Y`). Empty for constant kernels, pure single-axis
/// kernels with no uniform subexpressions, and kernels with no hoistable cuts.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Factorization {
    /// Canonical cuts sorted by `bound_set` (`CONST`, then `X`, then `Y`).
    pub cuts: Vec<FactorCut>,
}

/// A spatial cut replaces its operand with a constant or a memory read.
/// Keep derivative operands symbolic until the chain rule has run, including
/// shared operands and calls whose bodies the differentiator must open.
pub(super) fn derivative_inputs(root: Node<'_, ExprData>) -> SideTable<bool> {
    let dag = root.dag();
    let mut symbolic = dag.side_table(false);
    for n in root.descendants() {
        if matches!(n.get(), ExprData::Op(OpKind::Dwrt)) {
            for c in n.children() {
                symbolic[c] = true;
            }
        }
    }
    for n in dag.iter().rev() {
        if symbolic[n] {
            for c in n.children() {
                symbolic[c] = true;
            }
        }
    }
    symbolic
}

impl Factorization {
    /// Empty factorization (zero cuts; all work lives in the residual).
    #[must_use]
    pub const fn empty() -> Self {
        Self { cuts: Vec::new() }
    }

    /// True when no hoistable cuts are exposed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cuts.is_empty()
    }

    /// Look up the cut for a specific strict spatial `bound_set`.
    #[must_use]
    pub fn cut(&self, bound_set: Variance) -> Option<&FactorCut> {
        self.cuts.iter().find(|c| c.bound_set == bound_set)
    }

    /// Pull back all cuts through a coordinate warp `[wx, wy]` into a caller
    /// whose output scope is `caller_scope`.
    ///
    /// Each cut `c` maps to `b' = c.bound_set.pullback(warp)`. Cuts where `b'`
    /// is still a strict spatial subset of `caller_scope` (`b' != caller_scope`,
    /// `b' != Variance::COORDS`, `!b'.depends_on_binder()`, and
    /// `b'.without(caller_scope).is_const()`) are retained and merged by `b'`;
    /// all others collapse into the caller's residual.
    #[must_use]
    pub fn pullback(&self, warp: [Variance; 2], caller_scope: Variance) -> Self {
        if caller_scope.depends_on_binder()
            || !caller_scope.without(Variance::COORDS).is_const()
            || caller_scope == Variance::CONST
        {
            return Self::empty();
        }
        let mut wire_fields: [Vec<FieldSort>; 3] = Default::default();
        let mut ops: [OpMap<u128>; 3] = [OpMap::splat(0); 3];
        for cut in &self.cuts {
            let pulled = cut.bound_set.pullback(warp);
            if pulled.depends_on_binder()
                || !pulled.without(Variance::COORDS).is_const()
                || pulled == Variance::COORDS
                || pulled == caller_scope
                || !pulled.without(caller_scope).is_const()
            {
                continue;
            }
            let Some(idx) = strict_bound_index(pulled) else {
                continue;
            };
            wire_fields[idx].extend_from_slice(&cut.wire_fields);
            for entry in &cut.ops {
                ops[idx][entry.op] = ops[idx][entry.op]
                    .checked_add(entry.count)
                    .expect("FactorCut operation count overflowed u128");
            }
        }
        Self::from_buckets(wire_fields, ops)
    }

    /// Merge two factorizations pointwise by `bound_set` (concatenating wire
    /// records and summing operation counts), preserving canonical order.
    #[must_use]
    pub fn compose(&self, other: &Self) -> Self {
        let mut wire_fields: [Vec<FieldSort>; 3] = Default::default();
        let mut ops: [OpMap<u128>; 3] = [OpMap::splat(0); 3];
        for cut in self.cuts.iter().chain(other.cuts.iter()) {
            let Some(idx) = strict_bound_index(cut.bound_set) else {
                continue;
            };
            wire_fields[idx].extend_from_slice(&cut.wire_fields);
            for entry in &cut.ops {
                ops[idx][entry.op] = ops[idx][entry.op]
                    .checked_add(entry.count)
                    .expect("FactorCut operation count overflowed u128");
            }
        }
        Self::from_buckets(wire_fields, ops)
    }

    /// Extract the AC factorization of `term`, recursively deriving child
    /// contracts for nested `Ref`/`Apply` nodes.
    #[must_use]
    pub fn from_term(term: Term<'_>) -> Self {
        Self::from_term_with_contracts(
            term,
            |r| r.body().map(Contract::from_kernel),
            default_fold_trips,
        )
    }

    /// Extract the AC factorization of `term` using `child_contract` to supply
    /// each callee's [`Contract`] across `Ref`/`Apply` **without inlining**.
    ///
    /// `trips` assigns fold trip counts (defaulting to the unknown-trips
    /// estimate in [`Self::from_term`]).
    #[must_use]
    pub fn from_term_with_contracts(
        term: Term<'_>,
        mut child_contract: impl FnMut(&crate::ir::KernelRef) -> Option<Contract>,
        mut trips: impl FnMut(FoldHeader) -> u64,
    ) -> Self {
        let root = term.node();
        let dag = root.dag();
        let scopes = variance::table(dag);
        let out = scopes[root];
        if term.has_precision()
            || root.free_index().is_some()
            || !out.without(Variance::COORDS).is_const()
            || out == Variance::CONST
        {
            return Self::empty();
        }

        // Cache child contracts by KernelKey so each distinct callee is queried once.
        let mut contracts: BTreeMap<KernelKey, Option<Contract>> = BTreeMap::new();
        for n in dag.iter() {
            if let ExprData::Ref(k) | ExprData::Apply(k) = n.get() {
                contracts
                    .entry(k.key())
                    .or_insert_with(|| child_contract(k));
            }
        }

        let symbolic = derivative_inputs(root);
        // Pass 1: Top-down liveness and spatial cut boundary discovery.
        let mut live = dag.side_table(false);
        let mut boundary = dag.side_table(false);
        live[root] = true;
        for n in dag.iter().rev() {
            if !live[n] {
                continue;
            }
            if matches!(
                n.get(),
                ExprData::Fold(h)
                    if h.known_range()
                        .is_some_and(crate::ir::fold::KnownRange::is_empty)
            ) {
                continue;
            }
            let apply_used = match n.get() {
                ExprData::Apply(k) => {
                    if let Some(Some(c)) = contracts.get(&k.key()) {
                        Some([
                            !c.dependencies.cofactors[0].is_const(),
                            !c.dependencies.cofactors[1].is_const(),
                        ])
                    } else {
                        let v = k.variance();
                        Some([
                            v.depends_on(Axis::ALL[0].var()),
                            v.depends_on(Axis::ALL[1].var()),
                        ])
                    }
                }
                _ => None,
            };
            let parent_spatial = scopes[n].without(Variance::BINDERS);
            for (i, c) in n.children().enumerate() {
                if apply_used.is_some_and(|used| i < 2 && !used[i]) {
                    continue;
                }
                live[c] = true;
                let v = scopes[c];
                if !symbolic[c]
                    && v != parent_spatial
                    && v != out
                    && !v.depends_on_binder()
                    && v.without(Variance::COORDS).is_const()
                    && v.without(out).is_const()
                    && c.free_index().is_none()
                    && (!c.is_leaf() || matches!(c.get(), ExprData::Ref(_)))
                {
                    boundary[c] = true;
                }
            }
        }

        // Pass 2: Mark all nodes that feed a boundary at the same spatial scope.
        let mut in_cut = dag.side_table(false);
        for n in dag.iter() {
            if boundary[n] {
                in_cut[n] = true;
            }
        }
        for n in dag.iter().rev() {
            if !in_cut[n] {
                continue;
            }
            if matches!(
                n.get(),
                ExprData::Fold(h)
                    if h.known_range()
                        .is_some_and(crate::ir::fold::KnownRange::is_empty)
            ) {
                continue;
            }
            let apply_used = match n.get() {
                ExprData::Apply(k) => {
                    if let Some(Some(c)) = contracts.get(&k.key()) {
                        Some([
                            !c.dependencies.cofactors[0].is_const(),
                            !c.dependencies.cofactors[1].is_const(),
                        ])
                    } else {
                        let v = k.variance();
                        Some([
                            v.depends_on(Axis::ALL[0].var()),
                            v.depends_on(Axis::ALL[1].var()),
                        ])
                    }
                }
                _ => None,
            };
            let target_spatial = scopes[n].without(Variance::BINDERS);
            for (i, c) in n.children().enumerate() {
                if apply_used.is_some_and(|used| i < 2 && !used[i]) {
                    continue;
                }
                if live[c] && scopes[c].without(Variance::BINDERS) == target_spatial {
                    in_cut[c] = true;
                }
            }
        }

        // Pass 3: Compute fold body operation counts for live Reduce nodes.
        let fold_ops = FoldAnalysis {
            dag,
            scopes: &scopes,
            live: &live,
            contracts: &contracts,
        }
        .compute_fold_ops(&mut trips, LeafOps::Exclude);

        // Pass 4: Accumulate wire fields and ops into canonical buckets.
        let mut wire_fields: [Vec<FieldSort>; 3] = Default::default();
        let mut ops: [OpMap<u128>; 3] = [OpMap::splat(0); 3];
        let mut sorts = Sorts {
            known: dag.side_table(None),
            acc_sorts: BTreeMap::new(),
        };

        for n in dag.iter() {
            if !live[n] || symbolic[n] {
                continue;
            }
            let v = scopes[n];
            if boundary[n]
                && let Some(idx) = strict_bound_index(v)
            {
                let range = match n.get() {
                    ExprData::Ref(k) | ExprData::Apply(k) => contracts
                        .get(&k.key())
                        .and_then(|c| c.as_ref())
                        .map_or_else(|| sorts.range(n), |c| c.signature.range.clone()),
                    _ => sorts.range(n),
                };
                match range {
                    RangeSort::Real => wire_fields[idx].push(FieldSort::Real),
                    RangeSort::Int => wire_fields[idx].push(FieldSort::Int),
                    RangeSort::Mask => wire_fields[idx].push(FieldSort::Mask),
                    RangeSort::Record(fields) => wire_fields[idx].extend(fields),
                }
            }

            if v.depends_on_binder() {
                continue;
            }

            match n.get() {
                ExprData::Ref(k) | ExprData::Apply(k) => {
                    let warp = match n.get() {
                        ExprData::Ref(_) => [Variance::X, Variance::Y],
                        ExprData::Apply(_) => {
                            let mut children = n.children();
                            let wx = children.next().map_or(Variance::CONST, |c| scopes[c]);
                            let wy = children.next().map_or(Variance::CONST, |c| scopes[c]);
                            [wx, wy]
                        }
                        _ => unreachable!(),
                    };
                    if let Some(Some(child)) = contracts.get(&k.key()) {
                        let pulled = child.factorization.pullback(warp, v);
                        for cut in &pulled.cuts {
                            if let Some(idx) = strict_bound_index(cut.bound_set) {
                                wire_fields[idx].extend_from_slice(&cut.wire_fields);
                                for entry in &cut.ops {
                                    ops[idx][entry.op] = ops[idx][entry.op]
                                        .checked_add(entry.count)
                                        .expect("FactorCut operation count overflowed u128");
                                }
                            }
                        }
                        if in_cut[n]
                            && let Some(idx) = strict_bound_index(v)
                            && let Some(cm) = &child.cost_matrix
                        {
                            let pulled_matrix = cm.to_operation_matrix().pullback(warp);
                            let mut residual = OpMap::<u128>::splat(0);
                            for row_v in ROWS {
                                for (op, &count) in pulled_matrix.row(row_v).iter() {
                                    if count != 0 && !is_leaf_op(op) {
                                        residual[op] = residual[op]
                                            .checked_add(count)
                                            .expect("residual op count overflowed u128");
                                    }
                                }
                            }
                            for cut in &pulled.cuts {
                                for entry in &cut.ops {
                                    residual[entry.op] =
                                        residual[entry.op].saturating_sub(entry.count);
                                }
                            }
                            for (op, &count) in residual.iter() {
                                if count != 0 {
                                    ops[idx][op] = ops[idx][op]
                                        .checked_add(count)
                                        .expect("FactorCut operation count overflowed u128");
                                }
                            }
                        }
                    }
                }
                ExprData::Fold(_) => {
                    if in_cut[n]
                        && let Some(idx) = strict_bound_index(v)
                        && let Some(ref fops) = fold_ops[n]
                    {
                        for (op, &count) in fops.iter() {
                            if count != 0 {
                                ops[idx][op] = ops[idx][op]
                                    .checked_add(count)
                                    .expect("FactorCut operation count overflowed u128");
                            }
                        }
                    }
                }
                ExprData::Op(op) => {
                    if in_cut[n]
                        && !is_leaf_op(*op)
                        && let Some(idx) = strict_bound_index(v)
                    {
                        ops[idx][*op] = ops[idx][*op]
                            .checked_add(1)
                            .expect("FactorCut operation count overflowed u128");
                    }
                }
                _ => {}
            }
        }

        Self::from_buckets(wire_fields, ops)
    }

    fn from_buckets(wire_fields: [Vec<FieldSort>; 3], ops: [OpMap<u128>; 3]) -> Self {
        let mut cuts = Vec::new();
        for (idx, bound_set) in STRICT_SPATIAL_BOUNDS.into_iter().enumerate() {
            if wire_fields[idx].is_empty() {
                continue;
            }
            let cut_ops: Vec<CutOpCount> = ops[idx]
                .iter()
                .filter_map(|(op, &count)| (count != 0).then_some(CutOpCount { op, count }))
                .collect();
            cuts.push(FactorCut {
                bound_set,
                wire_fields: wire_fields[idx].clone(),
                ops: cut_ops,
            });
        }
        Self { cuts }
    }
}

/// Default trip count estimator for [`Factorization::from_term`] and [`CostMatrix::from_term`].
fn default_fold_trips(header: FoldHeader) -> u64 {
    header
        .known_range()
        .map_or(crate::search::egraph::DEFAULT_UNKNOWN_TRIPS, |r| r.len())
}

/// Whether fold operation accounting includes leaf ops (`Var`, `Const`, etc.).
#[derive(Clone, Copy, PartialEq, Eq)]
enum LeafOps {
    Exclude,
    Include,
}

/// Immutable DAG analysis context for computing per-fold owned operation counts.
struct FoldAnalysis<'a> {
    dag: &'a crate::ir::dag::Dag<ExprData>,
    scopes: &'a SideTable<Variance>,
    live: &'a SideTable<bool>,
    contracts: &'a BTreeMap<KernelKey, Option<Contract>>,
}

impl FoldAnalysis<'_> {
    /// Compute per-fold owned operation counts in post-order for all live `Reduce`
    /// nodes in `self.dag`, matching `OperationSummary`'s `FoldSchedule::Inline`
    /// semantics without inlining `Ref`/`Apply` callees.
    fn compute_fold_ops(
        &self,
        trips: &mut impl FnMut(FoldHeader) -> u64,
        leaves: LeafOps,
    ) -> SideTable<Option<OpMap<u128>>> {
        let include_leaves = leaves == LeafOps::Include;
        let mut fold_ops: SideTable<Option<OpMap<u128>>> = self.dag.side_table(None);
        for n in self.dag.iter() {
            if !self.live[n] {
                continue;
            }
            let ExprData::Fold(header) = *n.get() else {
                continue;
            };
            let trip_count = trips(header);
            let mut total = OpMap::<u128>::splat(0);
            if trip_count == 0 {
                fold_ops[n] = Some(total);
                continue;
            }
            let binder_var = header.fold().binder().var();
            let acc_var = header.fold().acc().var();
            let Some(step_root) = n.children().nth(1) else {
                fold_ops[n] = Some(total);
                continue;
            };
            // Collect unique step nodes that depend on `binder_var` or `acc_var`,
            // stopping at inner `Fold` nodes (whose already-computed `fold_ops`
            // include their own bodies).
            let mut visited = self.dag.side_table(false);
            let mut stack = Vec::new();
            if self.scopes[step_root].depends_on(binder_var)
                || self.scopes[step_root].depends_on(acc_var)
            {
                visited[step_root] = true;
                stack.push(step_root);
            }
            let mut body_ops = OpMap::<u128>::splat(0);
            while let Some(m) = stack.pop() {
                match m.get() {
                    ExprData::Fold(_) => {
                        if let Some(ref inner) = fold_ops[m] {
                            for (op, &count) in inner.iter() {
                                if count != 0 {
                                    body_ops[op] = body_ops[op]
                                        .checked_add(count)
                                        .expect("fold op count overflowed u128");
                                }
                            }
                        }
                        // Do not descend into inner fold's body (already aggregated).
                        continue;
                    }
                    ExprData::Ref(k) | ExprData::Apply(k) => {
                        if let Some(Some(child)) = self.contracts.get(&k.key())
                            && let Some(cm) = &child.cost_matrix
                        {
                            for entry in &cm.entries {
                                if entry.count != 0 && (include_leaves || !is_leaf_op(entry.op)) {
                                    body_ops[entry.op] = body_ops[entry.op]
                                        .checked_add(entry.count)
                                        .expect("fold op count overflowed u128");
                                }
                            }
                        }
                    }
                    ExprData::Op(op) => {
                        if include_leaves || !is_leaf_op(*op) {
                            body_ops[*op] = body_ops[*op]
                                .checked_add(1)
                                .expect("fold op count overflowed u128");
                        }
                    }
                    _ => {
                        if include_leaves {
                            let op = m.kind();
                            body_ops[op] = body_ops[op]
                                .checked_add(1)
                                .expect("fold op count overflowed u128");
                        }
                    }
                }
                for c in m.children() {
                    if !visited[c]
                        && (self.scopes[c].depends_on(binder_var)
                            || self.scopes[c].depends_on(acc_var))
                    {
                        visited[c] = true;
                        stack.push(c);
                    }
                }
            }
            let steps = u128::from(trip_count);
            for (op, &count) in body_ops.iter() {
                if count != 0 {
                    let scaled = count
                        .checked_mul(steps)
                        .expect("fold op count overflowed u128");
                    total[op] = total[op]
                        .checked_add(scaled)
                        .expect("fold op count overflowed u128");
                }
            }
            fold_ops[n] = Some(total);
        }
        fold_ops
    }
}

/// Compose a [`CostMatrix`] for `term` from local operations and callee
/// contracts **without inlining** `Ref`/`Apply` bodies. Returns `None` if any
/// live callee lacks a [`Contract`] or [`CostMatrix`].
fn cost_matrix_with_contracts(
    term: Term<'_>,
    contracts: &BTreeMap<KernelKey, Option<Contract>>,
    mut trips: impl FnMut(FoldHeader) -> u64,
) -> Option<CostMatrix> {
    if !term.node().names_a_kernel() {
        return Some(CostMatrix::from_term_with_trips(term, trips));
    }
    let root = term.node();
    let dag = root.dag();
    let scopes = variance::table(dag);
    let mut live = dag.side_table(false);
    live[root] = true;
    for n in dag.iter().rev() {
        if !live[n] {
            continue;
        }
        if matches!(
            n.get(),
            ExprData::Fold(h)
                if h.known_range()
                    .is_some_and(crate::ir::fold::KnownRange::is_empty)
        ) {
            continue;
        }
        let apply_used = match n.get() {
            ExprData::Apply(k) => {
                if let Some(Some(c)) = contracts.get(&k.key()) {
                    Some([
                        !c.dependencies.cofactors[0].is_const(),
                        !c.dependencies.cofactors[1].is_const(),
                    ])
                } else {
                    let v = k.variance();
                    Some([
                        v.depends_on(Axis::ALL[0].var()),
                        v.depends_on(Axis::ALL[1].var()),
                    ])
                }
            }
            _ => None,
        };
        for (i, c) in n.children().enumerate() {
            if apply_used.is_some_and(|used| i < 2 && !used[i]) {
                continue;
            }
            live[c] = true;
        }
    }

    // Verify every live callee has a contract with a cost_matrix.
    for n in dag.iter() {
        if !live[n] {
            continue;
        }
        if let ExprData::Ref(k) | ExprData::Apply(k) = n.get() {
            let child = contracts.get(&k.key())?.as_ref()?;
            child.cost_matrix.as_ref()?;
        }
    }

    let fold_ops = FoldAnalysis {
        dag,
        scopes: &scopes,
        live: &live,
        contracts,
    }
    .compute_fold_ops(&mut trips, LeafOps::Include);
    let mut matrix = OperationMatrix::default();
    for n in dag.iter() {
        if !live[n] {
            continue;
        }
        let v = scopes[n];
        if v.depends_on_binder() {
            continue;
        }
        match n.get() {
            ExprData::Ref(k) | ExprData::Apply(k) => {
                let warp = match n.get() {
                    ExprData::Ref(_) => [Variance::X, Variance::Y],
                    ExprData::Apply(_) => {
                        let mut children = n.children();
                        let wx = children.next().map_or(Variance::CONST, |c| scopes[c]);
                        let wy = children.next().map_or(Variance::CONST, |c| scopes[c]);
                        [wx, wy]
                    }
                    _ => unreachable!(),
                };
                let child = contracts.get(&k.key())?.as_ref()?;
                let cm = child.cost_matrix.as_ref()?;
                let pulled = cm.to_operation_matrix().pullback(warp);
                for row_v in ROWS {
                    for (op, &count) in pulled.row(row_v).iter() {
                        if count != 0 {
                            matrix
                                .record(row_v, op, count)
                                .expect("composed CostMatrix overflowed u128");
                        }
                    }
                }
            }
            ExprData::Fold(_) => {
                if let Some(ref fops) = fold_ops[n] {
                    for (op, &count) in fops.iter() {
                        if count != 0 {
                            matrix
                                .record(v, op, count)
                                .expect("composed CostMatrix overflowed u128");
                        }
                    }
                }
            }
            _ => {
                matrix
                    .record(v, n.kind(), 1)
                    .expect("composed CostMatrix overflowed u128");
            }
        }
    }
    Some(CostMatrix::from_operation_matrix(&matrix, 0))
}

/// Reconstruct a [`Variance`] from raw bitmask bits without exposing an
/// unchecked constructor on `Variance`.
pub(crate) fn variance_from_raw_bits(bits: u64) -> Variance {
    let mut v = Variance::CONST;
    let mut rem = bits;
    while rem != 0 {
        let bit = rem.trailing_zeros() as u8;
        v = v.union(Variance::from_var(bit));
        rem &= rem - 1;
    }
    v
}

/// Algebraic and domain assumptions promised by a [`Contract`].
///
/// Typed bitset rather than loose booleans.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct AlgebraicAssumptions(u32);

impl AlgebraicAssumptions {
    /// No assumptions declared.
    pub const EMPTY: Self = Self(0);
    /// Function is total over its declared domain (no traps/UB).
    pub const TOTAL: Self = Self(1 << 0);
    /// Function is referentially transparent / side-effect free.
    pub const PURE: Self = Self(1 << 1);
    /// No symbolic derivative (`Dwrt`) is required across this boundary.
    pub const NO_DWRT_REQUIRED: Self = Self(1 << 2);
    /// Value-bounded folds inside this unit already carry domain guards.
    pub const DOMAIN_GUARDS: Self = Self(1 << 3);
    /// Standard assumptions for a pure, total PixelFlow kernel.
    pub const STANDARD: Self = Self(Self::TOTAL.0 | Self::PURE.0);

    /// Construct from raw flag bits.
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// Return the underlying flag bits.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Union of two assumption sets.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Whether every flag in `other` is present in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

/// Sentinel value for [`CParamDesc::slot`] indicating that a declared
/// parameter was unused/dropped by the compiled kernel and occupies no slot
/// in `ctx[0]`.
pub const PARAM_SLOT_DROPPED: u32 = u32::MAX;

/// One declared parameter binding on an [`ExportBinding`], in declaration order.
///
/// Maps a declared parameter (or flattened record field `param.field`) to its
/// runtime slot index in `ctx[0]` (`Contract::signature.uniforms`), or `None`
/// if the parameter was unused and dropped by compilation.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ParamBinding {
    /// Declared parameter name (or `param.field` for flattened record fields).
    pub name: String,
    /// Semantic sort (`UniformSort::Real` or `UniformSort::Count`).
    pub sort: UniformSort,
    /// Runtime uniform slot index in `ctx[0]`, or `None` if dropped.
    pub slot: Option<u32>,
}

/// How a specific artifact exports a kernel: its entry name and its
/// declaration-order mapping from declared parameters to runtime `ctx[0]` slots.
///
/// Kept distinct from [`Contract`] because a [`Contract`] describes *what* a
/// kernel computes (and governs [`PortableKey`] identity and
/// [`crate::codegen::linker::LinkRegistry`] collision checks), whereas an
/// [`ExportBinding`] describes *how* one library names and binds that
/// computation. Two exports with identical maths (such as `left(k) = X * k`
/// and `right(m) = X * m`, or two record fields with equal bodies) share one
/// [`Contract`] and [`PortableKey`] without colliding, while each export keeps
/// its own name and parameter-to-slot table.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ExportBinding {
    /// Optional exported entry name (e.g. `"ring"` or `"bounds.lo"` for `.pf` entries).
    pub entry_name: Option<String>,
    /// Declared parameter bindings in declaration order, mapping each parameter
    /// to its runtime `ctx[0]` slot (or `None` if dropped).
    pub parameters: Vec<ParamBinding>,
}

impl ExportBinding {
    /// Create an unnamed export binding with no declared parameters.
    #[must_use]
    pub const fn anonymous() -> Self {
        Self {
            entry_name: None,
            parameters: Vec::new(),
        }
    }

    /// Attach an exported entry name to this binding.
    #[must_use]
    pub fn with_entry_name(mut self, name: impl Into<String>) -> Self {
        self.entry_name = Some(name.into());
        self
    }

    /// Attach declaration-order parameter-to-slot bindings.
    #[must_use]
    pub fn with_parameters(mut self, parameters: Vec<ParamBinding>) -> Self {
        self.parameters = parameters;
        self
    }

    /// Look up the runtime `ctx[0]` slot for a declared parameter by `name`.
    ///
    /// Returns:
    /// - `None` if `name` is not declared on this export.
    /// - `Some(None)` if `name` was declared but dropped (unused) by compilation.
    /// - `Some(Some(slot))` if `name` is bound to `ctx[0][slot]`.
    #[must_use]
    pub fn param_slot(&self, name: &str) -> Option<Option<u32>> {
        self.parameters
            .iter()
            .find(|p| p.name == name)
            .map(|p| p.slot)
    }
}

/// Compute declaration-order [`ParamBinding`]s mapping each declared uniform
/// of `kernel` (paired with its `(name, sort)` in declaration order) to its
/// runtime `ctx[0]` slot in `kernel.link_signature().expanded.uniforms`, or
/// `None` if dropped by compilation.
///
/// # Errors
///
/// Returns [`LinkerError::InvalidNativeImpl`] if `declared.len()` disagrees
/// with `kernel.uniforms().len()` or a runtime slot index overflows `u32`.
pub fn param_bindings_for_kernel(
    kernel: &Kernel,
    declared: &[(String, UniformSort)],
) -> Result<Vec<ParamBinding>, LinkerError> {
    let decls = kernel.uniforms();
    if decls.len() != declared.len() {
        return Err(LinkerError::InvalidNativeImpl(
            "declared parameter count disagrees with kernel.uniforms()",
        ));
    }
    let runtime = &kernel.link_signature().expanded.uniforms;
    let mut bindings = Vec::with_capacity(decls.len());
    for (decl, (name, sort)) in decls.iter().zip(declared) {
        let slot = match runtime.iter().position(|u| u.id == decl.id) {
            Some(idx) => {
                let slot = u32::try_from(idx)
                    .map_err(|_| LinkerError::InvalidNativeImpl("uniform slot overflows u32"))?;
                if slot == PARAM_SLOT_DROPPED {
                    return Err(LinkerError::InvalidNativeImpl(
                        "uniform slot collides with PARAM_SLOT_DROPPED sentinel",
                    ));
                }
                Some(slot)
            }
            None => None,
        };
        bindings.push(ParamBinding {
            name: name.clone(),
            sort: *sort,
            slot,
        });
    }
    Ok(bindings)
}

/// Portable semantic contract carried by every linked kernel unit.
///
/// Describes *what* a kernel computes (structural identity, I/O signature,
/// variance dependencies, cost matrix, and assumptions) — never how a
/// particular library names its exports or parameters (see [`ExportBinding`]).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Contract {
    /// Stable 64-bit structural + ABI digest.
    pub portable_key: PortableKey,
    /// Typed I/O and slot schema.
    pub signature: KernelSignature,
    /// Output variance and coordinate pullback map.
    pub dependencies: DependencySummary,
    /// Optional sparse cost matrix `M[S, op]` for extraction pricing.
    pub cost_matrix: Option<CostMatrix>,
    /// Canonical Ashenhurst–Curtis spatial factorization.
    pub factorization: Factorization,
    /// Algebraic and domain assumptions promised by this kernel.
    pub assumptions: AlgebraicAssumptions,
}

impl Contract {
    /// A stand-alone executable binds all transitive arguments through its
    /// entry directory, including those only read by retained definitions.
    pub(crate) fn for_image(kernel: &Kernel) -> Self {
        let mut contract = Self::from_kernel(kernel);
        if kernel.root().names_a_kernel() {
            let slots = &kernel.link_signature().expanded;
            contract.signature.buffers = slots
                .buffers
                .iter()
                .copied()
                .map(BufferSchema::from_decl)
                .collect();
            contract.signature.uniforms = slots
                .uniforms
                .iter()
                .copied()
                .map(UniformSchema::from_decl)
                .collect();
            let names = kernel
                .term()
                .canonical_with_ref_ids(|r| PortableKey::of_ref(r).bits());
            contract.portable_key =
                PortableKey::derive(ABI_VERSION, &contract.signature, &names.key);
        }
        contract
    }

    /// Derive a complete [`Contract`] from a live [`Kernel`].
    #[must_use]
    pub fn from_kernel(kernel: &Kernel) -> Self {
        Self::from_term(kernel.term())
    }

    /// Derive a complete [`Contract`] from a [`Term`], computing each nested
    /// `Ref`/`Apply` callee's [`Contract`] recursively from its kernel body.
    #[must_use]
    pub fn from_term(term: Term<'_>) -> Self {
        Self::from_term_with_contracts(term, |r| r.body().map(Self::from_kernel))
    }

    /// Derive a complete [`Contract`] from `term`, resolving nested `Ref`/`Apply`
    /// callees through `child_contract` without inlining their bodies.
    #[must_use]
    pub fn from_term_with_contracts(
        term: Term<'_>,
        mut child_contract: impl FnMut(&crate::ir::KernelRef) -> Option<Self>,
    ) -> Self {
        let mut cache: BTreeMap<KernelKey, Option<Self>> = BTreeMap::new();
        for n in term.node().dag().iter() {
            if let ExprData::Ref(r) | ExprData::Apply(r) = n.get() {
                cache.entry(r.key()).or_insert_with(|| child_contract(r));
            }
        }
        let canonical = term.canonical_with_ref_ids(|r| {
            cache
                .get(&r.key())
                .and_then(|c| c.as_ref())
                .map_or_else(|| PortableKey::of_ref(r), |c| c.portable_key)
                .bits()
        });
        let range = infer_range_sort(term);
        let signature = KernelSignature {
            domain: DomainSort::R2,
            range,
            uniforms: canonical
                .uniforms
                .iter()
                .copied()
                .map(UniformSchema::from_decl)
                .collect(),
            buffers: canonical
                .buffers
                .iter()
                .copied()
                .map(BufferSchema::from_decl)
                .collect(),
        };
        let portable_key = PortableKey::derive(ABI_VERSION, &signature, &canonical.key);
        let dependencies = DependencySummary::from_variance(term.node().variance());
        let spatial_closed = !term.has_precision()
            && term.node().free_index().is_none()
            && term.node().variance().without(Variance::COORDS).is_const();
        let cost_matrix = if spatial_closed {
            cost_matrix_with_contracts(term, &cache, default_fold_trips)
        } else {
            None
        };
        let factorization = Factorization::from_term_with_contracts(
            term,
            |r| cache.get(&r.key()).and_then(Clone::clone),
            default_fold_trips,
        );
        Self {
            portable_key,
            signature,
            dependencies,
            cost_matrix,
            factorization,
            assumptions: AlgebraicAssumptions::STANDARD,
        }
    }

    /// Derive a complete [`Contract`] from a [`Term`] using `ref_key` to map
    /// each referenced [`crate::ir::KernelRef`] to its [`PortableKey`].
    #[must_use]
    pub fn from_term_with_ref_key(
        term: Term<'_>,
        mut ref_key: impl FnMut(&crate::ir::KernelRef) -> PortableKey,
    ) -> Self {
        let canonical = term.canonical_with_ref_ids(|r| ref_key(r).bits());
        let range = infer_range_sort(term);
        let signature = KernelSignature {
            domain: DomainSort::R2,
            range,
            uniforms: canonical
                .uniforms
                .iter()
                .copied()
                .map(UniformSchema::from_decl)
                .collect(),
            buffers: canonical
                .buffers
                .iter()
                .copied()
                .map(BufferSchema::from_decl)
                .collect(),
        };
        let portable_key = PortableKey::derive(ABI_VERSION, &signature, &canonical.key);
        let dependencies = DependencySummary::from_variance(term.node().variance());
        let mut cache: BTreeMap<KernelKey, Option<Self>> = BTreeMap::new();
        for n in term.node().dag().iter() {
            if let ExprData::Ref(r) | ExprData::Apply(r) = n.get() {
                cache
                    .entry(r.key())
                    .or_insert_with(|| r.body().map(Self::from_kernel));
            }
        }
        let spatial_closed = !term.has_precision()
            && term.node().free_index().is_none()
            && term.node().variance().without(Variance::COORDS).is_const();
        let cost_matrix = if spatial_closed {
            cost_matrix_with_contracts(term, &cache, default_fold_trips)
        } else {
            None
        };
        let factorization = Factorization::from_term_with_contracts(
            term,
            |r| cache.get(&r.key()).and_then(Clone::clone),
            default_fold_trips,
        );
        Self {
            portable_key,
            signature,
            dependencies,
            cost_matrix,
            factorization,
            assumptions: AlgebraicAssumptions::STANDARD,
        }
    }
}

/// The sort a literal is written in.
const fn lit_sort(lit: Lit) -> FieldSort {
    match lit {
        Lit::Real(_) => FieldSort::Real,
        Lit::Int(_) => FieldSort::Int,
        Lit::Mask(_) => FieldSort::Mask,
    }
}

/// The range that is one scalar of sort `field`.
const fn scalar_range(field: FieldSort) -> RangeSort {
    match field {
        FieldSort::Real => RangeSort::Real,
        FieldSort::Int => RangeSort::Int,
        FieldSort::Mask => RangeSort::Mask,
    }
}

/// The sort a bitwise and, or a bitwise or, answers in over `operands`.
///
/// A mask beside a mask is a mask. Beside anything else a mask keeps or
/// clears the other operand, which gives the sort. A word beside a real
/// combines the real's bits as a word. The answer does not depend on the
/// order of the operands, as the operation does not.
fn bitwise_sort(operands: impl IntoIterator<Item = FieldSort>) -> FieldSort {
    operands
        .into_iter()
        .fold(FieldSort::Mask, |answer, operand| match (answer, operand) {
            (FieldSort::Int, _) | (_, FieldSort::Int) => FieldSort::Int,
            (FieldSort::Real, _) | (_, FieldSort::Real) => FieldSort::Real,
            (FieldSort::Mask, FieldSort::Mask) => FieldSort::Mask,
        })
}

/// The sort of every scalar of one graph, each node read once.
struct Sorts {
    known: SideTable<Option<FieldSort>>,
    acc_sorts: alloc::collections::BTreeMap<u8, FieldSort>,
}

impl Sorts {
    /// The sort of the scalar `node` produces.
    ///
    /// # Panics
    ///
    /// Panics if `node` is a record: a record's field is one scalar.
    fn scalar(&mut self, node: Node<'_, ExprData>) -> FieldSort {
        if let Some(sort) = self.known[node] {
            return sort;
        }
        let sort = match self.range(node) {
            RangeSort::Real => FieldSort::Real,
            RangeSort::Int => FieldSort::Int,
            RangeSort::Mask => FieldSort::Mask,
            RangeSort::Record(fields) => panic!(
                "a record of {} fields where one scalar is read: it has no field sort",
                fields.len()
            ),
        };
        self.known[node] = Some(sort);
        sort
    }

    /// The sort of what `node` produces.
    ///
    /// The match on [`OpKind`] has no wildcard, so an op added later does not
    /// compile until it is given a sort here.
    fn range(&mut self, node: Node<'_, ExprData>) -> RangeSort {
        let op = match node.get() {
            ExprData::Const(lit) => return scalar_range(lit_sort(*lit)),
            // A fold is its identity combined with its body. An arithmetic or
            // a word monoid has one carrier, which is its identity's. The
            // bitwise or and and are shared by masks and words (`ANY` is the
            // quantifier on masks and `Bits::or_over` on words), with the
            // mask identity for both, so there the body names the sort, as it
            // does in the same fold unrolled.
            ExprData::Fold(header) => {
                let init = self.scalar(operand(node, 0));
                let acc_var = header.fold().acc().var();
                let prev = self.acc_sorts.insert(acc_var, init);
                let step = self.scalar(operand(node, 1));
                match prev {
                    Some(old) => {
                        self.acc_sorts.insert(acc_var, old);
                    }
                    None => {
                        self.acc_sorts.remove(&acc_var);
                    }
                }
                let sort = match init {
                    FieldSort::Mask => bitwise_sort([init, step]),
                    FieldSort::Real | FieldSort::Int => init,
                };
                return scalar_range(sort);
            }
            ExprData::Ref(r) | ExprData::Apply(r) => {
                return r
                    .import_range()
                    .cloned()
                    .unwrap_or_else(|| infer_range_sort(r.kernel().term()));
            }
            ExprData::Var(v) => {
                return scalar_range(self.acc_sorts.get(v).copied().unwrap_or(FieldSort::Real));
            }
            ExprData::Placeholder(_)
            | ExprData::Param(_)
            | ExprData::Uniform(_)
            | ExprData::Buffer(_) => return RangeSort::Real,
            // The first child is the mathematical source of every alternative.
            ExprData::Precision(_) => return self.range(operand(node, 0)),
            ExprData::Op(op) => *op,
        };
        let field = match op {
            OpKind::Tuple => {
                return RangeSort::Record(node.children().map(|c| self.scalar(c)).collect());
            }
            // Whichever arm the mask names, whole. Two arms of one sort are
            // the ordinary case. Arms of two sorts have no one sort to name,
            // and the contract names the true arm's.
            OpKind::If => return self.range(operand(node, 1)),
            OpKind::Lt
            | OpKind::Le
            | OpKind::Gt
            | OpKind::Ge
            | OpKind::Eq
            | OpKind::Ne
            | OpKind::AbsLt
            | OpKind::AbsLe
            | OpKind::AbsGt
            | OpKind::AbsGe => FieldSort::Mask,
            OpKind::BitAnd | OpKind::BitOr => {
                let operands: Vec<_> = node.children().map(|c| self.scalar(c)).collect();
                bitwise_sort(operands)
            }
            OpKind::TruncToInt
            | OpKind::Bits
            | OpKind::IAdd
            | OpKind::ISub
            | OpKind::IMul
            | OpKind::IMin
            | OpKind::IMax
            | OpKind::Shl
            | OpKind::Shr
            | OpKind::Sar
            | OpKind::BitXor
            | OpKind::Popcount
            | OpKind::Lookup
            | OpKind::RawLookup
            | OpKind::UAddSat
            | OpKind::UMin
            | OpKind::BitMatXor
            | OpKind::BitMatOr
            | OpKind::IDot
            | OpKind::UDot
            | OpKind::UIDot => FieldSort::Int,
            OpKind::Add
            | OpKind::Sub
            | OpKind::Mul
            | OpKind::Div
            | OpKind::Neg
            | OpKind::Sqrt
            | OpKind::Rsqrt
            | OpKind::Abs
            | OpKind::Min
            | OpKind::Max
            | OpKind::MulAdd
            | OpKind::NegMulAdd
            | OpKind::Recip
            | OpKind::Floor
            | OpKind::Ceil
            | OpKind::Round
            | OpKind::Sin
            | OpKind::Cos
            | OpKind::Tan
            | OpKind::Asin
            | OpKind::Acos
            | OpKind::Atan
            | OpKind::Atan2
            | OpKind::Exp
            | OpKind::Exp2
            | OpKind::Ln
            | OpKind::Log2
            | OpKind::Log10
            | OpKind::Pow
            | OpKind::AbsDiff
            | OpKind::IntToFloat
            | OpKind::Float
            | OpKind::Dwrt
            | OpKind::Gather
            | OpKind::RawGather => FieldSort::Real,
            OpKind::Var
            | OpKind::Const
            | OpKind::Param
            | OpKind::Uniform
            | OpKind::Buffer
            | OpKind::Reduce => {
                panic!("{op:?} is a leaf's or a fold's kind, and an `ExprData::Op` holds neither")
            }
        };
        scalar_range(field)
    }
}

/// Child `index` of `node`.
///
/// # Panics
///
/// Panics if `node` has no such child: its kind promised one.
fn operand(node: Node<'_, ExprData>, index: usize) -> Node<'_, ExprData> {
    node.children().nth(index).unwrap_or_else(|| {
        panic!(
            "{:?} has no operand {index}: the sort it answers in is that operand's",
            node.get()
        )
    })
}

/// The [`RangeSort`] of what `term` produces.
fn infer_range_sort(term: Term<'_>) -> RangeSort {
    let root = term.node();
    Sorts {
        known: root.dag().side_table(None),
        acc_sorts: alloc::collections::BTreeMap::new(),
    }
    .range(root)
}

/// A native machine-code realization attached to a linked kernel unit.
#[derive(Clone, Copy)]
pub struct NativeImpl {
    /// Target ISA this machine code was emitted for.
    pub(crate) isa: IsaTag,
    /// Calling convention of `entry`.
    pub abi: AbiKind,
    /// Extent specialization of `entry`.
    pub extent: ExtentSpec,
    /// 4 KiB-aligned native entrypoint symbol.
    pub entry: KernelFn,
    /// Byte length of the emitted machine code blob.
    pub code_len: usize,
    /// Declared alignment of `entry` in bytes (at least [`KERNEL_CODE_ALIGN`]).
    pub code_align: usize,
}

impl fmt::Debug for NativeImpl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeImpl")
            .field("abi", &self.abi)
            .field("extent", &self.extent)
            .field("code_len", &self.code_len)
            .field("code_align", &self.code_align)
            .finish_non_exhaustive()
    }
}

impl PartialEq for NativeImpl {
    fn eq(&self, other: &Self) -> bool {
        self.isa == other.isa
            && self.abi == other.abi
            && self.extent == other.extent
            && core::ptr::fn_addr_eq(self.entry, other.entry)
            && self.code_len == other.code_len
            && self.code_align == other.code_align
    }
}

impl Eq for NativeImpl {}

/// Execution target key for a [`NativeImpl`] realization: ISA, calling
/// convention, and lattice extent specialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ImplTarget {
    /// Target CPU ISA.
    pub(crate) isa: IsaTag,
    /// Calling convention of the entrypoint.
    pub abi: AbiKind,
    /// Extent specialization of the entrypoint.
    pub extent: ExtentSpec,
}

impl ImplTarget {
    /// Construct an explicit execution target key for cross-arch or AOT use.
    #[must_use]
    pub const fn new(isa: IsaTag, abi: AbiKind, extent: ExtentSpec) -> Self {
        Self { isa, abi, extent }
    }
}

impl NativeImpl {
    /// Construct a validated [`NativeImpl`] with the required 4 KiB
    /// [`KERNEL_CODE_ALIGN`] alignment and non-zero `code_len`.
    ///
    /// # Errors
    ///
    /// Returns [`LinkerError::InvalidNativeImpl`] if `code_len == 0` or
    /// `entry` is not aligned to [`KERNEL_CODE_ALIGN`].
    pub fn new(target: ImplTarget, entry: KernelFn, code_len: usize) -> Result<Self, LinkerError> {
        Self {
            isa: target.isa,
            abi: target.abi,
            extent: target.extent,
            entry,
            code_len,
            code_align: KERNEL_CODE_ALIGN,
        }
        .validate()
    }

    /// Override `code_align` and re-validate alignment invariants.
    ///
    /// # Errors
    ///
    /// Returns [`LinkerError::InvalidNativeImpl`] if `code_align < KERNEL_CODE_ALIGN`,
    /// is not a power of two, or `self.entry` is not aligned to `code_align`.
    pub fn with_code_align(mut self, code_align: usize) -> Result<Self, LinkerError> {
        self.code_align = code_align;
        self.validate()
    }

    /// Validate `code_len`, `code_align`, and `entry` alignment.
    ///
    /// # Errors
    ///
    /// Returns [`LinkerError::InvalidNativeImpl`] if any invariant is violated.
    pub fn validate(self) -> Result<Self, LinkerError> {
        if self.code_len == 0 {
            return Err(LinkerError::InvalidNativeImpl("code_len must be non-zero"));
        }
        if self.code_align < KERNEL_CODE_ALIGN || !self.code_align.is_power_of_two() {
            return Err(LinkerError::InvalidNativeImpl(
                "code_align must be a power of two >= 4096",
            ));
        }
        if !(self.entry as usize).is_multiple_of(self.code_align) {
            return Err(LinkerError::InvalidNativeImpl(
                "entry address violates required code alignment",
            ));
        }
        Ok(self)
    }

    /// Validate and convert a `#[repr(C)]` [`CEntryPoint`] into a [`NativeImpl`].
    ///
    /// # Errors
    ///
    /// Returns [`LinkerError::InvalidNativeImpl`] if any field is invalid or
    /// `entry` violates the 4 KiB alignment invariant.
    pub fn try_from_c(raw: &CEntryPoint) -> Result<Self, LinkerError> {
        let extent = ExtentSpec::from_c(raw.extent_kind, raw.extent)
            .ok_or(LinkerError::InvalidNativeImpl("invalid CEntryPoint extent"))?;
        let target = ImplTarget {
            isa: raw.isa,
            abi: raw.abi,
            extent,
        };
        Self::new(target, raw.entry, raw.code_len)
    }
}

/// `#[repr(C)]` entrypoint descriptor exported in `.rodata` / `__DATA_CONST`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CEntryPoint {
    /// Target CPU ISA.
    pub isa: IsaTag,
    /// Calling convention kind.
    pub abi: AbiKind,
    /// `0` = `Fixed([w, h])`, `1` = `Dynamic` (reserved).
    pub extent_kind: u8,
    /// Reserved padding byte; must be `0`.
    pub _reserved: u8,
    /// `[width, height]` when `extent_kind == 0`; `[0, 0]` when `Dynamic`.
    pub extent: [u32; 2],
    /// 4 KiB-aligned native symbol address.
    pub entry: KernelFn,
    /// Byte length of emitted machine code.
    pub code_len: usize,
}

/// `#[repr(C)]` declared parameter binding descriptor exported in `.rodata` /
/// `__DATA_CONST`.
///
/// Maps a declared parameter (or flattened record field `param.field`) in
/// declaration order to its runtime index in `ctx[0]`, or
/// [`PARAM_SLOT_DROPPED`] (`u32::MAX`) if dropped by compilation.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CParamDesc {
    /// Pointer to NUL-terminated UTF-8 parameter name bytes.
    pub name_ptr: *const u8,
    /// Byte length of the parameter name, excluding the trailing NUL terminator.
    pub name_len: usize,
    /// Semantic sort (`UniformSort::Real = 0`, `UniformSort::Count = 1`).
    pub sort: UniformSort,
    /// Reserved padding bytes; must be `0`.
    pub _reserved: [u8; 3],
    /// Index in `ctx[0]` (`0..uniforms`), or [`PARAM_SLOT_DROPPED`] if dropped.
    pub slot: u32,
}

// SAFETY: `CParamDesc` is an immutable read-only descriptor pointing to static
// NUL-terminated UTF-8 name bytes.
unsafe impl Sync for CParamDesc {}

/// `#[repr(C)]` per-kernel discovery descriptor exported by `.o`/`.a`/`.so`/`.dylib`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ExternalKernelDesc {
    /// Must equal [`ABI_MAGIC`] (`*b"PFLK"`).
    pub magic: [u8; 4],
    /// Must equal [`ABI_VERSION_TAG`] (`0x0001_8005` for `v1alpha5`).
    pub abi_version: u32,
    /// Feature bits ([`FLAG_HAS_IR_BODY`], [`FLAG_HAS_COST_MATRIX`], [`FLAG_HAS_FACTORIZATION`]).
    pub flags: u32,
    /// Declared buffer/table slot count (`ctx[2]` length).
    pub tables: u32,
    /// Runtime uniform slot count (`ctx[0]` length).
    pub uniforms: u32,
    /// Reserved padding; must be `0`.
    pub _reserved: u32,
    /// Stable 64-bit [`PortableKey`] digest.
    pub portable_key: u64,
    /// Primary `Collapse` compile-cache digest (`jit_cache::key_digest`).
    pub cache_digest: u64,
    /// Pointer to NUL-terminated UTF-8 entry name, or null if anonymous.
    pub name_ptr: *const u8,
    /// Byte length of the entry name excluding NUL (`0` if `name_ptr` is null).
    pub name_len: usize,
    /// Pointer to `params_len` [`CParamDesc`] records in declaration order.
    pub params_ptr: *const CParamDesc,
    /// Number of declared parameter bindings at `params_ptr`.
    pub params_len: usize,
    /// Pointer to `entries_len` [`CEntryPoint`] records.
    pub entries_ptr: *const CEntryPoint,
    /// Number of entries at `entries_ptr`.
    pub entries_len: usize,
    /// Pointer to `.pixelflow` encoded contract / optional wire IR bytes.
    pub meta_ptr: *const u8,
    /// Byte length of `.pixelflow` payload at `meta_ptr`.
    pub meta_len: usize,
}

// SAFETY: `ExternalKernelDesc` is an immutable read-only metadata descriptor
// pointing to static `.rodata`/`.pixelflow` symbols in an object or shared library.
unsafe impl Sync for ExternalKernelDesc {}

/// `#[repr(C)]` bulk manifest exported as the static data symbol
/// [`MANIFEST_SYMBOL`] (`pixelflow_manifest_v1alpha5`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CManifest {
    /// Pointer to `len` pointers to [`ExternalKernelDesc`].
    pub ptr: *const *const ExternalKernelDesc,
    /// Number of descriptors in the manifest.
    pub len: usize,
}

// SAFETY: `CManifest` is an immutable read-only table of static descriptors.
unsafe impl Sync for CManifest {}

/// Specific reason a wire IR stream failed validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireErrorKind {
    /// Stream ended before the current field or node completed.
    UnexpectedEof,
    /// Trailing unconsumed bytes after the final node.
    TrailingBytes,
    /// Node stream was empty (no root node).
    EmptyNodeStream,
    /// Declared buffer count exceeds `u16::MAX` (the `BufferId` address space).
    TooManyBuffers(usize),
    /// Retired canonical tag (`11` or `12`).
    RetiredTag(u8),
    /// Unrecognized canonical node tag (`>= 18`).
    UnknownTag(u8),
    /// Invalid `Var` index (retired `2..=3` or `>= 64`).
    InvalidVar(u8),
    /// Invalid `Lit::Mask` byte (neither `0` nor `1`).
    InvalidMaskLit(u8),
    /// Unknown `OpCode` byte.
    UnknownOpCode(u8),
    /// `OpKind` cannot appear as an `ExprData::Op` node or child count disagrees with arity.
    InvalidOpArity {
        /// Decoded operation.
        op: OpKind,
        /// Child count encoded in the wire stream.
        count: usize,
    },
    /// Child canonical ID `child >= current_node_id` (violates post-order acyclicity).
    ChildOutOfBounds {
        /// Encoded child canonical ID.
        child: u32,
        /// Current node's canonical ID.
        current: u32,
    },
    /// Buffer slot out of bounds or extents disagree with the wire header table.
    InvalidBufferSlot(u16),
    /// Uniform slot out of bounds of the wire header table.
    InvalidUniformSlot(u64),
    /// Uniform sort byte not recognized.
    InvalidUniformSort(u8),
    /// Uniform default presence byte not recognized (expected `0` or `1`).
    InvalidUniformDefault(u8),
    /// Uniform admitted domain encoding is malformed or default is inadmissible.
    InvalidUniformAdmits,
    /// Uniform binding-stage byte is not a valid uniform stage (`Schedule` or `Frame`)
    /// or disagrees with the canonical node tag (`8` vs `17`).
    InvalidUniformStage(u8),
    /// Caller's uniform domain is not a subset of the callee's assumed domain.
    IncompatibleUniformDomain(u64),
    /// Caller's uniform binding stage disagrees with the callee's schema stage.
    IncompatibleUniformStage(u64),
    /// `FoldHeader::from_bits` rejected the encoded header or fold bounds violated L3.
    InvalidFoldHeader,
    /// `Precision` proof record failed structural or error-budget validation.
    InvalidPrecision,
    /// Entry or parameter name is not valid UTF-8 or contains an interior NUL byte.
    InvalidUtf8,
    /// Accumulated `CostMatrix` / `OperationMatrix` operation count overflowed `u128`.
    Overflow,
    /// Encoded [`Factorization`] violated structural, ordering, strictness, or L5 invariants.
    InvalidFactorization,
}

impl fmt::Display for WireErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnexpectedEof => f.write_str("unexpected end of wire stream"),
            Self::TrailingBytes => f.write_str("trailing bytes after wire payload"),
            Self::EmptyNodeStream => f.write_str("wire node stream is empty"),
            Self::TooManyBuffers(n) => {
                write!(f, "buffer table length {n} exceeds maximum {}", u16::MAX)
            }
            Self::RetiredTag(tag) => write!(f, "retired canonical node tag {tag}"),
            Self::UnknownTag(tag) => write!(f, "unknown canonical node tag {tag}"),
            Self::InvalidVar(v) => write!(f, "invalid Var index {v} (allowed: 0, 1, 4..=63)"),
            Self::InvalidMaskLit(b) => write!(f, "invalid mask literal byte {b} (expected 0 or 1)"),
            Self::UnknownOpCode(c) => write!(f, "unknown OpCode byte {c}"),
            Self::InvalidOpArity { op, count } => {
                write!(f, "op {op:?} does not accept {count} children")
            }
            Self::ChildOutOfBounds { child, current } => {
                write!(f, "child canonical id {child} >= current node id {current}")
            }
            Self::InvalidBufferSlot(s) => write!(f, "invalid buffer slot {s}"),
            Self::InvalidUniformSlot(s) => write!(f, "invalid uniform slot {s}"),
            Self::InvalidUniformSort(s) => write!(f, "invalid uniform sort byte {s}"),
            Self::InvalidUniformDefault(b) => {
                write!(f, "invalid uniform default flag byte {b} (expected 0 or 1)")
            }
            Self::InvalidUniformAdmits => {
                f.write_str("malformed uniform admitted domain or inadmissible default")
            }
            Self::InvalidUniformStage(s) => {
                write!(
                    f,
                    "invalid or mismatched uniform binding stage byte {s} (expected Schedule=1 or Frame=2)"
                )
            }
            Self::IncompatibleUniformDomain(s) => {
                write!(
                    f,
                    "caller uniform slot {s} domain is wider than callee requires"
                )
            }
            Self::IncompatibleUniformStage(s) => {
                write!(
                    f,
                    "caller uniform slot {s} binding stage disagrees with callee schema"
                )
            }
            Self::InvalidFoldHeader => f.write_str("invalid FoldHeader or fold bound"),
            Self::InvalidPrecision => f.write_str("invalid Precision proof or certificate"),
            Self::InvalidUtf8 => f.write_str("invalid UTF-8 or interior NUL in metadata string"),
            Self::Overflow => f.write_str("operation count overflowed u128"),
            Self::InvalidFactorization => {
                f.write_str("malformed or non-canonical Factorization metadata")
            }
        }
    }
}

/// Errors returned by static linking, dynamic linking, object emission, and wire IR validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LinkerError {
    /// Wire envelope magic did not match [`ABI_MAGIC`].
    InvalidMagic {
        /// Actual 4 bytes found.
        found: [u8; 4],
    },
    /// ABI version tag did not match [`ABI_VERSION`] exactly.
    VersionMismatch {
        /// Version expected by this build.
        expected: AbiVersion,
        /// Raw `u32` version tag found in the artifact.
        found_raw: u32,
    },
    /// Canonical wire IR stream failed validation.
    InvalidWireIr {
        /// Byte offset within the stream where validation failed.
        offset: usize,
        /// Specific validation failure.
        reason: WireErrorKind,
    },
    /// Static linking attempted to inline an opaque kernel unit that has no IR body.
    OpaqueRefCannotInline {
        /// Portable identity of the opaque referent.
        key: PortableKey,
    },
    /// A `Ref` or `Apply` referenced a [`PortableKey`] not present in the
    /// resolver or registry.
    UnresolvedRef {
        /// Missing portable identity.
        key: PortableKey,
    },
    /// Native realization metadata failed validation (alignment, size, etc.).
    InvalidNativeImpl(&'static str),
    /// A different contract is already registered under this portable identity.
    Collision {
        /// Colliding portable identity.
        key: PortableKey,
    },
    /// Emitting a native relocatable object file failed.
    ObjectEmit(alloc::string::String),
    /// Filesystem I/O or system linker (`cc`) invocation failed.
    Io(alloc::string::String),
    /// Dynamic shared-object loading (`dlopen`/`dlsym`) or manifest registration failed.
    DynamicLoad(alloc::string::String),
}

impl fmt::Display for LinkerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic { found } => {
                write!(
                    f,
                    "invalid ABI magic {found:02x?}, expected {ABI_MAGIC:02x?}"
                )
            }
            Self::VersionMismatch {
                expected,
                found_raw,
            } => match AbiVersion::from_u32(*found_raw) {
                Some(found) => write!(
                    f,
                    "ABI version mismatch: expected {expected}, found {found}"
                ),
                None => write!(
                    f,
                    "ABI version mismatch: expected {expected}, found raw tag {found_raw:#010x}"
                ),
            },
            Self::InvalidWireIr { offset, reason } => {
                write!(f, "invalid wire IR at byte {offset}: {reason}")
            }
            Self::OpaqueRefCannotInline { key } => {
                write!(f, "cannot inline opaque KernelRef {key} without an IR body")
            }
            Self::UnresolvedRef { key } => {
                write!(f, "unresolved KernelRef portable key {key}")
            }
            Self::InvalidNativeImpl(msg) => write!(f, "invalid native impl: {msg}"),
            Self::Collision { key } => {
                write!(f, "portable key collision for {key}")
            }
            Self::ObjectEmit(msg) => write!(f, "object emission failed: {msg}"),
            Self::Io(msg) => write!(f, "linker I/O failed: {msg}"),
            Self::DynamicLoad(msg) => write!(f, "dynamic load failed: {msg}"),
        }
    }
}

impl core::error::Error for LinkerError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::arena::{BufferDecl, BufferIdentity, ExprArena, UniformDecl, UniformIdentity};
    use crate::ir::kind::OpKind;

    fn dummy_aligned_fn(pages: usize) -> KernelFn {
        // SAFETY: Never invoked; tests only inspect address alignment and identity.
        unsafe { core::mem::transmute::<usize, KernelFn>(pages * KERNEL_CODE_ALIGN) }
    }

    /// The folder is the independent witness of which ops answer with a
    /// mask, so an op added later cannot fall through to `Real` unnoticed.
    #[test]
    fn every_comparison_is_a_mask_at_the_root_and_as_a_record_field() {
        let masks: Vec<OpKind> = OpKind::all()
            .filter(|op| op.takes(2))
            .filter(|op| {
                matches!(
                    op.eval_binary(Lit::Real(1.0), Lit::Real(2.0)),
                    Some(Lit::Mask(_))
                )
            })
            .collect();
        for expected in [
            OpKind::Lt,
            OpKind::Le,
            OpKind::Gt,
            OpKind::Ge,
            OpKind::Eq,
            OpKind::Ne,
            OpKind::AbsLt,
            OpKind::AbsLe,
            OpKind::AbsGt,
            OpKind::AbsGe,
        ] {
            assert!(
                masks.contains(&expected),
                "{expected:?} did not fold to a mask"
            );
        }
        for op in masks {
            let mut a = ExprArena::new();
            let (x, y) = (a.push_var(0), a.push_var(1));
            let compare = a.push_binary(op, x, y);
            assert_eq!(
                infer_range_sort(a.term(compare)),
                RangeSort::Mask,
                "{op:?} at the root"
            );
            let record = a.push_nary(OpKind::Tuple, &[x, compare]);
            assert_eq!(
                infer_range_sort(a.term(record)),
                RangeSort::Record(vec![FieldSort::Real, FieldSort::Mask]),
                "{op:?} as a record field"
            );
        }
    }

    /// The folder is the witness for every op it can evaluate: whatever
    /// sort of literal an op folds to, for whatever sorts of argument, is
    /// the sort the contract gives the op over arguments of those sorts.
    ///
    /// One case is a choice and not a fact the folder can witness: an `If`
    /// whose arms differ in sort folds to whichever arm its mask names, and
    /// the contract cannot read the mask, so it names the true arm's sort.
    /// The test holds the contract to that choice for both masks.
    ///
    /// `Lookup`, `RawLookup`, `Gather` and `RawGather` read a table the
    /// folder does not hold, so nothing here checks their sorts.
    #[test]
    fn every_op_the_folder_evaluates_has_the_sort_it_folds_to() {
        const ARGUMENTS: [Lit; 4] = [
            Lit::Real(1.0),
            Lit::Int(3),
            Lit::Mask(true),
            Lit::Mask(false),
        ];
        let mut folded_to: Vec<(OpKind, FieldSort)> = Vec::new();
        let mut check = |op: OpKind, args: &[Lit], folded: Option<Lit>| {
            let Some(folded) = folded else { return };
            let mut a = ExprArena::new();
            let children: Vec<_> = args.iter().map(|&lit| a.push_lit(lit)).collect();
            let node = a.push_nary(op, &children);
            assert_eq!(
                *a.term(node).node().get(),
                ExprData::Op(op),
                "the arena folded {op:?}, so the sort read was a literal's"
            );
            let expected = match (op, args) {
                (OpKind::If, &[_, yes, no]) if lit_sort(yes) != lit_sort(no) => lit_sort(yes),
                _ => lit_sort(folded),
            };
            assert_eq!(
                infer_range_sort(a.term(node)),
                scalar_range(expected),
                "{op:?} of {args:?} folds to {folded:?}"
            );
            let x = a.push_var(0);
            let record = a.push_nary(OpKind::Tuple, &[x, node]);
            assert_eq!(
                infer_range_sort(a.term(record)),
                RangeSort::Record(vec![FieldSort::Real, expected]),
                "{op:?} of {args:?} as a record field"
            );
            folded_to.push((op, expected));
        };
        for op in OpKind::all() {
            for x in ARGUMENTS {
                check(op, &[x], op.eval_unary(x));
                for y in ARGUMENTS {
                    check(op, &[x, y], op.eval_binary(x, y));
                    for z in ARGUMENTS {
                        check(op, &[x, y, z], op.eval_ternary(x, y, z));
                    }
                }
            }
        }
        for word in [
            OpKind::TruncToInt,
            OpKind::Bits,
            OpKind::IAdd,
            OpKind::ISub,
            OpKind::IMul,
            OpKind::IMin,
            OpKind::IMax,
            OpKind::Shl,
            OpKind::Shr,
            OpKind::Sar,
            OpKind::BitXor,
            OpKind::BitAnd,
            OpKind::BitOr,
            OpKind::Popcount,
            OpKind::UAddSat,
            OpKind::UMin,
            OpKind::BitMatXor,
            OpKind::BitMatOr,
            OpKind::IDot,
            OpKind::UDot,
            OpKind::UIDot,
            OpKind::If,
        ] {
            assert!(
                folded_to.contains(&(word, FieldSort::Int)),
                "{word:?} never folded to a word, so nothing checked its sort"
            );
        }
        for (op, sort) in [
            (OpKind::If, FieldSort::Real),
            (OpKind::If, FieldSort::Mask),
            (OpKind::BitAnd, FieldSort::Mask),
            (OpKind::BitOr, FieldSort::Mask),
            (OpKind::Float, FieldSort::Real),
            (OpKind::IntToFloat, FieldSort::Real),
        ] {
            assert!(
                folded_to.contains(&(op, sort)),
                "{op:?} never folded to a {sort:?}, so nothing checked that sort"
            );
        }
    }

    /// A bitwise and, or or, of a word and a real answers in one sort
    /// whichever operand comes first, as the operation does.
    #[test]
    fn a_bitwise_ops_sort_does_not_depend_on_its_operands_order() {
        for op in [OpKind::BitAnd, OpKind::BitOr] {
            let mut a = ExprArena::new();
            let real = a.push_var(0);
            let word = a.push_unary(OpKind::Bits, real);
            let mask = a.push_binary(OpKind::Lt, real, real);
            for (x, y, sort) in [
                (word, real, RangeSort::Int),
                (word, mask, RangeSort::Int),
                (real, mask, RangeSort::Real),
                (mask, mask, RangeSort::Mask),
            ] {
                let forward = a.push_binary(op, x, y);
                let backward = a.push_binary(op, y, x);
                assert_eq!(infer_range_sort(a.term(forward)), sort, "{op:?}");
                assert_eq!(infer_range_sort(a.term(backward)), sort, "{op:?} swapped");
            }
        }
    }

    /// A record's field is one scalar, so a record as a field has no sort
    /// to sign, and the contract refuses it by name.
    #[test]
    #[should_panic(expected = "a record of 2 fields where one scalar is read")]
    fn a_record_as_a_records_field_is_refused() {
        let mut a = ExprArena::new();
        let (x, y) = (a.push_var(0), a.push_var(1));
        let inner = a.push_nary(OpKind::Tuple, &[x, y]);
        let outer = a.push_nary(OpKind::Tuple, &[x, inner]);
        let _ = infer_range_sort(a.term(outer));
    }

    /// A fold answers in its monoid's carrier, and a reference in its
    /// referent's range. The bitwise or is shared by masks and words, so a
    /// fold under it answers in its body's sort, the same sort the unrolled
    /// or of the identity and that body answers in.
    #[test]
    fn a_fold_and_a_reference_have_the_sort_of_what_they_stand_for() {
        use crate::ir::{Bits, Int, KernelStore};
        let sum = Kernel::sum_over(4, |i| i.mul(&Kernel::x()));
        let any = Kernel::any_over(4, |i| i.lt(&Kernel::x()));
        let count = Int::sum_over(0..4, |i| i.trunc_to_int().int())
            .bits()
            .into_kernel();
        let all = Kernel::all_over(4, |i| i.lt(&Kernel::x()));
        let reached = Bits::or_over(0..4, |i| i.trunc_to_int()).into_kernel();
        let parity = Bits::xor_over(0..4, |i| i.trunc_to_int()).into_kernel();
        for (kernel, sort) in [
            (sum, RangeSort::Real),
            (any, RangeSort::Mask),
            (all, RangeSort::Mask),
            (count, RangeSort::Int),
            (reached, RangeSort::Int),
            (parity, RangeSort::Int),
        ] {
            assert!(
                matches!(kernel.term().node().get(), ExprData::Fold(_)),
                "the kernel under test is not a fold"
            );
            assert_eq!(infer_range_sort(kernel.term()), sort);
            let mut a = ExprArena::new();
            let named = a.push_ref(KernelStore::intern(&kernel));
            assert_eq!(infer_range_sort(a.term(named)), sort);
            let x = a.push_var(0);
            let record = a.push_nary(OpKind::Tuple, &[x, named]);
            let RangeSort::Record(fields) = infer_range_sort(a.term(record)) else {
                panic!("a tuple's range is a record");
            };
            assert_eq!(scalar_range(fields[1]), sort);
        }

        let mut a = ExprArena::new();
        let clear = a.push_lit(Lit::Mask(false));
        let x = a.push_var(0);
        let word = a.push_unary(OpKind::TruncToInt, x);
        let unrolled = a.push_binary(OpKind::BitOr, clear, word);
        assert_eq!(infer_range_sort(a.term(unrolled)), RangeSort::Int);
    }

    #[test]
    fn abi_version_release_switch_enforces_exact_match() {
        assert_eq!(ABI_VERSION.major, 1);
        assert_eq!(ABI_VERSION.stage, AbiStage::Alpha(5));
        assert_eq!(ABI_VERSION.to_u32(), 0x0001_8005);
        assert_eq!(AbiVersion::from_u32(ABI_VERSION_TAG), Some(ABI_VERSION));
        assert!(ABI_VERSION.check(ABI_VERSION).is_ok());

        let v1_stable = AbiVersion {
            major: 1,
            stage: AbiStage::Stable,
        };
        assert_eq!(v1_stable.to_u32(), 0x0001_0000);
        assert_eq!(AbiVersion::from_u32(0x0001_0000), Some(v1_stable));
        assert_eq!(
            ABI_VERSION.check(v1_stable),
            Err(LinkerError::VersionMismatch {
                expected: ABI_VERSION,
                found_raw: v1_stable.to_u32(),
            })
        );

        let v1_alpha1 = AbiVersion {
            major: 1,
            stage: AbiStage::Alpha(1),
        };
        assert_eq!(
            ABI_VERSION.check(v1_alpha1),
            Err(LinkerError::VersionMismatch {
                expected: ABI_VERSION,
                found_raw: v1_alpha1.to_u32(),
            })
        );

        let previous = AbiVersion {
            major: 1,
            stage: AbiStage::Alpha(4),
        };
        assert_eq!(
            ABI_VERSION.check(previous),
            Err(LinkerError::VersionMismatch {
                expected: ABI_VERSION,
                found_raw: previous.to_u32(),
            })
        );

        assert_eq!(AbiVersion::from_u32(0x0001_8000), None);
        assert_eq!(AbiVersion::from_u32(0x0001_0001), None);
    }

    #[test]
    fn portable_key_ignores_process_local_minted_identities() {
        let build = || {
            let mut a = ExprArena::new();
            let b = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 16,
                height: 8,
            });
            let u = a.declare_uniform(UniformDecl {
                id: UniformIdentity::mint(),
                default: Some(2.5),
            });
            let buf = a.push_buffer(b);
            let x = a.push_var(0);
            let y = a.push_var(1);
            let g = a.push_ternary(OpKind::Gather, buf, x, y);
            let ul = a.push_uniform(u);
            let root = a.push_binary(OpKind::Add, g, ul);
            (a, root)
        };

        let (a1, r1) = build();
        let (a2, r2) = build();
        assert_ne!(
            a1.term(r1).key(),
            a2.term(r2).key(),
            "process-local KernelKey distinguishes distinct minted identities"
        );
        let c1 = Contract::from_term(a1.term(r1));
        let c2 = Contract::from_term(a2.term(r2));
        assert_eq!(
            c1.portable_key, c2.portable_key,
            "PortableKey is invariant to process-local minted buffer/uniform IDs"
        );
        assert_eq!(c1.signature, c2.signature);
    }

    #[test]
    fn native_impl_enforces_alignment_and_nonzero_length() {
        let aligned = dummy_aligned_fn(4);
        let neon_64 = ImplTarget {
            isa: IsaTag::Neon,
            abi: AbiKind::Collapse,
            extent: ExtentSpec::Fixed([64, 64]),
        };
        let ok = NativeImpl::new(neon_64, aligned, 256);
        assert!(ok.is_ok());

        assert!(matches!(
            NativeImpl::new(neon_64, aligned, 0),
            Err(LinkerError::InvalidNativeImpl(_))
        ));

        let avx2_64 = ImplTarget {
            isa: IsaTag::Avx2,
            abi: AbiKind::Collapse,
            extent: ExtentSpec::Fixed([64, 64]),
        };
        assert!(matches!(
            NativeImpl::new(avx2_64, aligned, 256).and_then(|n| n.with_code_align(2048)),
            Err(LinkerError::InvalidNativeImpl(_))
        ));

        // SAFETY: Never invoked; only address alignment is checked.
        let misaligned: KernelFn = unsafe { core::mem::transmute::<usize, KernelFn>(4096 + 16) };
        let avx512_dyn = ImplTarget {
            isa: IsaTag::Avx512,
            abi: AbiKind::Collapse,
            extent: ExtentSpec::Dynamic,
        };
        assert!(matches!(
            NativeImpl::new(avx512_dyn, misaligned, 256),
            Err(LinkerError::InvalidNativeImpl(_))
        ));
    }

    #[test]
    fn cost_matrix_counts_ops_by_variance_projection() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let c = a.push_const(3.0);
        let y_sq = a.push_binary(OpKind::Mul, y, y);
        let sum = a.push_binary(OpKind::Add, x, y_sq);
        let root = a.push_binary(OpKind::Mul, sum, c);

        let cm = CostMatrix::from_term(a.term(root));
        assert!(cm.entries.contains(&CostMatrixEntry {
            projection: Variance::Y,
            op: OpKind::Mul,
            count: 1,
        }));
        assert!(cm.entries.contains(&CostMatrixEntry {
            projection: Variance::COORDS,
            op: OpKind::Add,
            count: 1,
        }));
        assert!(cm.entries.contains(&CostMatrixEntry {
            projection: Variance::COORDS,
            op: OpKind::Mul,
            count: 1,
        }));
        let expected = OperationSummary::from_linked(&a, root).matrix(|_| 0);
        assert_eq!(cm.to_operation_matrix(), expected);
    }

    #[test]
    fn cost_matrix_preserves_fold_trip_counts_and_round_trips_operation_matrix() {
        let folded = Kernel::sum_over(12, |i| Kernel::x().mul(i).sin().add(&Kernel::y()));
        let expected = folded.operations().matrix(|h| {
            h.known_range()
                .map_or(crate::search::egraph::DEFAULT_UNKNOWN_TRIPS, |r| r.len())
        });
        let cm = CostMatrix::from_term(folded.term());
        assert_eq!(cm.to_operation_matrix(), expected);
        assert_eq!(
            cm.to_operation_matrix().row(Variance::COORDS)[OpKind::Sin],
            12
        );
        assert_eq!(
            cm.to_operation_matrix().row(Variance::COORDS)[OpKind::Mul],
            12
        );
        // 12 body Adds + 11 fold-combiner Adds = 23.
        assert_eq!(
            cm.to_operation_matrix().row(Variance::COORDS)[OpKind::Add],
            24
        );

        let with_overhead = CostMatrix::from_operation_matrix(&expected, 42);
        assert_eq!(with_overhead.call_overhead, 42);
        assert_eq!(with_overhead.to_operation_matrix(), expected);
    }

    /// Law L2 — Pullback Homomorphism (Functoriality):
    /// identity, transpose involution, constant projection, coupled collapse,
    /// and contravariant warp composition.
    #[test]
    fn factorization_pullback_satisfies_functoriality_laws() {
        let phi = Factorization {
            cuts: alloc::vec![
                FactorCut {
                    bound_set: Variance::CONST,
                    wire_fields: alloc::vec![FieldSort::Real],
                    ops: alloc::vec![CutOpCount {
                        op: OpKind::Exp,
                        count: 1,
                    }],
                },
                FactorCut {
                    bound_set: Variance::X,
                    wire_fields: alloc::vec![FieldSort::Real, FieldSort::Mask],
                    ops: alloc::vec![CutOpCount {
                        op: OpKind::Sin,
                        count: 2,
                    }],
                },
                FactorCut {
                    bound_set: Variance::Y,
                    wire_fields: alloc::vec![FieldSort::Int],
                    ops: alloc::vec![CutOpCount {
                        op: OpKind::Cos,
                        count: 3,
                    }],
                },
            ],
        };

        // Identity warp preserves factorization identically.
        let id = [Variance::X, Variance::Y];
        assert_eq!(phi.pullback(id, Variance::COORDS), phi);

        // Transpose warp swaps X and Y cuts while keeping CONST fixed.
        let swap = [Variance::Y, Variance::X];
        let swapped = phi.pullback(swap, Variance::COORDS);
        assert_eq!(
            swapped.cut(Variance::CONST),
            phi.cut(Variance::CONST),
            "CONST stays CONST under transpose"
        );
        assert_eq!(
            swapped.cut(Variance::X).unwrap().ops,
            phi.cut(Variance::Y).unwrap().ops,
            "Y cut becomes X cut under transpose"
        );
        assert_eq!(
            swapped.cut(Variance::Y).unwrap().ops,
            phi.cut(Variance::X).unwrap().ops,
            "X cut becomes Y cut under transpose"
        );
        // Transpose involution: swap*(swap*(phi)) == phi.
        assert_eq!(swapped.pullback(swap, Variance::COORDS), phi);

        // Constant projection (CONST, Y): X cut hoists into CONST and merges with CONST.
        let proj = [Variance::CONST, Variance::Y];
        let projected = phi.pullback(proj, Variance::COORDS);
        assert!(projected.cut(Variance::X).is_none());
        let const_cut = projected.cut(Variance::CONST).expect("CONST cut");
        assert_eq!(const_cut.wire_fields.len(), 3);
        assert!(const_cut.ops.contains(&CutOpCount {
            op: OpKind::Exp,
            count: 1,
        }));
        assert!(const_cut.ops.contains(&CutOpCount {
            op: OpKind::Sin,
            count: 2,
        }));
        assert_eq!(projected.cut(Variance::Y), phi.cut(Variance::Y));

        // Coupled warp (COORDS, Y): X cut pulls back to COORDS and collapses into residual.
        let coupled = [Variance::COORDS, Variance::Y];
        let collapsed = phi.pullback(coupled, Variance::COORDS);
        assert!(
            collapsed.cut(Variance::X).is_none(),
            "X cut collapses to residual under (x + y, y)"
        );
        assert_eq!(collapsed.cut(Variance::CONST), phi.cut(Variance::CONST));
        assert_eq!(collapsed.cut(Variance::Y), phi.cut(Variance::Y));

        // Contravariant warp composition: (w2 o w1)*(phi) == w2*(w1*(phi)).
        let w1 = [Variance::Y, Variance::X];
        let w2 = [Variance::CONST, Variance::Y];
        let composed_warp = [w1[0].pullback(w2), w1[1].pullback(w2)];
        assert_eq!(
            phi.pullback(composed_warp, Variance::COORDS),
            phi.pullback(w1, Variance::COORDS)
                .pullback(w2, Variance::COORDS)
        );
    }

    /// Law L3 — Associativity & Commutativity of `Factorization::compose`.
    #[test]
    fn factorization_compose_is_associative_and_commutative_monoid() {
        let a = Factorization {
            cuts: alloc::vec![FactorCut {
                bound_set: Variance::X,
                wire_fields: alloc::vec![FieldSort::Real],
                ops: alloc::vec![CutOpCount {
                    op: OpKind::Sin,
                    count: 1,
                }],
            }],
        };
        let b = Factorization {
            cuts: alloc::vec![
                FactorCut {
                    bound_set: Variance::CONST,
                    wire_fields: alloc::vec![FieldSort::Real],
                    ops: alloc::vec![CutOpCount {
                        op: OpKind::Exp,
                        count: 2,
                    }],
                },
                FactorCut {
                    bound_set: Variance::X,
                    wire_fields: alloc::vec![FieldSort::Int],
                    ops: alloc::vec![CutOpCount {
                        op: OpKind::Sin,
                        count: 3,
                    }],
                },
            ],
        };
        let c = Factorization {
            cuts: alloc::vec![FactorCut {
                bound_set: Variance::Y,
                wire_fields: alloc::vec![FieldSort::Mask],
                ops: alloc::vec![CutOpCount {
                    op: OpKind::Cos,
                    count: 4,
                }],
            }],
        };

        // Identity
        assert_eq!(a.compose(&Factorization::empty()), a);
        assert_eq!(Factorization::empty().compose(&a), a);

        // Associativity
        assert_eq!(a.compose(&b).compose(&c), a.compose(&b.compose(&c)));

        // Commutativity of bound sets, total wire widths, and op multisets.
        let ab = a.compose(&b);
        let ba = b.compose(&a);
        assert_eq!(ab.cuts.len(), ba.cuts.len());
        for (ca, cb) in ab.cuts.iter().zip(&ba.cuts) {
            assert_eq!(ca.bound_set, cb.bound_set);
            assert_eq!(ca.wire_fields.len(), cb.wire_fields.len());
            assert_eq!(ca.ops, cb.ops);
        }
    }

    /// Law L3 — Transitive 3-level nesting (`grandparent -> parent -> child`)
    /// preserves lifts across `Ref` and `Apply` without inlining.
    #[test]
    fn factorization_preserves_lifts_across_three_level_nested_calls_without_inlining() {
        use crate::ir::KernelStore;

        // Level 1 (child): sin(x) + cos(y) + x * y
        let child = Kernel::x()
            .sin()
            .add(&Kernel::y().cos())
            .add(&Kernel::x().mul(&Kernel::y()));
        let child_contract = Contract::from_kernel(&child);
        assert_eq!(
            child_contract
                .factorization
                .cut(Variance::X)
                .expect("child X cut")
                .ops,
            alloc::vec![CutOpCount {
                op: OpKind::Sin,
                count: 1,
            }]
        );
        assert_eq!(
            child_contract
                .factorization
                .cut(Variance::Y)
                .expect("child Y cut")
                .ops,
            alloc::vec![CutOpCount {
                op: OpKind::Cos,
                count: 1,
            }]
        );
        let child_ref = KernelStore::intern(&child);

        // Level 2 (parent): Ref(child) + exp(u)
        let mut p_arena = ExprArena::new();
        let u = p_arena.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(1.0),
        });
        let u_node = p_arena.push_uniform(u);
        let exp_u = p_arena.push_unary(OpKind::Exp, u_node);
        let call_c = p_arena.push_ref(child_ref);
        let p_root = p_arena.push_binary(OpKind::Add, call_c, exp_u);
        let parent = Kernel::from_parts(p_arena, p_root);
        let parent_contract = Contract::from_kernel(&parent);
        assert_eq!(
            parent_contract
                .factorization
                .cut(Variance::CONST)
                .expect("parent CONST cut")
                .ops,
            alloc::vec![CutOpCount {
                op: OpKind::Exp,
                count: 1,
            }]
        );
        assert_eq!(
            parent_contract
                .factorization
                .cut(Variance::X)
                .expect("parent preserves child X cut")
                .ops,
            alloc::vec![CutOpCount {
                op: OpKind::Sin,
                count: 1,
            }]
        );
        assert_eq!(
            parent_contract
                .factorization
                .cut(Variance::Y)
                .expect("parent preserves child Y cut")
                .ops,
            alloc::vec![CutOpCount {
                op: OpKind::Cos,
                count: 1,
            }]
        );
        let parent_ref = KernelStore::intern(&parent);

        // Level 3a (grandparent, identity warp): Ref(parent) + abs(y)
        let mut g_id_arena = ExprArena::new();
        let call_p = g_id_arena.push_ref(parent_ref.clone());
        let y = g_id_arena.push_var(1);
        let abs_y = g_id_arena.push_unary(OpKind::Abs, y);
        let g_id_root = g_id_arena.push_binary(OpKind::Add, call_p, abs_y);
        let g_id_contract = Contract::from_term(g_id_arena.term(g_id_root));
        assert_eq!(
            g_id_contract
                .factorization
                .cut(Variance::CONST)
                .expect("grandparent CONST cut")
                .ops,
            alloc::vec![CutOpCount {
                op: OpKind::Exp,
                count: 1,
            }]
        );
        assert_eq!(
            g_id_contract
                .factorization
                .cut(Variance::X)
                .expect("grandparent preserves grandchild X cut")
                .ops,
            alloc::vec![CutOpCount {
                op: OpKind::Sin,
                count: 1,
            }]
        );
        let g_id_y_ops = &g_id_contract
            .factorization
            .cut(Variance::Y)
            .expect("grandparent Y cut")
            .ops;
        assert!(g_id_y_ops.contains(&CutOpCount {
            op: OpKind::Cos,
            count: 1,
        }));
        assert!(g_id_y_ops.contains(&CutOpCount {
            op: OpKind::Abs,
            count: 1,
        }));

        // Level 3b (grandparent, transpose warp (y, x)): Apply(parent, y, x)
        let mut g_swap_arena = ExprArena::new();
        let x = g_swap_arena.push_var(0);
        let y = g_swap_arena.push_var(1);
        let g_swap_root = g_swap_arena.push_apply(parent_ref.clone(), y, x);
        let g_swap_contract = Contract::from_term(g_swap_arena.term(g_swap_root));
        assert_eq!(
            g_swap_contract
                .factorization
                .cut(Variance::CONST)
                .expect("CONST stays CONST under transpose")
                .ops,
            alloc::vec![CutOpCount {
                op: OpKind::Exp,
                count: 1,
            }]
        );
        assert_eq!(
            g_swap_contract
                .factorization
                .cut(Variance::Y)
                .expect("grandchild X cut transposes to Y")
                .ops,
            alloc::vec![CutOpCount {
                op: OpKind::Sin,
                count: 1,
            }]
        );
        assert_eq!(
            g_swap_contract
                .factorization
                .cut(Variance::X)
                .expect("grandchild Y cut transposes to X")
                .ops,
            alloc::vec![CutOpCount {
                op: OpKind::Cos,
                count: 1,
            }]
        );

        // Level 3c (grandparent, constant warp (u2, y)): Apply(parent, u2, y) + x
        let mut g_const_arena = ExprArena::new();
        let u2 = g_const_arena.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(2.0),
        });
        let u2_node = g_const_arena.push_uniform(u2);
        let x = g_const_arena.push_var(0);
        let y = g_const_arena.push_var(1);
        let call_const = g_const_arena.push_apply(parent_ref.clone(), u2_node, y);
        let g_const_root = g_const_arena.push_binary(OpKind::Add, call_const, x);
        let g_const_contract = Contract::from_term(g_const_arena.term(g_const_root));
        let g_const_ops = &g_const_contract
            .factorization
            .cut(Variance::CONST)
            .expect("grandchild X cut hoists to CONST")
            .ops;
        assert!(g_const_ops.contains(&CutOpCount {
            op: OpKind::Exp,
            count: 1,
        }));
        assert!(g_const_ops.contains(&CutOpCount {
            op: OpKind::Sin,
            count: 1,
        }));

        // Level 3d (grandparent, coupled warp (x + y, y)): Apply(parent, x + y, y)
        let mut g_coupled_arena = ExprArena::new();
        let x = g_coupled_arena.push_var(0);
        let y = g_coupled_arena.push_var(1);
        let xy = g_coupled_arena.push_binary(OpKind::Add, x, y);
        let g_coupled_root = g_coupled_arena.push_apply(parent_ref, xy, y);
        let g_coupled_contract = Contract::from_term(g_coupled_arena.term(g_coupled_root));
        assert!(
            g_coupled_contract.factorization.cut(Variance::X).is_none(),
            "grandchild X cut must collapse into residual under coupled warp (x + y, y)"
        );
        assert_eq!(
            g_coupled_contract
                .factorization
                .cut(Variance::CONST)
                .expect("CONST survives coupled warp")
                .ops,
            alloc::vec![CutOpCount {
                op: OpKind::Exp,
                count: 1,
            }]
        );
        assert_eq!(
            g_coupled_contract
                .factorization
                .cut(Variance::Y)
                .expect("Y survives coupled warp")
                .ops,
            alloc::vec![CutOpCount {
                op: OpKind::Cos,
                count: 1,
            }]
        );

        // Explicit no-inlining proof: dummy child body is `x + y` (empty factorization),
        // while `child_contract` supplies a synthetic X cut. `from_term_with_contracts`
        // must pull back the supplied contract without opening the child's body.
        let dummy_child = Kernel::x().add(&Kernel::y());
        assert!(Contract::from_kernel(&dummy_child).factorization.is_empty());
        let dummy_ref = KernelStore::intern(&dummy_child);
        let mut synthetic = Contract::from_kernel(&dummy_child);
        synthetic.factorization = Factorization {
            cuts: alloc::vec![FactorCut {
                bound_set: Variance::X,
                wire_fields: alloc::vec![FieldSort::Real],
                ops: alloc::vec![CutOpCount {
                    op: OpKind::Tan,
                    count: 5,
                }],
            }],
        };
        let mut caller_arena = ExprArena::new();
        let caller_root = caller_arena.push_ref(dummy_ref);
        let caller_contract =
            Contract::from_term_with_contracts(caller_arena.term(caller_root), |_| {
                Some(synthetic.clone())
            });
        assert_eq!(
            caller_contract
                .factorization
                .cut(Variance::X)
                .expect("synthetic X cut preserved without inlining")
                .ops,
            alloc::vec![CutOpCount {
                op: OpKind::Tan,
                count: 5,
            }]
        );
    }

    /// Law L4 — Empty & Degenerate Cases.
    #[test]
    fn derivative_operands_stay_symbolic_while_independent_axes_can_lift() {
        let wave = Kernel::x().sin().by_ref();
        let product = wave.mul(&Kernel::y());
        let derivative = product.dx();
        let field = derivative.add(&Kernel::y().cos());
        let cuts = Contract::from_kernel(&field).factorization;
        assert!(cuts.cut(Variance::X).is_none());
        assert!(cuts.cut(Variance::Y).is_some());
    }

    #[test]
    fn factorization_empty_and_degenerate_cases() {
        // Constant kernel -> empty.
        assert!(
            Contract::from_kernel(&Kernel::constant(42.0))
                .factorization
                .is_empty()
        );

        // Pure X-only kernel with no uniform subexpressions -> empty.
        assert!(
            Contract::from_kernel(&Kernel::x().sin())
                .factorization
                .is_empty()
        );

        // Pure X-only kernel WITH a uniform subexpression -> single CONST cut.
        let mut a = ExprArena::new();
        let u = a.declare_uniform(UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(1.5),
        });
        let u_node = a.push_uniform(u);
        let exp_u = a.push_unary(OpKind::Exp, u_node);
        let x = a.push_var(0);
        let sin_x = a.push_unary(OpKind::Sin, x);
        let root = a.push_binary(OpKind::Add, sin_x, exp_u);
        let x_with_u = Contract::from_term(a.term(root));
        assert_eq!(x_with_u.factorization.cuts.len(), 1);
        assert_eq!(
            x_with_u
                .factorization
                .cut(Variance::CONST)
                .expect("CONST cut in X-only kernel")
                .ops,
            alloc::vec![CutOpCount {
                op: OpKind::Exp,
                count: 1,
            }]
        );

        // Coupled XY kernel with no hoistable subexpressions -> empty.
        assert!(
            Contract::from_kernel(&Kernel::x().add(&Kernel::y()).sin())
                .factorization
                .is_empty()
        );

        // Leaf-only XY kernel (x + y) -> empty.
        assert!(
            Contract::from_kernel(&Kernel::x().add(&Kernel::y()))
                .factorization
                .is_empty()
        );
    }

    /// Law L5 — Operation Conservation (`cut.ops[op] <= M[cut.bound_set, op]`),
    /// including folds, nested `Ref`/`Apply`, shared subexpressions, and double calls.
    #[test]
    fn factorization_conserves_operations_against_cost_matrix() {
        use crate::ir::KernelStore;

        let check_l5 = |contract: &Contract, label: &str| {
            let matrix = contract
                .cost_matrix
                .as_ref()
                .expect("cost_matrix present")
                .to_operation_matrix();
            for cut in &contract.factorization.cuts {
                let row = matrix.row(cut.bound_set);
                for entry in &cut.ops {
                    assert!(
                        entry.count <= row[entry.op],
                        "{label}: cut {:?} op {:?} count {} exceeds CostMatrix row count {}",
                        cut.bound_set,
                        entry.op,
                        entry.count,
                        row[entry.op]
                    );
                }
            }
        };

        // 1. Single kernel with X and Y cuts.
        let single = Kernel::x().sin().add(&Kernel::y().cos());
        check_l5(&Contract::from_kernel(&single), "single");

        // 2. Fold kernel with hoisted Y-only work and X-only fold.
        let folded = Kernel::sum_over(6, |i| Kernel::x().mul(i).sin()).add(&Kernel::y().cos());
        let folded_contract = Contract::from_kernel(&folded);
        assert!(folded_contract.factorization.cut(Variance::X).is_some());
        assert!(folded_contract.factorization.cut(Variance::Y).is_some());
        check_l5(&folded_contract, "folded");

        // 3. Shared subexpression across Ref(child) + sin(x) (no-inlining conservation).
        let child = Kernel::x().sin().add(&Kernel::y());
        let child_ref = KernelStore::intern(&child);
        let mut shared_arena = ExprArena::new();
        let x = shared_arena.push_var(0);
        let sin_x = shared_arena.push_unary(OpKind::Sin, x);
        let call = shared_arena.push_ref(child_ref.clone());
        let shared_root = shared_arena.push_binary(OpKind::Add, call, sin_x);
        let shared_contract = Contract::from_term(shared_arena.term(shared_root));
        assert_eq!(
            shared_contract
                .factorization
                .cut(Variance::X)
                .expect("shared X cut")
                .ops,
            alloc::vec![CutOpCount {
                op: OpKind::Sin,
                count: 2,
            }]
        );
        check_l5(&shared_contract, "shared_ref_and_local");

        // 4. Double Apply of same child.
        let mut dbl_arena = ExprArena::new();
        let x = dbl_arena.push_var(0);
        let y = dbl_arena.push_var(1);
        let one = dbl_arena.push_const(1.0);
        let y1 = dbl_arena.push_binary(OpKind::Add, y, one);
        let c1 = dbl_arena.push_apply(child_ref.clone(), x, y);
        let c2 = dbl_arena.push_apply(child_ref, x, y1);
        let dbl_root = dbl_arena.push_binary(OpKind::Add, c1, c2);
        let dbl_contract = Contract::from_term(dbl_arena.term(dbl_root));
        check_l5(&dbl_contract, "double_apply");
    }
}
