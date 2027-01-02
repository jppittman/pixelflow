//! Ahead-of-time kernels: a closed [`Kernel`]'s compile, done at build time
//! for every tier, linked into the binary, and made the compile of that
//! kernel again in the process that runs it.
//!
//! [`crate::Lattice::compile`] on [`Targets`] runs the JIT's own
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

use crate::codegen::{backend::Backend, linker, msl};
use proc_macro2::{Literal, TokenStream};
use quote::quote;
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
pub struct LinkedTiers {
    native: &'static [LinkedTier],
    pub(crate) device: Option<(DeviceCode, Option<DeviceCode>)>,
    pub(crate) open: &'static [usize],
}

impl fmt::Debug for LinkedTiers {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("LinkedTiers(..)")
    }
}

pub(crate) type DeviceCode = (&'static str, [u32; 2], u32);

impl LinkedTiers {
    /// Wrap the target's linked static tiers. Not public API: only
    /// `__static_tiers!` and generated resident tables call this.
    #[doc(hidden)]
    #[must_use]
    pub const fn __from_raw(
        tiers: &'static [(IsaTag, crate::codegen::emit::StaticKernel)],
        device: (DeviceCode, Option<DeviceCode>),
        open: &'static [usize],
    ) -> Self {
        Self {
            native: tiers,
            device: Some(device),
            open,
        }
    }

    #[cfg(test)]
    pub(crate) const fn empty() -> Self {
        Self {
            native: &[],
            device: None,
            open: &[],
        }
    }

    pub(crate) fn implementations(
        self,
        extent: ExtentSpec,
    ) -> Result<Vec<NativeImpl>, LinkerError> {
        self.native
            .iter()
            .map(|&(isa, code)| code.to_native_impl(isa, extent))
            .collect()
    }

    pub(crate) fn module(
        self,
    ) -> Result<Option<crate::codegen::emit::CompiledKernel>, LinkerError> {
        Ok(None)
    }
}

/// A kernel's row entry at one shape, compiled at build time for every tier.
#[derive(Debug)]
pub struct Artifact {
    arguments: crate::ir::kernel::ArgumentLayout,
    contract: linker::Contract,
    spans: Vec<(u32, HostImage)>,
    captures: Vec<(usize, std::sync::Arc<[f32]>)>,
    metal: (String, ([u32; 2], u32)),
    web_gpu: (u32, String, [u32; 2]),
    surface: Option<SurfaceCode>,
    open: Vec<usize>,
    /// The lattice extent the code's loops run over, `[x, y]`.
    pub extent: [u32; 2],
    /// The compile cache's key for this kernel and shape
    /// ([`key_digest`](crate::codegen::jit_cache::key_digest)): what
    /// [`crate::codegen::linker::LinkRegistry::install_compiled`] checks.
    pub digest: u64,
    /// One `KernelFn` per tier, as position-independent bytes that must be
    /// placed on a 4 KiB boundary.
    pub tiers: Vec<(IsaTag, Vec<u8>)>,
    /// Portable SIMD directory entry with the same slot order.
    pub wasm: Vec<u8>,
}

#[derive(Debug)]
struct SurfaceCode {
    metal: (String, ([u32; 2], u32)),
    web_gpu: (u32, String, [u32; 2]),
}

impl Artifact {
    /// Install a set of definitions used by authored kernels with live
    /// bindings, such as a record's shared outputs.
    pub fn static_units<'a>(artifacts: impl IntoIterator<Item = &'a Artifact>) -> TokenStream {
        let mut keys = std::collections::BTreeSet::new();
        let descriptors = artifacts
            .into_iter()
            .filter(|a| keys.insert(a.contract.portable_key))
            .map(|a| a.static_unit(quote!(::pixelflow::__private)));
        quote! {{
            static INSTALL: ::std::sync::Once = ::std::sync::Once::new();
            INSTALL.call_once(||{
                static DESCRIPTORS:&[::pixelflow::__private::StaticUnitDesc]=&[#(#descriptors),*];
                // SAFETY: static bytes and ABI come from the same compiler.
                unsafe {::pixelflow::__private::linker::register_static_units(DESCRIPTORS)}
                    .expect("install linked kernel definitions");
            });
        }}
    }

    /// Embed the linked entry and its immutable arguments once per expansion.
    pub fn static_kernel(&self) -> TokenStream {
        let (ty, import) = if self.surface.is_some() {
            (
                quote!(::pixelflow::Kernel<::pixelflow::Word>),
                quote!(word_kernel),
            )
        } else {
            (quote!(::pixelflow::Kernel), quote!(real_kernel))
        };
        let planes = self.captures.iter().map(|(slot, data)| {
            let bytes = Literal::byte_string(
                &data
                    .iter()
                    .flat_map(|n| n.to_le_bytes())
                    .collect::<Vec<_>>(),
            );
            quote!((#slot,#bytes))
        });
        let crate::ir::kernel::ArgumentLayout {
            arity,
            table_count,
            scalars,
            tables,
        } = &self.arguments;
        let descriptor = self.static_unit(quote!(::pixelflow::__private));
        quote! {{
            static ENTRY: ::std::sync::OnceLock<#ty> = ::std::sync::OnceLock::new();
            ENTRY.get_or_init(|| {
                static DESCRIPTOR: ::pixelflow::__private::StaticUnitDesc = #descriptor;
                // SAFETY: the descriptor and all target entries were generated
                // from one typed artifact and live for the life of this binary.
                unsafe { ::pixelflow::__private::linker::register_static_units(
                    ::core::slice::from_ref(&DESCRIPTOR)
                ) }.expect("install linked kernel").pop().expect("missing kernel entry")
                 .#import().expect("linked kernel signature").with_static_inputs(&[#(#planes),*],#arity,#table_count,&[#(#scalars),*],&[#(#tables),*])
            }).clone()
        }}
    }

    /// The ABI available even when no source is retained.
    pub fn contract(&self) -> &linker::Contract {
        &self.contract
    }

    /// Embed the target-selected executable and its ABI, without duplicating source IR.
    pub fn static_unit(&self, path: TokenStream) -> TokenStream {
        let contract = &self.contract;
        let meta_bytes = linker::encode_metadata(&linker::UnitMetadata {
            contract: contract.clone(),
            export: linker::ExportBinding::anonymous(),
            body: None,
        });
        let metadata = Literal::byte_string(&meta_bytes);
        let mut flags = 0;
        if contract.cost_matrix.is_some() {
            flags |= linker::FLAG_HAS_COST_MATRIX;
        }
        if !contract.factorization.is_empty() {
            flags |= linker::FLAG_HAS_FACTORIZATION;
        }
        let portable_key = contract.portable_key.bits();
        let cache_digest = self.digest;
        let tables =
            u32::try_from(contract.signature.buffers.len()).expect("kernel buffer count fits u32");
        let uniforms = u32::try_from(contract.signature.uniforms.len())
            .expect("kernel uniform count fits u32");

        let code = |isa: linker::IsaTag| -> Literal {
            let bytes = self.tier_bytes(isa).expect("AOT lattice emits every tier");
            Literal::byte_string(bytes)
        };
        let (avx2, avx512, neon) = (
            code(linker::IsaTag::Avx2),
            code(linker::IsaTag::Avx512),
            code(linker::IsaTag::Neon),
        );
        let wasm = Literal::byte_string(&self.wasm);
        let [w, h] = self.extent;

        let (metal, ([x, y], lanes)) = &self.metal;
        let (kind, wgsl, [tw, th]) = &self.web_gpu;
        let (texture, fragment) = match &self.surface {
            Some(surface) => {
                let (text, ([w, h], width)) = &surface.metal;
                let (tag, shader, [fw, fh]) = &surface.web_gpu;
                (
                    quote!(Some((#text, [#w,#h], #width))),
                    quote!(Some((#tag, #shader, [#fw, #fh]))),
                )
            }
            None => (quote!(None), quote!(None)),
        };
        let spans = self.spans.iter().map(|(width, image)| {
            let bytes = |tag| {
                Literal::byte_string(
                    &image
                        .tiers
                        .iter()
                        .find(|(isa, _)| *isa == tag)
                        .expect("missing span tier")
                        .1,
                )
            };
            let avx2 = bytes(IsaTag::Avx2);
            let avx512 = bytes(IsaTag::Avx512);
            let neon = bytes(IsaTag::Neon);
            let wasm = Literal::byte_string(&image.wasm);
            quote! {
                (#width, #path::static_tiers!(
                    avx2: #avx2, avx512: #avx512, neon: #neon, wasm: #wasm,
                    metal: ((#metal, [#x, #y], #lanes), None),
                    wgsl: ((#kind, #wgsl, [#tw, #th]), None), open: &[]
                ))
            }
        });
        let open = &self.open;
        quote! {
            #path::StaticUnitDesc {
                extent: [#w, #h],
                portable_key: #portable_key,
                cache_digest: #cache_digest,
                flags: #flags,
                tables: #tables,
                uniforms: #uniforms,
                metadata: #metadata,
                spans: &[#(#spans),*],
                tiers: #path::static_tiers!(
                    avx2: #avx2, avx512: #avx512, neon: #neon, wasm: #wasm,
                    metal: ((#metal, [#x, #y], #lanes), #texture), wgsl: ((#kind, #wgsl, [#tw, #th]), #fragment), open: &[#(#open),*]
                ),
            }
        }
    }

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

/// CPU lattice at build time. A terminal bake evaluates on the build
/// machine, while a compile produces code for every installation target.
pub struct Targets;

use crate::codegen::shader::Sort;

trait Output {
    const SORT: Sort;
}

impl Output for crate::Real {
    const SORT: Sort = Sort::Real;
}
impl<T: crate::Refinement> Output for T {
    const SORT: Sort = Sort::Real;
}
impl Output for crate::Word {
    const SORT: Sort = Sort::Word;
}

impl<T: Output> crate::lattice::LatticeKernel<Targets> for Kernel<T>
where
    Self: crate::lattice::LatticeKernel<crate::Cpu>,
{
    type Program = Result<Artifact, Box<dyn std::error::Error>>;
    type Table = <Self as crate::lattice::LatticeKernel<crate::Cpu>>::Table;

    fn tabulate(&self, grid: &crate::Lattice<Targets>) -> Self::Table {
        crate::Lattice::new(grid.extent).bake(self)
    }

    fn prepare(&self, grid: &crate::Lattice<Targets>) -> Self::Program {
        Targets::emit(&self.expression(), grid.extent, T::SORT)
    }
}

#[derive(Debug)]
struct HostImage {
    tiers: Vec<(IsaTag, Vec<u8>)>,
    wasm: Vec<u8>,
}

impl HostImage {
    fn emit(
        kernel: &Kernel,
        shape: LatticeShape,
        slots: &crate::ir::key::Canonical,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let mut search = crate::search::runtime::RowSearch::for_kernel(kernel, shape);
        let tiers = Isa::ALL
            .into_iter()
            .map(|isa| {
                let (machine, tables) =
                    crate::codegen::pipeline::rows_machine(isa.guaranteed(), &mut search, slots)
                        .map_err(|error| AotError {
                            isa: IsaTag::from(isa),
                            error,
                        })?;
                assert_eq!(
                    tables,
                    slots.buffers.len(),
                    "the row entry reads the tables its link declares"
                );
                Ok((IsaTag::from(isa), machine.code))
            })
            .collect::<Result<Vec<_>, AotError>>()?;
        let profile = crate::codegen::web::SimdProfile::Baseline;
        let model = profile.search_model();
        let rows = crate::codegen::schedule::Rows::independent(
            core::num::NonZeroU32::new(crate::codegen::web::wasm::LANES).expect("SIMD width"),
            model,
        );
        let selected = rows.extract(kernel, shape)?;
        let linked = crate::codegen::backend::linked(&selected, slots);
        let wasm = profile.executable_with_schedule(linked.0.term(linked.1), shape, model)?;
        Ok(Self { tiers, wasm })
    }
}

impl Targets {
    fn emit(
        kernel: &Kernel,
        extent: [u32; 2],
        sort: Sort,
    ) -> Result<Artifact, Box<dyn std::error::Error>> {
        use crate::codegen::wgsl_compute::ComputeKind;
        use crate::codegen::wgsl_program::Target;
        let shape = LatticeShape::new(extent);
        let slots = &kernel.link_signature().expanded;
        let HostImage { tiers, wasm } = HostImage::emit(kernel, shape, slots)?;
        let mut spans = Vec::new();
        {
            let origin = [crate::ScheduleParam::new(0), crate::ScheduleParam::new(0)];
            let field = crate::Manifold::span_field(kernel, origin);
            let mut span_slots = slots.clone();
            span_slots.uniforms.extend(origin.map(|p| p.decl()));
            for size in crate::Manifold::span_shapes() {
                spans.push((
                    size[0],
                    HostImage::emit(
                        &field,
                        LatticeShape::span(size[0], span_slots.uniforms.len()),
                        &span_slots,
                    )?,
                ));
            }
        }
        let metal = |field: &Kernel, target: msl::Metal| -> Result<_, Box<dyn std::error::Error>> {
            let linked = msl::Linked::new(field, &target, Some(&mut Vec::new()))?;
            let (source, grid) = linked.compile(field, shape)?;
            Ok((source, grid.dispatch_geometry()))
        };
        let (plane, compute, surface) = match sort {
            Sort::Mask => {
                return Err("a predicate must select an output value before tabulation".into());
            }
            Sort::Real => (
                metal(kernel, msl::Metal::indices())?,
                ComputeKind::RealIndices,
                None,
            ),
            Sort::Word => (
                metal(kernel, msl::Metal::words())?,
                ComputeKind::WordIndices,
                Some(SurfaceCode {
                    metal: metal(
                        kernel,
                        msl::Metal {
                            destination: msl::Destination::Texture,
                            ..msl::Metal::words()
                        },
                    )?,
                    web_gpu: crate::codegen::wgsl_program::portable(
                        kernel,
                        shape,
                        Target::Surface,
                    )?,
                }),
            ),
        };
        let open = kernel
            .link_signature()
            .expanded
            .buffers
            .iter()
            .enumerate()
            .filter_map(|(i, decl)| {
                kernel
                    .buffer_data()
                    .all(|(id, _)| id != decl.id)
                    .then_some(i)
            })
            .collect();
        let captures = slots
            .buffers
            .iter()
            .enumerate()
            .filter_map(|(i, decl)| {
                kernel
                    .buffer_data()
                    .find(|(id, _)| *id == decl.id)
                    .map(|(_, data)| (i, data.clone()))
            })
            .collect();
        let arguments = kernel
            .argument_layout()
            .map(|a| (*a).clone())
            .unwrap_or_else(|| {
                let scalars: Vec<_> = slots.uniforms.iter().map(|u| u.id).collect();
                let tables = kernel.discrete_inputs();
                let declared_tables: Vec<_> = kernel
                    .buffers()
                    .iter()
                    .filter(|b| kernel.buffer_data().all(|(id, _)| id != b.id))
                    .collect();
                crate::ir::kernel::ArgumentLayout {
                    arity: kernel.uniforms().len(),
                    table_count: declared_tables.len(),
                    scalars: scalars
                        .iter()
                        .map(|id| {
                            kernel
                                .uniforms()
                                .iter()
                                .position(|u| u.id == *id)
                                .expect("linked scalar absent from domain")
                        })
                        .collect(),
                    tables: tables
                        .iter()
                        .map(|p| {
                            declared_tables
                                .iter()
                                .position(|b| p.matches(b))
                                .expect("linked table absent from domain")
                        })
                        .collect(),
                }
            });
        Ok(Artifact {
            arguments,
            captures,
            spans,
            contract: linker::Contract::for_image(kernel),
            metal: plane,
            surface,
            web_gpu: crate::codegen::wgsl_program::portable(
                kernel,
                shape,
                Target::Compute(compute),
            )?,
            open,
            wasm,
            extent,
            digest: crate::codegen::jit_cache::key_digest(kernel, shape),
            tiers,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::emit::native_ops;
    use crate::codegen::isa::{self, Feature, Target};
    use crate::ir::{BitMatrix, Int, Kernel, OpKind, Word};

    #[test]
    fn packed_lattice_emits_plane_and_surface_programs() {
        let k = Kernel::x().add(&Kernel::y()).trunc_to_int();
        let a = crate::Lattice::new([19, 7])
            .on(Targets)
            .compile(&k)
            .unwrap();
        assert!(a.web_gpu.1.contains("@compute"));
        let texture = a.surface.expect("packed programs include presentation");
        assert!(texture.metal.0.contains("texture2d<float, access::write>"));
        assert!(texture.web_gpu.1.contains("@fragment"));
        assert_eq!(
            a.digest,
            crate::codegen::jit_cache::key_digest(&k.expression(), LatticeShape::new(a.extent))
        );
    }

    const MIX: [u32; 2] = [0x9e37_79b1, 0x5bd1_e995];
    const EXTENT: [u32; 2] = [64, 1024];

    /// A word with no pattern, from an index.
    fn mixed(index: u32) -> u32 {
        let spread = index.wrapping_mul(MIX[0]);
        (spread ^ spread >> 15).wrapping_mul(MIX[1])
    }

    /// [`mixed`], as a kernel of an integer-valued index.
    fn mixed_kernel(index: &Kernel) -> Kernel<Word> {
        let times = |word: Kernel<Word>, by: u32| word.int().mul(&Int::constant(by as i32)).bits();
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

    type Product = fn(&BitMatrix, &Kernel<Word>) -> Kernel<Word>;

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
            &mixed_kernel(&sample).xor(&Kernel::<Word>::word(u32::MAX)),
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
        let mut search = crate::search::runtime::RowSearch::new(kernel.term(), shape);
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
        unsafe { code.call(ctx.as_ptr(), out.as_mut_ptr()) };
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
            for (isa, code) in crate::Lattice::new(EXTENT)
                .on(Targets)
                .compile(&kernel)
                .expect("compiles")
                .tiers
            {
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
            let linked = crate::Lattice::new(EXTENT)
                .on(Targets)
                .compile(&kernel)
                .expect("compiles")
                .tiers;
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
