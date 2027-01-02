//! The consuming crate selects its platform before the host author runs.
//! Emit exactly that platform's CPU tiers and device programs. The CPU
//! chooses among compatible tiers at startup, using only guaranteed features.

use crate::codegen::{backend::Backend, linker, msl};
use proc_macro2::{Literal, TokenStream};
use quote::quote;
use std::fmt;

use crate::ir::{Kernel, bounds, kernel::ScalarSource};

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
        device: Option<(DeviceCode, Option<DeviceCode>)>,
        open: &'static [usize],
    ) -> Self {
        Self {
            native: tiers,
            device,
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

/// A kernel's row entry at one shape, compiled at build time for the destination.
#[derive(Debug)]
pub struct Artifact {
    definitions: Vec<u8>,
    arguments: crate::ir::kernel::ArgumentLayout,
    contract: linker::Contract,
    captures: Vec<(usize, std::sync::Arc<[f32]>)>,
    image: Image,
    sort: Sort,
    open: Vec<usize>,
    /// The compile cache's key for this kernel and shape
    /// ([`key_digest`](crate::codegen::jit_cache::key_digest)): what
    /// [`crate::codegen::linker::LinkRegistry::install_compiled`] checks.
    pub digest: u64,
}

type MetalCode = (String, ([u32; 2], u32));
type WebCode = (u32, String, [u32; 2]);

#[derive(Debug, PartialEq)]
enum Image {
    Native {
        arch: ObjectArch,
        tiers: Vec<(IsaTag, Vec<u8>)>,
        device: Option<(MetalCode, Option<MetalCode>)>,
    },
    Web {
        wasm: Vec<u8>,
        plane: WebCode,
        surface: Option<WebCode>,
    },
}

impl Artifact {
    #[cfg(test)]
    pub(crate) fn wasm(&self) -> &[u8] {
        let Image::Web { wasm, .. } = &self.image else {
            panic!("expected a web artifact")
        };
        wasm
    }
    #[cfg(test)]
    fn tiers(self) -> Vec<(IsaTag, Vec<u8>)> {
        let Image::Native { tiers, .. } = self.image else {
            panic!("expected a native artifact")
        };
        tiers
    }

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
        let (ty, import) = if matches!(self.sort, Sort::Word) {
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
        let scalars = scalars.iter().map(|s| match s {
            ScalarSource::Field(i) => quote!(::pixelflow::__private::ScalarSource::Field(#i)),
            ScalarSource::Axis(i) => quote!(::pixelflow::__private::ScalarSource::Axis(#i)),
            ScalarSource::Capture(bits) => {
                quote!(::pixelflow::__private::ScalarSource::Capture(#bits))
            }
        });
        let descriptor = self.static_unit(quote!(::pixelflow::__private));
        quote! {{
            // Cache code, never an instance's input identities.
            static ENTRY: ::std::sync::OnceLock<::pixelflow::__private::linker::LinkedUnit> =
                ::std::sync::OnceLock::new();
            let unit = ENTRY.get_or_init(|| {
                static DESCRIPTOR: ::pixelflow::__private::StaticUnitDesc = #descriptor;
                // SAFETY: the descriptor and all target entries were generated
                // from one typed artifact and live for the life of this binary.
                unsafe { ::pixelflow::__private::linker::register_static_units(
                    ::core::slice::from_ref(&DESCRIPTOR)
                ) }.expect("install linked kernel").pop().expect("missing kernel entry")
            });
            let field: #ty = unit.#import().expect("linked kernel signature");
            field.with_static_inputs(&[#(#planes),*],#arity,#table_count,&[#(#scalars),*],&[#(#tables),*])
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
        let definitions = Literal::byte_string(&self.definitions);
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

        let tiers = match &self.image {
            Image::Native { arch, device, .. } => {
                let code = |isa| {
                    Literal::byte_string(self.tier_bytes(isa).expect("missing destination tier"))
                };
                let cpu = match arch {
                    ObjectArch::AArch64 => {
                        let neon = code(IsaTag::Neon);
                        quote!(neon: #neon)
                    }
                    ObjectArch::X86_64 => {
                        let a = code(IsaTag::Avx2);
                        let b = code(IsaTag::Avx512);
                        quote!(avx2: #a, avx512: #b)
                    }
                };
                let gpu = match device {
                    Some(((metal, ([x, y], lanes)), surface)) => {
                        let texture = match surface {
                            Some((text, ([w, h], width))) => quote!(Some((#text,[#w,#h],#width))),
                            None => quote!(None),
                        };
                        quote!(Some(((#metal,[#x,#y],#lanes),#texture)))
                    }
                    None => quote!(None),
                };
                quote!(#cpu, metal: #gpu)
            }
            Image::Web {
                wasm,
                plane: (kind, wgsl, [tw, th]),
                surface,
            } => {
                let wasm = Literal::byte_string(wasm);
                let fragment = match surface {
                    Some((tag, shader, [fw, fh])) => quote!(Some((#tag,#shader,[#fw,#fh]))),
                    None => quote!(None),
                };
                quote!(wasm: #wasm, wgsl: ((#kind,#wgsl,[#tw,#th]),#fragment))
            }
        };
        let open = &self.open;
        quote! {
            #path::StaticUnitDesc {
                definitions: #definitions,
                portable_key: #portable_key,
                cache_digest: #cache_digest,
                flags: #flags,
                tables: #tables,
                uniforms: #uniforms,
                metadata: #metadata,
                tiers: #path::static_tiers!(#tiers, open: &[#(#open),*]),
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
        let Image::Native { tiers, .. } = &self.image else {
            return None;
        };
        tiers
            .iter()
            .find_map(|(tier, bytes)| (*tier == isa).then_some(bytes.as_slice()))
    }

    /// Extract all tiers compatible with `arch` as [`ObjectCodeEntry`] records
    /// ready for native `.o` emission.
    #[must_use]
    pub fn code_entries(&self, arch: ObjectArch) -> Vec<ObjectCodeEntry> {
        let extent = ExtentSpec::Dynamic;
        let Image::Native {
            arch: destination,
            tiers,
            ..
        } = &self.image
        else {
            panic!("web artifact cannot supply a native object")
        };
        assert_eq!(
            arch, *destination,
            "object architecture differs from compiled lattice"
        );
        tiers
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

/// Destination supplied by the application crate's platform macro.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Platform {
    Cpu(ObjectArch),
    Metal(ObjectArch),
    Web,
}

impl Platform {
    #[cfg(target_arch = "aarch64")]
    pub const HOST: Self = Self::Cpu(ObjectArch::AArch64);
    #[cfg(target_arch = "x86_64")]
    pub const HOST: Self = Self::Cpu(ObjectArch::X86_64);

    /// Consume the target inserted by the application before calling its author.
    pub fn request(input: TokenStream) -> (Self, TokenStream) {
        let mut tokens = input.into_iter();
        let Some(proc_macro2::TokenTree::Ident(arch)) = tokens.next() else {
            panic!("missing PixelFlow destination")
        };
        let platform = match arch.to_string().as_str() {
            "aarch64" => Self::Cpu(ObjectArch::AArch64),
            "x86_64" => Self::Cpu(ObjectArch::X86_64),
            "aarch64_metal" => Self::Metal(ObjectArch::AArch64),
            "x86_64_metal" => Self::Metal(ObjectArch::X86_64),
            "wasm32" => Self::Web,
            other => panic!("unsupported PixelFlow destination {other}"),
        };
        (platform, tokens.collect())
    }
}

use crate::codegen::shader::Sort;

pub(crate) trait Output {
    const SORT: Sort;
}

impl Output for crate::ir::Real {
    const SORT: Sort = Sort::Real;
}
impl Output for crate::ir::Word {
    const SORT: Sort = Sort::Word;
}

impl Platform {
    pub(crate) fn emit<T: Output>(
        self,
        field: &Kernel<T>,
    ) -> Result<Artifact, Box<dyn std::error::Error>> {
        let sort = T::SORT;
        let kernel = &field.expression();
        use crate::codegen::wgsl_compute::ComputeKind;
        use crate::codegen::wgsl_program::Target;
        let slots = &kernel.link_signature().expanded;
        let schedule = bounds::scheduled(slots.uniforms.len());
        let image = match self {
            Self::Cpu(arch) | Self::Metal(arch) => {
                let mut search = crate::search::runtime::RowSearch::for_kernel(kernel, schedule);
                let tiers = Isa::ALL
                    .into_iter()
                    .filter(|isa| arch.accepts_isa(IsaTag::from(*isa)))
                    .map(|isa| {
                        let (machine, tables) = crate::codegen::pipeline::rows_machine(
                            isa.guaranteed(),
                            &mut search,
                            slots,
                        )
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

                let device = if let Self::Metal(_) = self {
                    let metal = |target: msl::Metal| -> Result<_, Box<dyn std::error::Error>> {
                        let linked = msl::Linked::new(kernel, &target, Some(&mut Vec::new()))?;
                        let (source, grid) = linked.compile(kernel, msl::TILE)?;
                        Ok((source, grid.dispatch_geometry()))
                    };
                    let (plane, surface) = match sort {
                        Sort::Real => (metal(msl::Metal::indices())?, None),
                        Sort::Word => (
                            metal(msl::Metal::words())?,
                            Some(metal(msl::Metal {
                                destination: msl::Destination::Texture,
                                ..msl::Metal::words()
                            })?),
                        ),
                        Sort::Mask => {
                            return Err(
                                "a predicate must select an output value before tabulation".into(),
                            );
                        }
                    };
                    Some((plane, surface))
                } else {
                    None
                };
                Image::Native {
                    arch,
                    tiers,
                    device,
                }
            }
            Self::Web => {
                let profile = crate::codegen::web::SimdProfile::Baseline;
                let model = profile.search_model();
                let rows = crate::codegen::schedule::Rows::independent(
                    core::num::NonZeroU32::new(crate::codegen::web::wasm::LANES)
                        .expect("SIMD width"),
                    model,
                );
                let selected = rows.extract(kernel, schedule)?;
                let linked = crate::codegen::backend::linked(&selected, slots);
                let wasm =
                    profile.executable_with_schedule(linked.0.term(linked.1), schedule, model)?;

                let shader = |target| {
                    crate::codegen::wgsl_program::portable(
                        kernel,
                        crate::codegen::wgsl_program::TILE,
                        target,
                    )
                };
                let (compute, surface) = match sort {
                    Sort::Real => (ComputeKind::RealIndices, None),
                    Sort::Word => (ComputeKind::WordIndices, Some(shader(Target::Surface)?)),
                    Sort::Mask => {
                        return Err(
                            "a predicate must select an output value before tabulation".into()
                        );
                    }
                };
                Image::Web {
                    wasm,
                    plane: shader(Target::Compute(compute))?,
                    surface,
                }
            }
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
                        .map(ScalarSource::Field)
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
            definitions: linker::Resolver.archive(kernel)?,
            arguments,
            captures,
            contract: linker::Contract::for_image(kernel),
            image,
            sort,
            open,
            digest: crate::codegen::jit_cache::key_digest(kernel, schedule),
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
        for platform in [
            Platform::Metal(ObjectArch::AArch64),
            Platform::Metal(ObjectArch::X86_64),
            Platform::Web,
        ] {
            let a = crate::Lattice::new([19, 7])
                .on(platform)
                .compile(&k)
                .unwrap();
            let resized = crate::Lattice::new([1025, 1])
                .on(platform)
                .compile(&k)
                .unwrap();
            assert_eq!(a.digest, resized.digest);
            assert_eq!(a.image, resized.image);
            match &a.image {
                Image::Native {
                    arch,
                    tiers,
                    device,
                    ..
                } => {
                    assert_eq!(Platform::Metal(*arch), platform);
                    let (_, surface) = device.as_ref().expect("Metal requested");
                    assert_eq!(
                        tiers.len(),
                        if *arch == ObjectArch::AArch64 { 1 } else { 2 }
                    );
                    assert!(tiers.iter().all(|(tag, _)| arch.accepts_isa(*tag)));
                    assert!(
                        surface
                            .as_ref()
                            .unwrap()
                            .0
                            .contains("texture2d<float, access::write>")
                    );
                }
                Image::Web {
                    wasm,
                    plane,
                    surface,
                } => {
                    assert_eq!(platform, Platform::Web);
                    assert!(wasm.starts_with(b"\0asm"));
                    assert!(plane.1.contains("@compute"));
                    assert!(surface.as_ref().unwrap().1.contains("@fragment"));
                }
            }
            assert_eq!(
                a.digest,
                crate::codegen::jit_cache::key_digest(
                    &k.expression(),
                    bounds::scheduled(k.expression().link_signature().expanded.uniforms.len())
                )
            );
        }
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
        let shape = bounds::fixed(EXTENT);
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
            for arch in [ObjectArch::AArch64, ObjectArch::X86_64] {
                for (isa, code) in crate::Lattice::new(EXTENT)
                    .on(Platform::Cpu(arch))
                    .compile(&kernel)
                    .expect("compiles")
                    .tiers()
                {
                    assert!(!holds(&code), "{op:?} linked for {isa:?}");
                }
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
        let running = isa::target();
        for (_, kernel, feature, _) in served() {
            let origin = [crate::ScheduleParam::new(0), crate::ScheduleParam::new(0)];
            let abi = &kernel.link_signature().expanded;
            let axes = bounds::scheduled(abi.uniforms.len());
            let jit = crate::codegen::jit_cache::compile_span(&kernel, origin).expect("compiles");
            let linked = crate::Lattice::new(EXTENT)
                .on(Platform::HOST)
                .compile(&kernel)
                .expect("compiles")
                .tiers();
            let (_, linked) = linked
                .into_iter()
                .find(|&(isa, _)| isa == IsaTag::from(running.isa()))
                .expect("every tier is emitted");
            let mut search = crate::search::runtime::RowSearch::for_kernel(&kernel, axes);
            let (machine, _) =
                crate::codegen::pipeline::rows_machine(running, &mut search, abi).unwrap();
            assert!(jit.kernel.as_bytes() == machine.code);
            let differs = running.features().any(|has| Some(has) == feature);
            assert_eq!(jit.kernel.as_bytes() != linked, differs);
        }
    }
}
