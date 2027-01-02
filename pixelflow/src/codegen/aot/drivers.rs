//! Target selection for the host author. The target macro supplies the
//! specialization before any kernel is authored.
use super::*;
mod metal;
pub(crate) use metal::Code as DeviceCode;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
#[derive(Clone, Copy)]
pub struct Native(ObjectArch);
#[derive(Clone, Copy)]
pub struct Simd;
#[derive(Clone, Copy)]
pub struct WebGpu;

#[cfg(target_arch = "aarch64")]
pub const HOST: Linker<Native> = native(ObjectArch::AArch64);
#[cfg(target_arch = "x86_64")]
pub const HOST: Linker<Native> = native(ObjectArch::X86_64);
pub const WEB: Linker<(Simd, WebGpu)> = Linker((Simd, WebGpu));
pub const fn native(arch: ObjectArch) -> Linker<Native> {
    Linker(Native(arch))
}
pub const fn accelerated(arch: ObjectArch) -> Linker<(Native, metal::Metal)> {
    Linker((Native(arch), metal::Metal(arch)))
}

impl Driver for Native {
    fn link(self, input: &mut Input<'_>, image: &mut Image) -> Result<()> {
        let kernel = input.selections.kernel;
        let arch = self.0;
        let slots = &kernel.link_signature().expanded;
        let schedule = bounds::scheduled(slots.uniforms.len());
        let mut search = crate::search::runtime::RowSearch::for_kernel(kernel, schedule);
        let tiers = Isa::ALL
            .into_iter()
            .filter(|isa| arch.accepts_isa(IsaTag::from(*isa)))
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
            .collect::<std::result::Result<Vec<_>, AotError>>()?;

        let code = |tag| {
            Literal::byte_string(
                &tiers
                    .iter()
                    .find(|(t, _)| *t == tag)
                    .expect("missing CPU tier")
                    .1,
            )
        };
        image.entries = match arch {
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
        image.object = Some((arch, tiers));
        Ok(())
    }
}

impl Driver for Simd {
    fn link(self, input: &mut Input<'_>, image: &mut Image) -> Result<()> {
        let kernel = input.selections.kernel;
        let slots = &kernel.link_signature().expanded;
        let schedule = bounds::scheduled(slots.uniforms.len());
        let profile = crate::codegen::web::SimdProfile::Baseline;
        let model = profile.search_model();
        let lanes = core::num::NonZeroU32::new(crate::codegen::web::wasm::LANES).expect("SIMD width");
        let linked = input.selections.rows(lanes, schedule, model)?;
        let wasm = profile.executable_with_schedule(linked.0.term(linked.1), schedule, model)?;

        let bytes = Literal::byte_string(&wasm);
        image.entries = quote!(wasm: #bytes);
        #[cfg(test)]
        {
            image.module = wasm;
        }
        Ok(())
    }
}

impl Driver for WebGpu {
    fn link(self, Input { selections, sort }: &mut Input<'_>, image: &mut Image) -> Result<()> {
        use crate::codegen::wgsl_compute::ComputeKind;
        use crate::codegen::wgsl_program::Target;
        let mut shader = |target| {
            crate::codegen::wgsl_program::portable(
                selections,
                crate::codegen::wgsl_program::TILE,
                target,
            )
        };
        let (compute, surface) = match sort {
            Sort::Real => (ComputeKind::RealIndices, None),
            Sort::Word => (ComputeKind::WordIndices, Some(shader(Target::Surface)?)),
            Sort::Mask => {
                return Err("a predicate must select an output value before tabulation".into());
            }
        };

        let (kind, wgsl, [tw, th]) = shader(Target::Compute(compute))?;
        let fragment = match surface {
            Some((tag, text, [w, h])) => quote!(Some((#tag,#text,[#w,#h]))),
            None => quote!(None),
        };
        image
            .entries
            .extend(quote!(, device: ((#kind,#wgsl,[#tw,#th]),#fragment)));
        Ok(())
    }
}

// The proc-macro ABI carries tokens, not Rust types. Consume the target
// selector at this one boundary and monomorphize the author for each driver.
// Neither the author nor Linker can query which specialization was supplied.
#[doc(hidden)]
#[macro_export]
macro_rules! __with_linker {
    ($input:expr, |$linker:ident, $args:ident| $body:block) => {{
        use $crate::__private::{aot as __aot, linker::ObjectArch as __Arch};
        let mut tokens = $input.into_iter();
        let selector = tokens
            .next()
            .expect("missing kernel author selector")
            .to_string();
        let $args = tokens.collect::<proc_macro::TokenStream>();
        match selector.as_str() {
            "aarch64" => {
                let $linker = __aot::native(__Arch::AArch64);
                $body
            }
            "x86_64" => {
                let $linker = __aot::native(__Arch::X86_64);
                $body
            }
            "aarch64_metal" => {
                let $linker = __aot::accelerated(__Arch::AArch64);
                $body
            }
            "x86_64_metal" => {
                let $linker = __aot::accelerated(__Arch::X86_64);
                $body
            }
            "wasm32" => {
                let $linker = __aot::WEB;
                $body
            }
            other => panic!("unknown kernel author selector {other}"),
        }
    }};
}
