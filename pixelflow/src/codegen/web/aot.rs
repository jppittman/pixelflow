//! Static SIMD modules use the same directory ABI as dynamically emitted ones.
use crate::codegen::emit::CompiledKernel;
use crate::codegen::linker::{ExtentSpec, LinkerError, NativeImpl};

/// A linked, process-lifetime module emitted by the build compiler.
#[derive(Clone, Copy)]
pub struct LinkedTiers {
    bytes: Option<&'static [u8]>,
    pub(crate) device: Option<(DeviceCode, Option<DeviceCode>)>,
    pub(crate) open: &'static [usize],
}

impl core::fmt::Debug for LinkedTiers {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("LinkedTiers(..)")
    }
}

pub(crate) type DeviceCode = (u32, &'static str, [u32; 2]);

impl LinkedTiers {
    #[doc(hidden)]
    pub const fn __from_raw(
        module: &'static [u8],
        device: (DeviceCode, Option<DeviceCode>),
        open: &'static [usize],
    ) -> Self {
        Self {
            bytes: Some(module),
            device: Some(device),
            open,
        }
    }

    #[cfg(test)]
    pub(crate) const fn empty() -> Self {
        Self {
            bytes: None,
            device: None,
            open: &[],
        }
    }

    pub(crate) fn implementations(self, _: ExtentSpec) -> Result<Vec<NativeImpl>, LinkerError> {
        Ok(Vec::new())
    }

    pub(crate) fn module(self) -> Result<Option<CompiledKernel>, LinkerError> {
        let Some(bytes) = self.bytes else {
            return Ok(None);
        };
        if !bytes.starts_with(b"\0asm\x01\0\0\0") {
            return Err(LinkerError::InvalidNativeImpl(
                "invalid linked Wasm module header",
            ));
        }
        Ok(Some(CompiledKernel::new(bytes.into())))
    }
}

/// Pass the consuming crate's destination to the host kernel author.
#[macro_export]
macro_rules! platform_kernel {
    ($($author:ident)::+ $(, $input:tt)*) => {
        $($author)::+!(wasm32 $($input)*)
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __static_tiers {
    (wasm: $wasm:literal, device: $device:expr, open: $open:expr $(,)?) => {
        $crate::__private::aot::LinkedTiers::__from_raw($wasm, $device, $open)
    };
}
