//! macOS executable code page implementation.
//!
//! Handles `mmap`, `mprotect`, and Apple Silicon instruction cache invalidation.

use core::ptr;
use libc::{
    _SC_PAGESIZE, MAP_ANON, MAP_PRIVATE, PROT_EXEC, PROT_READ, PROT_WRITE, mmap, mprotect, munmap,
    sysconf,
};

use super::{CodePage, CompiledKernel};
use crate::error::CompileError;

/// A mapped, writable code page on macOS.
pub(super) struct MacOsCodePage {
    ptr: *mut u8,
    capacity: usize,
}

#[cfg(target_arch = "aarch64")]
fn sync_instruction_cache(ptr: *mut u8, len: usize) {
    unsafe extern "C" {
        fn sys_icache_invalidate(start: *mut core::ffi::c_void, size: usize);
    }
    unsafe { sys_icache_invalidate(ptr.cast::<core::ffi::c_void>(), len) };
}

#[cfg(not(target_arch = "aarch64"))]
fn sync_instruction_cache(_ptr: *mut u8, _len: usize) {}

impl CodePage for MacOsCodePage {
    fn page_size() -> usize {
        let n = unsafe { sysconf(_SC_PAGESIZE) };
        assert!(n > 0, "sysconf(_SC_PAGESIZE) failed");
        n as usize
    }

    fn map(capacity: usize) -> Result<Self, CompileError> {
        let ptr = unsafe {
            mmap(
                ptr::null_mut(),
                capacity,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANON,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(CompileError::Mmap);
        }
        Ok(Self {
            ptr: ptr.cast::<u8>(),
            capacity,
        })
    }

    fn write(&mut self, code: &[u8]) {
        // `CodePage::from_code` maps `code.len()` rounded up to a page, and
        // nothing else calls this.
        unsafe { ptr::copy_nonoverlapping(code.as_ptr(), self.ptr, code.len()) };
    }

    fn finish(self, len: usize) -> Result<CompiledKernel, CompileError> {
        let rc = unsafe {
            mprotect(
                self.ptr.cast::<libc::c_void>(),
                self.capacity,
                PROT_READ | PROT_EXEC,
            )
        };
        if rc != 0 {
            return Err(CompileError::Mprotect);
        }

        sync_instruction_cache(self.ptr, len);

        let me = core::mem::ManuallyDrop::new(self);
        Ok(CompiledKernel {
            tables: 0,
            ptr: me.ptr,
            len,
            pages: super::Pages::Mapped {
                capacity: me.capacity,
            },
        })
    }
}

impl Drop for MacOsCodePage {
    fn drop(&mut self) {
        // As `CompiledKernel::drop`: the failure is a leak at best and nothing
        // can be done about it here, but it must not pass unremarked. This
        // drop is reached on `finish`'s error paths too.
        let rc = unsafe { munmap(self.ptr.cast::<libc::c_void>(), self.capacity) };
        debug_assert_eq!(
            rc, 0,
            "munmap failed for {:?} ({} bytes)",
            self.ptr, self.capacity
        );
    }
}

/// Link build-time code into this platform's executable text section.
///
/// `$bytes` is one tier's `KernelFn` as `crate::aot` emitted it, as a byte
/// string literal; the result is a [`StaticKernel`](crate::emit::StaticKernel)
/// whose page the loader maps read-execute, like the binary's own functions.
/// The section's name is the platform's, which is why this lives here.
///
/// Not public API: `__static_tiers!` is the one caller.
#[doc(hidden)]
#[macro_export]
macro_rules! __static_text {
    ($bytes:literal) => {{
        #[unsafe(link_section = "__TEXT,__text,regular,pure_instructions")]
        static CODE: $crate::emit::Page<{ $bytes.len() }> = $crate::emit::Page(*$bytes);
        // SAFETY: `$bytes` is a whole kernel from `aot`, now in executable
        // text on a 4 KiB boundary (`Page`).
        unsafe { $crate::emit::StaticKernel::new(&CODE.0) }
    }};
}
