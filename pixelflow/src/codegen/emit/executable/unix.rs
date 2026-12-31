//! Unix (Linux and macOS) executable code page implementation.
//!
//! Handles `mmap`, `mprotect`, and architecture/OS-specific instruction cache
//! synchronization.

use core::ptr;
use libc::{
    _SC_PAGESIZE, MAP_ANON, MAP_PRIVATE, PROT_EXEC, PROT_READ, PROT_WRITE, mmap, mprotect, munmap,
    sysconf,
};

use super::{CodePage, CompiledKernel};
use crate::codegen::error::CompileError;

/// A mapped, writable code page on Linux or macOS.
pub(super) struct UnixCodePage {
    ptr: *mut u8,
    capacity: usize,
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn sync_instruction_cache(ptr: *mut u8, len: usize) {
    use core::arch::asm;

    let start = ptr as usize;
    let end = start + len;

    let ctr: u64;
    unsafe {
        asm!("mrs {ctr}, ctr_el0", ctr = out(reg) ctr, options(nomem, nostack, preserves_flags))
    };
    let dline = 4usize << ((ctr >> 16) & 0xF);
    let iline = 4usize << (ctr & 0xF);

    let mut addr = start & !(dline - 1);
    while addr < end {
        unsafe { asm!("dc cvau, {addr}", addr = in(reg) addr, options(nostack, preserves_flags)) };
        addr += dline;
    }
    unsafe { asm!("dsb ish", options(nostack, preserves_flags)) };

    let mut addr = start & !(iline - 1);
    while addr < end {
        unsafe { asm!("ic ivau, {addr}", addr = in(reg) addr, options(nostack, preserves_flags)) };
        addr += iline;
    }
    unsafe { asm!("dsb ish", "isb", options(nostack, preserves_flags)) };
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn sync_instruction_cache(ptr: *mut u8, len: usize) {
    unsafe extern "C" {
        fn sys_icache_invalidate(start: *mut core::ffi::c_void, size: usize);
    }
    unsafe { sys_icache_invalidate(ptr.cast::<core::ffi::c_void>(), len) };
}

#[cfg(not(target_arch = "aarch64"))]
fn sync_instruction_cache(_ptr: *mut u8, _len: usize) {}

impl CodePage for UnixCodePage {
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

impl Drop for UnixCodePage {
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

#[cfg(target_os = "linux")]
mod static_text {
    /// Link build-time code into this platform's executable text section.
    ///
    /// `$bytes` is one tier's `KernelFn` as `crate::codegen::aot` emitted it, as a byte
    /// string literal; the result is a [`StaticKernel`](crate::codegen::emit::StaticKernel)
    /// whose page the loader maps read-execute, like the binary's own functions.
    /// The section's name is the platform's, which is why this lives here.
    ///
    /// Not public API: `__static_tiers!` is the one caller.
    #[doc(hidden)]
    #[macro_export]
    macro_rules! __static_text {
        ($bytes:expr) => {{
            #[unsafe(link_section = ".text")]
            static CODE: $crate::__private::emit::Page<{ ($bytes).len() }> =
                $crate::__private::emit::Page(*($bytes));
            // SAFETY: `$bytes` is a whole kernel from `aot`, now in executable
            // text on a 4 KiB boundary (`Page`).
            unsafe { $crate::__private::emit::StaticKernel::new(&CODE.0) }
        }};
    }
}

#[cfg(target_os = "macos")]
mod static_text {
    /// Link build-time code into this platform's executable text section.
    ///
    /// `$bytes` is one tier's `KernelFn` as `crate::codegen::aot` emitted it, as a byte
    /// string literal; the result is a [`StaticKernel`](crate::codegen::emit::StaticKernel)
    /// whose page the loader maps read-execute, like the binary's own functions.
    /// The section's name is the platform's, which is why this lives here.
    ///
    /// Not public API: `__static_tiers!` is the one caller.
    #[doc(hidden)]
    #[macro_export]
    macro_rules! __static_text {
        ($bytes:expr) => {{
            #[unsafe(link_section = "__TEXT,__text,regular,pure_instructions")]
            static CODE: $crate::__private::emit::Page<{ ($bytes).len() }> =
                $crate::__private::emit::Page(*($bytes));
            // SAFETY: `$bytes` is a whole kernel from `aot`, now in executable
            // text on a 4 KiB boundary (`Page`).
            unsafe { $crate::__private::emit::StaticKernel::new(&CODE.0) }
        }};
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::UnixCodePage;
    use crate::codegen::emit::executable::CodePage;

    /// `CompiledKernel`'s `Drop` (not this file's `UnixCodePage::drop` —
    /// `finish` wraps `self` in `ManuallyDrop` before that impl ever runs) is
    /// what owns unmapping the flipped page, and nothing in this crate reads
    /// it back to notice if that stopped happening: a `Drop` reduced to a
    /// no-op would leak every kernel this process ever compiled, silently.
    ///
    /// Ask the kernel for the exact address back with `MAP_FIXED_NOREPLACE`
    /// rather than scanning `/proc/self/maps`: reading that file is itself an
    /// allocation, large enough on a real process to plausibly reuse the
    /// single freed page by coincidence before it's inspected, which is
    /// exactly the false "still mapped" a scan can't tell apart from a real
    /// one. `MAP_FIXED_NOREPLACE` asks the kernel to place a mapping at this
    /// precise address and refuses instead of overlapping if anything is
    /// already there — the two outcomes `Drop` running or not would produce.
    #[test]
    fn dropping_the_executable_code_unmaps_the_page() {
        // The probe is `MAP_FIXED_NOREPLACE` at the dropped page's address:
        // it succeeds only if nothing is mapped there. That distinguishes a
        // leak from a race by *persistence*, not by one attempt. A page the
        // drop failed to unmap occupies its own address every time; an
        // address another test thread happened to reuse between the drop and
        // the probe (the harness runs tests in parallel, and every JIT and
        // every large allocation is an `mmap`) is taken once and the next
        // fresh page lands somewhere else. So a leak fails every attempt and
        // a race fails at most a few, which is what the bound is for.
        const ATTEMPTS: usize = 8;
        let len = <UnixCodePage as CodePage>::page_size();
        let mut taken: Vec<*const u8> = Vec::new();
        for _ in 0..ATTEMPTS {
            // Content is irrelevant: this page is only ever mapped, never
            // executed.
            let code = [0x90u8];
            let exec = UnixCodePage::from_code(&code).expect("map + flip");
            let addr = exec.as_bytes().as_ptr();
            drop(exec);

            let remap = unsafe {
                libc::mmap(
                    addr.cast::<libc::c_void>().cast_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED_NOREPLACE,
                    -1,
                    0,
                )
            };
            if remap == libc::MAP_FAILED {
                taken.push(addr);
                continue;
            }
            assert_eq!(
                remap.cast::<u8>(),
                addr.cast_mut(),
                "kernel placed the remap elsewhere despite MAP_FIXED_NOREPLACE"
            );
            unsafe { libc::munmap(remap, len) };
            return;
        }
        panic!("every one of {ATTEMPTS} dropped pages is still mapped: {taken:?}");
    }
}
