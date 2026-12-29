#[cfg(feature = "audio")]
pub mod audio;
mod connection;
pub mod events;
mod memory;
pub mod platform;
mod refresh;
mod screen_format;
pub mod window;

#[cfg(feature = "audio")]
pub use audio::LinuxAudioSink;
pub use platform::{LinuxOps, set_shared_waker};

/// Where a Linux frame's pixels live: a MIT-SHM segment the X server reads in
/// place, or a heap block copied to it on a display without MIT-SHM. Which,
/// is probed once at startup (`docs/runtime/2026-12-11-zero-copy-presentation.md`
/// §5, PR 2).
pub type PlatformMemory = memory::X11Memory;

pub(super) fn set_memory_limit(bytes: std::num::NonZeroU64) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};
    let requested = libc::rlim_t::try_from(bytes.get())
        .map_err(|_| Error::new(ErrorKind::InvalidInput, "limit does not fit rlim_t"))?;
    // SAFETY: _SC_PAGESIZE takes no pointer argument and has a positive value.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page <= 0 {
        return Err(Error::last_os_error());
    }
    if !bytes.get().is_multiple_of(page as u64) || requested == libc::RLIM_INFINITY {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "limit must be finite and page aligned",
        ));
    }
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: limit is writable for the duration of getrlimit.
    if unsafe { libc::getrlimit(libc::RLIMIT_AS, &mut limit) } != 0 {
        return Err(Error::last_os_error());
    }
    if requested > limit.rlim_cur {
        return Err(Error::new(
            ErrorKind::PermissionDenied,
            "cannot relax the host address-space limit",
        ));
    }
    limit.rlim_cur = requested;
    // SAFETY: limit remains live through the call. Preserve the inherited hard limit.
    if unsafe { libc::setrlimit(libc::RLIMIT_AS, &limit) } != 0 {
        return Err(Error::last_os_error());
    }
    Ok(())
}
