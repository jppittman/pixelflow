// src/io/spawn_linux.rs

//! Spawn-time file actions and attributes glibc provides but POSIX does not name.

use nix::errno::Errno;
use nix::fcntl::OFlag;
use nix::pty::{PtyMaster, posix_openpt};
use nix::unistd::Pid;
use std::ffi::{CStr, CString, c_char, c_int};
use std::os::fd::{AsRawFd, BorrowedFd};

/// `POSIX_SPAWN_SETSID`.
pub(crate) const SETSID: c_int = libc::POSIX_SPAWN_SETSID;

/// No hold on Linux, and none needed: a slave's output is queued on the
/// master's side as it is written, and stays readable there after every slave
/// fd has closed, whichever process closes last (see `held_child.rs`).
pub(crate) const START_HELD: c_int = 0;

/// A child spawned with [`START_HELD`] is already running.
pub(crate) fn release(_pid: Pid) -> nix::Result<()> {
    Ok(())
}

/// Adds a `chdir` to `path` to the child's spawn-time file actions.
///
/// # Safety
/// `actions` must be initialized and `path` a NUL-terminated string that
/// outlives the spawn.
pub(crate) unsafe fn add_chdir(
    actions: *mut libc::posix_spawn_file_actions_t,
    path: *const c_char,
) -> c_int {
    unsafe { libc::posix_spawn_file_actions_addchdir_np(actions, path) }
}

/// Room for `/dev/pts/` and any slave number.
const SLAVE_PATH_BYTES: usize = 64;

/// The path of the slave of the PTY whose master is `master`, as the kernel
/// names it.
pub(crate) fn slave_path(master: BorrowedFd<'_>) -> nix::Result<CString> {
    let mut path = [0 as c_char; SLAVE_PATH_BYTES];
    // SAFETY: `ptsname_r` writes a NUL-terminated path of at most the length
    // it is given.
    let rc = unsafe { libc::ptsname_r(master.as_raw_fd(), path.as_mut_ptr(), path.len()) };
    // `ptsname_r` returns the error number itself.
    if rc != 0 {
        return Err(Errno::from_raw(rc));
    }
    // SAFETY: the call succeeded, so `path` holds a NUL within its length.
    Ok(unsafe { CStr::from_ptr(path.as_ptr()) }.to_owned())
}

/// Opens the master of a new PTY.
pub(crate) fn open_master(flags: OFlag) -> nix::Result<PtyMaster> {
    posix_openpt(flags)
}
