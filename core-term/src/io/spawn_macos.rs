// src/io/spawn_macos.rs

//! Spawn-time file actions and attributes macOS provides but POSIX does not name.

use nix::errno::Errno;
use nix::fcntl::OFlag;
use nix::pty::{PtyMaster, posix_openpt};
use nix::sys::signal::{Signal, kill};
use nix::unistd::Pid;
use std::ffi::{CStr, CString, c_char, c_int, c_ulong};
use std::os::fd::{AsRawFd, BorrowedFd};

/// `POSIX_SPAWN_SETSID`: the libc crate doesn't expose it for Apple targets.
/// Value from macOS `<spawn.h>` (available since 10.13).
pub(crate) const SETSID: c_int = 0x0400;

/// Spawn flag that leaves the child stopped before its first instruction, with
/// its file actions already applied, until [`release`].
///
/// macOS needs the hold: the last close of a PTY's slave side discards output
/// the master has not read, so the child must not be able to exit while the
/// parent still holds a slave fd (see `held_child.rs`).
pub(crate) const START_HELD: c_int = libc::POSIX_SPAWN_START_SUSPENDED;

/// Lets a child spawned with [`START_HELD`] run.
pub(crate) fn release(pid: Pid) -> nix::Result<()> {
    kill(pid, Signal::SIGCONT)
}

unsafe extern "C" {
    // In libSystem since macOS 10.15; the libc crate does not bind it for Apple targets.
    fn posix_spawn_file_actions_addchdir_np(
        actions: *mut libc::posix_spawn_file_actions_t,
        path: *const c_char,
    ) -> c_int;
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
    unsafe { posix_spawn_file_actions_addchdir_np(actions, path) }
}

/// The longest slave path `TIOCPTYGNAME` writes, NUL included (`<sys/ttycom.h>`).
const SLAVE_PATH_BYTES: usize = 128;

/// The path of the slave of the PTY whose master is `master`, as the kernel
/// names it.
///
/// The kernel is asked because libc's lookups from the slave side are not
/// reliable while any process on the machine opens or closes a PTY:
/// `ttyname(3)` on a slave fd failed with `ERANGE` in 2,183 of 3,600 calls
/// with twelve processes doing so, where this ioctl failed in none.
pub(crate) fn slave_path(master: BorrowedFd<'_>) -> nix::Result<CString> {
    let mut path = [0 as c_char; SLAVE_PATH_BYTES];
    // SAFETY: `TIOCPTYGNAME` writes a NUL-terminated path of at most
    // `SLAVE_PATH_BYTES` bytes into the buffer it is given.
    let rc = unsafe {
        libc::ioctl(
            master.as_raw_fd(),
            c_ulong::from(libc::TIOCPTYGNAME),
            path.as_mut_ptr(),
        )
    };
    Errno::result(rc)?;
    // SAFETY: the ioctl succeeded, so `path` holds a NUL within its length.
    Ok(unsafe { CStr::from_ptr(path.as_ptr()) }.to_owned())
}

/// What `posix_openpt` leaves in `errno` when the open collided with another
/// open or close of a PTY anywhere on the machine: `ENXIO`, negated.
const MASTER_COLLISION: c_int = -libc::ENXIO;

/// How many collisions in a row are refused before the open fails. Twelve
/// threads opening and closing 200 PTYs each never collided twice in a row.
const MASTER_ATTEMPTS: usize = 16;

/// Opens the master of a new PTY.
///
/// The kernel can refuse an open that raced another PTY's open or close, in
/// this process or any other, and says so with [`MASTER_COLLISION`]. Nothing
/// was opened and nothing is wrong with the request, so it is made again; no
/// lock here could order the other processes. Any other error, and a run of
/// [`MASTER_ATTEMPTS`] collisions, is returned.
pub(crate) fn open_master(flags: OFlag) -> nix::Result<PtyMaster> {
    let mut collided = Errno::UnknownErrno;
    for _ in 0..MASTER_ATTEMPTS {
        match posix_openpt(flags) {
            Err(_) if Errno::last_raw() == MASTER_COLLISION => {
                collided = Errno::ENXIO;
                log::warn!("PTY master open collided with another PTY; opening again");
            }
            opened => return opened,
        }
    }
    Err(collided)
}
