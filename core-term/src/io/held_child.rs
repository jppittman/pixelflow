// src/io/held_child.rs

//! The one place a PTY child is spawned, and the one place it is let run.
//!
//! This module exists for its privacy boundary. The invariant it holds is
//! **a running child and a parent-held slave fd never coexist**, and it holds
//! it by leaving the rest of the crate nothing to break it with: the slave fd
//! is moved in at [`HeldChild::spawn`], and the child's pid comes out only
//! from [`HeldChild::release`], which has dropped that fd by then.

use super::pty::PtyConfig;
use super::spawn;
use anyhow::{Context, Result};
use nix::sys::signal::{Signal, kill};
use nix::sys::wait::waitpid;
use nix::unistd::Pid;
use std::ffi::{CString, OsStr};
use std::io::Error as IoError;
use std::os::unix::io::{AsFd, OwnedFd};

/// A spawned child that has not run yet, and the parent's slave fd.
///
/// On macOS the last close of a PTY's slave side discards whatever the master
/// has not read yet. A child that outlives the parent's slave fd is the last
/// closer itself, at its own exit, and that close keeps its output for the
/// master. A child that exits *before* the parent closes (a `printf` on a
/// loaded machine does, between `posix_spawnp` returning and the parent's fd
/// dropping) leaves the parent holding the last slave fd, and closing it
/// throws the child's whole output away: the master reads EOF and nothing
/// else.
///
/// So the two end in one order — **the parent's slave fd closes, then the
/// child runs** — and that order is the only one this type can express. It
/// owns both halves, its fields are private to this module, and its single
/// consumer, [`release`](Self::release), performs them in sequence.
pub(super) struct HeldChild {
    slave_fd: OwnedFd,
    child: Stopped,
}

impl HeldChild {
    /// Spawns `config`'s command on the slave side of a PTY, held.
    ///
    /// Takes the slave fd by value: after this call the caller has no slave
    /// fd to keep open past the child's start.
    pub(super) fn spawn(config: &PtyConfig, slave_fd: OwnedFd) -> Result<Self> {
        let child = posix_spawn(config, &slave_fd)?;
        Ok(Self { slave_fd, child })
    }

    /// Closes the parent's slave fd, then lets the child run.
    pub(super) fn release(self) -> Result<Pid> {
        let Self { slave_fd, child } = self;
        drop(slave_fd);
        child.resume()
    }
}

/// A child that is not running, and will not without [`resume`](Self::resume).
///
/// Dropped unresumed, it is killed and reaped: nothing else holds its pid, so
/// nothing else could ever let it run or clean it up.
struct Stopped(Pid);

impl Stopped {
    fn resume(self) -> Result<Pid> {
        // On failure `self` drops here, which kills and reaps the child.
        spawn::release(self.0)
            .with_context(|| format!("Failed to release held PTY child {}", self.0))?;
        let pid = self.0;
        std::mem::forget(self);
        Ok(pid)
    }
}

impl Drop for Stopped {
    fn drop(&mut self) {
        let pid = self.0;
        match kill(pid, Signal::SIGKILL).and_then(|()| waitpid(pid, None)) {
            Ok(status) => log::warn!("Held PTY child {pid} dropped unreleased; killed: {status:?}"),
            Err(e) => log::error!("Held PTY child {pid} dropped unreleased and not reaped: {e}"),
        }
    }
}

/// Spawn the PTY child via `posix_spawnp`, never `fork`; see
/// `NixPty::spawn_with_config` for why.
fn posix_spawn(config: &PtyConfig, slave_fd: &OwnedFd) -> Result<Stopped> {
    use std::os::unix::ffi::OsStringExt;

    // All heap work happens here in the parent, before the spawn call.
    let slave_path =
        nix::unistd::ttyname(slave_fd.as_fd()).context("Failed to resolve PTY slave path")?;
    let slave_path = CString::new(slave_path.into_os_string().into_vec())
        .context("PTY slave path contains NUL")?;
    let exe = CString::new(config.command_executable).context("Command executable contains NUL")?;
    let working_directory = config
        .working_directory
        .map(|dir| CString::new(dir.as_os_str().to_owned().into_vec()))
        .transpose()
        .context("Working directory contains NUL")?;
    let mut argv: Vec<CString> = Vec::with_capacity(config.args.len() + 1);
    argv.push(exe.clone());
    for arg in config.args {
        argv.push(CString::new(*arg).context("Command argument contains NUL")?);
    }
    // Inherit the parent environment, but advertise CoreTerm's capabilities
    // instead of inheriting the launcher's TERM (which may be "dumb").
    let mut env: Vec<CString> = std::env::vars_os()
        .filter(|(key, _)| key != OsStr::new("TERM"))
        .map(|(key, value)| {
            let mut kv = key.into_vec();
            kv.push(b'=');
            kv.extend(value.into_vec());
            CString::new(kv).context("Environment variable contains NUL")
        })
        .collect::<Result<_>>()?;
    env.push(CString::new("TERM=screen-256color").expect("static TERM value contains no NUL"));

    let mut argv_ptrs: Vec<*mut libc::c_char> = argv
        .iter()
        .map(|s| s.as_ptr() as *mut libc::c_char)
        .collect();
    argv_ptrs.push(std::ptr::null_mut());
    let mut env_ptrs: Vec<*mut libc::c_char> = env
        .iter()
        .map(|s| s.as_ptr() as *mut libc::c_char)
        .collect();
    env_ptrs.push(std::ptr::null_mut());

    let mut pid: libc::pid_t = 0;
    let rc = unsafe {
        let mut actions: libc::posix_spawn_file_actions_t = std::mem::zeroed();
        let mut attr: libc::posix_spawnattr_t = std::mem::zeroed();
        libc::posix_spawn_file_actions_init(&mut actions);
        libc::posix_spawnattr_init(&mut attr);

        // Child (in order): setsid via attr flag, then open the slave as
        // stdin — the open is what acquires the controlling terminal,
        // since by then the child is a session leader — then clone it to
        // stdout/stderr.
        libc::posix_spawn_file_actions_addopen(
            &mut actions,
            libc::STDIN_FILENO,
            slave_path.as_ptr(),
            libc::O_RDWR,
            0,
        );
        libc::posix_spawn_file_actions_adddup2(
            &mut actions,
            libc::STDIN_FILENO,
            libc::STDOUT_FILENO,
        );
        libc::posix_spawn_file_actions_adddup2(
            &mut actions,
            libc::STDIN_FILENO,
            libc::STDERR_FILENO,
        );
        // A directory that cannot be entered fails the spawn itself, so
        // the error surfaces below rather than as a shell in the wrong place.
        if let Some(dir) = &working_directory {
            spawn::add_chdir(&mut actions, dir.as_ptr());
        }

        // Reset every signal disposition and unblock everything. Rust
        // sets SIGPIPE to SIG_IGN, and ignored dispositions survive
        // exec — without this, `foo | head` pipelines in the shell
        // would never terminate on a closed pipe.
        let mut default_signals: libc::sigset_t = std::mem::zeroed();
        libc::sigfillset(&mut default_signals);
        libc::posix_spawnattr_setsigdefault(&mut attr, &default_signals);
        let mut empty_mask: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut empty_mask);
        libc::posix_spawnattr_setsigmask(&mut attr, &empty_mask);
        libc::posix_spawnattr_setflags(
            &mut attr,
            (spawn::SETSID
                | libc::POSIX_SPAWN_SETSIGDEF
                | libc::POSIX_SPAWN_SETSIGMASK
                | spawn::START_HELD) as libc::c_short,
        );

        let rc = libc::posix_spawnp(
            &mut pid,
            exe.as_ptr(),
            &actions,
            &attr,
            argv_ptrs.as_ptr(),
            env_ptrs.as_ptr(),
        );

        libc::posix_spawn_file_actions_destroy(&mut actions);
        libc::posix_spawnattr_destroy(&mut attr);
        rc
    };

    if rc != 0 {
        // posix_spawn reports errors as a return value, not via errno.
        return Err(IoError::from_raw_os_error(rc))
            .with_context(|| format!("Failed to spawn command '{}'", config.command_executable));
    }
    Ok(Stopped(Pid::from_raw(pid)))
}
