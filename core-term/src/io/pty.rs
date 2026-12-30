// src/os/pty.rs

use anyhow::{Context, Result};
use std::io::{Read, Result as IoResult, Write};
use std::os::unix::io::{AsFd, AsRawFd, OwnedFd, RawFd};
use std::sync::Arc;

use nix::fcntl::{FcntlArg, FdFlag, OFlag, fcntl};
use nix::pty::{grantpt, unlockpt};
use nix::sys::signal::{Signal, kill};
use nix::sys::stat::Mode;
use nix::sys::termios;
use nix::sys::wait::{WaitPidFlag, WaitStatus, waitpid};
use nix::unistd::Pid;

use super::held_child::{HeldChild, Slave};
use super::spawn;
use std::io::{Error as IoError, ErrorKind as IoErrorKind};

/// Configuration for spawning a PTY.
#[derive(Debug, Clone)]
pub struct PtyConfig<'a> {
    /// The executable to run (e.g., "/bin/bash").
    pub command_executable: &'a str,
    /// Arguments to the executable.
    pub args: &'a [&'a str],
    /// Initial columns.
    pub initial_cols: u16,
    /// Initial rows.
    pub initial_rows: u16,
    /// The directory the command starts in; the terminal's own when `None`.
    pub working_directory: Option<&'a std::path::Path>,
}

/// Trait abstracting a PTY channel.
///
/// Allows reading/writing data and managing the PTY session (resizing, PID access).
pub trait PtyChannel: Read + Write + AsRawFd + Send + Sync {
    /// Resizes the PTY window.
    ///
    /// # Parameters
    /// * `cols` - New width in columns.
    /// * `rows` - New height in rows.
    fn resize(&self, cols: u16, rows: u16) -> Result<()>;

    /// Returns the process ID of the child process attached to the PTY.
    fn child_pid(&self) -> Pid;
}

/// Implementation of `PtyChannel` using `nix` for POSIX systems.
#[derive(Debug)]
pub struct NixPty {
    master_fd: Arc<OwnedFd>,
    child_pid: Option<Pid>,
}

impl NixPty {
    fn set_pty_size_internal<Fd: AsFd>(fd: Fd, cols: u16, rows: u16) -> anyhow::Result<()> {
        use nix::pty::Winsize;
        let raw_fd = fd.as_fd().as_raw_fd();
        nix::ioctl_write_ptr_bad!(tcsetwinsize, nix::libc::TIOCSWINSZ, Winsize);
        let winsize = Winsize {
            ws_row: rows,
            ws_col: cols,
            ws_xpixel: 0,
            ws_ypixel: 0,
        };
        unsafe { tcsetwinsize(raw_fd, &winsize) }
            .map_err(|e| anyhow::anyhow!("ioctl TIOCSWINSZ failed for fd {}: {}", raw_fd, e))?;
        log::trace!("NixPty: Set PTY fd {} size to {}x{}", raw_fd, cols, rows);
        Ok(())
    }

    /// Spawns a new process connected to a PTY using the given configuration.
    ///
    /// The child is created with `posix_spawnp`, **never `fork`**. This
    /// process is heavily threaded (actor system; libtest runs tests as
    /// threads), and on macOS `fork` runs libmalloc's atfork handlers, which
    /// take every malloc zone lock. A concurrent fork + allocation reliably
    /// wedges the whole process at 0% CPU (`_xzm_fork_lock_wait` in the
    /// forking thread, `_os_unfair_lock_lock_slow` under `malloc` everywhere
    /// else). `posix_spawn` runs no user-space code in the child: on macOS it
    /// is a kernel-side spawn, on Linux glibc a vfork-style `clone` executing
    /// only direct syscalls — no atfork handlers ever fire.
    ///
    /// The old `pre_exec` work maps onto spawn-native mechanisms
    /// (`held_child.rs`):
    /// - `setsid()`   → `POSIX_SPAWN_SETSID` attribute flag
    /// - `TIOCSCTTY`  → the child *opens the slave path* as fd 0 after
    ///   `setsid`: a session leader's first tty open acquires it as the
    ///   controlling terminal on both Linux and the BSDs
    /// - `dup2(0/1/2)` → file actions (`addopen` + `adddup2`)
    ///
    /// # Threading
    ///
    /// Safe to call from several threads, and while other processes open
    /// and close PTYs of their own. Past the master's own open, which is
    /// made again if it collides (`spawn::open_master`), the PTY is set up
    /// by calls on its master fd, which no other PTY can disturb. `openpty(3)`
    /// and `ttyname(3)` are not used because another PTY can: racing `openpty`
    /// calls failed with a corrupted (negative) errno on macOS, 107 times in
    /// 57,600 calls at 48 threads, and `ttyname` on a slave failed with
    /// `ERANGE` in 2,183 of 3,600 calls with twelve processes opening PTYs.
    ///
    /// The terminal still spawns its one PTY in `main`, before the troupe's
    /// threads exist, and hands it to `PtyTroupe::new`.
    ///
    /// # Parameters
    /// * `config` - Configuration for the PTY and command.
    ///
    /// # Returns
    /// * A new `NixPty` instance in the parent process.
    pub fn spawn_with_config(config: &PtyConfig) -> Result<Self> {
        let (master_fd, held) = Self::open_held(config)?;
        let child_pid = held.release()?;
        Ok(NixPty {
            master_fd: Arc::new(master_fd),
            child_pid: Some(child_pid),
        })
    }

    /// Opens a PTY: its master, and its slave under the name the kernel gives.
    ///
    /// Every step after the master's open is a call on the master's own fd,
    /// so none depends on what any other PTY on the machine is doing.
    /// `openpty(3)` and `ttyname(3)` do: see `spawn::slave_path`.
    fn open_pair() -> Result<(OwnedFd, Slave)> {
        let terminal = OFlag::O_RDWR | OFlag::O_NOCTTY;
        let master = spawn::open_master(terminal).context("Failed to open a PTY master")?;
        grantpt(&master).context("Failed to grant access to the PTY slave")?;
        unlockpt(&master).context("Failed to unlock the PTY slave")?;
        let path = spawn::slave_path(master.as_fd()).context("Failed to name the PTY slave")?;
        let fd = nix::fcntl::open(path.as_c_str(), terminal, Mode::empty())
            .with_context(|| format!("Failed to open the PTY slave {path:?}"))?;
        Ok((OwnedFd::from(master), Slave { fd, path }))
    }

    /// Opens the PTY, configures it, and spawns the child on its slave side.
    ///
    /// The slave fd goes *into* the [`HeldChild`] and does not come back: the
    /// child's pid is obtainable only from [`HeldChild::release`], which closes
    /// that fd first. See [`HeldChild`] for what the ordering protects.
    fn open_held(config: &PtyConfig) -> Result<(OwnedFd, HeldChild)> {
        let (master_fd, slave) = Self::open_pair()?;
        let slave_fd = &slave.fd;

        // Neither parent fd may leak into the child: it re-opens the slave by
        // path, and an inherited master would keep the PTY alive after we
        // close ours.
        Self::set_cloexec(&master_fd)?;
        Self::set_cloexec(slave_fd)?;

        // Configure slave PTY attributes (in the parent, operating on the slave FD).
        // This is safe because slave_fd refers to the same underlying PTY.
        let mut termios_attrs =
            termios::tcgetattr(slave_fd).with_context(|| "Failed to get terminal attributes")?;
        termios::cfmakeraw(&mut termios_attrs);
        termios_attrs.local_flags |= termios::LocalFlags::ISIG;
        termios_attrs.input_flags |= termios::InputFlags::ICRNL;
        termios::tcsetattr(slave_fd, termios::SetArg::TCSANOW, &termios_attrs)
            .with_context(|| "Failed to set terminal attributes to raw mode")?;

        // Size the PTY before the child starts so the shell's first size
        // query already sees the real dimensions.
        Self::set_pty_size_internal(slave_fd, config.initial_cols, config.initial_rows)
            .with_context(|| "Failed to set initial PTY size")?;

        // Everything fallible on the parent's side happens before the spawn:
        // past it there is a held child, and the only step left is releasing it.
        Self::set_fd_nonblocking(&master_fd)
            .with_context(|| "Parent: Failed to set master PTY to non-blocking")?;

        log::debug!(
            "Spawning command: {} with args {:?}",
            config.command_executable,
            config.args
        );

        let held = HeldChild::spawn(config, slave)?;
        log::debug!(
            "Parent: Spawned held child, PTY master FD {}",
            master_fd.as_raw_fd()
        );
        Ok((master_fd, held))
    }

    /// Wraps an fd a test controls as a master with no child behind it.
    #[cfg(test)]
    pub(super) fn from_master(master_fd: OwnedFd) -> Result<Self> {
        Self::set_fd_nonblocking(&master_fd)?;
        Ok(Self {
            master_fd: Arc::new(master_fd),
            child_pid: None,
        })
    }

    /// Creates a clone of the PTY handle for reading.
    /// The clone shares the file descriptor but does not own the child process.
    pub fn try_clone(&self) -> Result<Self> {
        Ok(Self {
            master_fd: self.master_fd.clone(),
            child_pid: None,
        })
    }

    fn set_cloexec<Fd: AsFd>(fd: Fd) -> Result<()> {
        let raw_fd = fd.as_fd().as_raw_fd();
        fcntl(fd.as_fd(), FcntlArg::F_SETFD(FdFlag::FD_CLOEXEC))
            .with_context(|| format!("Failed to set FD_CLOEXEC for fd {}", raw_fd))?;
        log::trace!("NixPty: Set FD_CLOEXEC on fd {}", raw_fd);
        Ok(())
    }

    fn set_fd_nonblocking<Fd: AsFd>(fd: Fd) -> Result<()> {
        let raw_fd = fd.as_fd().as_raw_fd();
        let flags = fcntl(fd.as_fd(), FcntlArg::F_GETFL)
            .with_context(|| format!("Failed to get FD flags for fd {}", raw_fd))?;
        let mut non_blocking_flags = OFlag::from_bits_truncate(flags);
        non_blocking_flags.insert(OFlag::O_NONBLOCK);
        fcntl(fd.as_fd(), FcntlArg::F_SETFL(non_blocking_flags))
            .with_context(|| format!("Failed to set FD {} to non-blocking", raw_fd))?;
        log::trace!("NixPty: Set FD {} to non-blocking", raw_fd);
        Ok(())
    }
}

impl Drop for NixPty {
    fn drop(&mut self) {
        let master_raw_fd = self.master_fd.as_raw_fd();
        log::debug!(
            "NixPty drop: Cleaning up PTY master_fd: {} (child_pid: {:?})",
            master_raw_fd,
            self.child_pid
        );
        // self.master_fd (Arc<OwnedFd>) is dropped automatically.
        // The underlying FD closes only when strong_count hits 0.

        let pid = match self.child_pid {
            Some(p) => p,
            None => {
                // This is a clone (Read Thread), so we don't manage the child process.
                return;
            }
        };

        if pid.as_raw() <= 0 {
            log::debug!(
                "NixPty drop: Invalid child PID ({}), skipping child process handling.",
                pid
            );
            return;
        }

        match waitpid(pid, Some(WaitPidFlag::WNOHANG)) {
            Ok(WaitStatus::StillAlive) => {
                log::debug!(
                    "NixPty drop: Child process {} is still alive. Sending SIGHUP.",
                    pid
                );
                if let Err(e) = kill(pid, Some(Signal::SIGHUP)) {
                    log::warn!(
                        "NixPty drop: Failed to send SIGHUP to child process {}: {}",
                        pid,
                        e
                    );
                } else {
                    log::debug!(
                        "NixPty drop: Successfully sent SIGHUP to child process {}.",
                        pid
                    );
                }
            }
            Ok(status) => {
                log::debug!(
                    "NixPty drop: Child process {} already exited or changed state: {:?}",
                    pid,
                    status
                );
            }
            Err(e) => {
                // nix::Error
                if matches!(e, nix::Error::ECHILD) || matches!(e, nix::Error::ESRCH) {
                    log::debug!(
                        "NixPty drop: Child process {} does not exist or is not a child (waitpid error: {}). Already reaped?",
                        pid,
                        e
                    );
                } else {
                    log::warn!(
                        "NixPty drop: Error checking child process {} status with waitpid: {}",
                        pid,
                        e
                    );
                }
            }
        }
    }
}

impl Read for NixPty {
    fn read(&mut self, buf: &mut [u8]) -> IoResult<usize> {
        let master_raw_fd = self.master_fd.as_raw_fd();
        log::trace!("NixPty::read attempting to read from fd {}", master_raw_fd);
        match nix::unistd::read(&self.master_fd, buf) {
            // Pass &OwnedFd
            Ok(bytes_read) => {
                log::trace!(
                    "NixPty::read successfully read {} bytes from fd {}",
                    bytes_read,
                    master_raw_fd
                );
                Ok(bytes_read)
            }
            Err(nix::Error::EIO) => Ok(0),
            Err(nix_err) => {
                if matches!(nix_err, nix::Error::EAGAIN)
                    || matches!(nix_err, nix::Error::EWOULDBLOCK)
                {
                    log::debug!(
                        "NixPty::read on fd {}: Got {}, mapping to WouldBlock",
                        master_raw_fd,
                        nix_err
                    );
                    Err(IoError::new(IoErrorKind::WouldBlock, nix_err))
                } else {
                    log::warn!(
                        "NixPty::read on fd {}: Got unhandled nix::Error {}, mapping to Other",
                        master_raw_fd,
                        nix_err
                    );
                    Err(IoError::other(nix_err))
                }
            }
        }
    }
}

impl Write for NixPty {
    fn write(&mut self, buf: &[u8]) -> IoResult<usize> {
        let master_raw_fd = self.master_fd.as_raw_fd();
        log::trace!(
            "NixPty::write attempting to write {} bytes to fd {}",
            buf.len(),
            master_raw_fd
        );
        match nix::unistd::write(&self.master_fd, buf) {
            // Pass &OwnedFd
            Ok(bytes_written) => {
                log::trace!(
                    "NixPty::write successfully wrote {} bytes to fd {}",
                    bytes_written,
                    master_raw_fd
                );
                Ok(bytes_written)
            }
            Err(nix_err) => {
                if matches!(nix_err, nix::Error::EAGAIN)
                    || matches!(nix_err, nix::Error::EWOULDBLOCK)
                {
                    log::debug!(
                        "NixPty::write on fd {}: Got {}, mapping to WouldBlock",
                        master_raw_fd,
                        nix_err
                    );
                    Err(IoError::new(IoErrorKind::WouldBlock, nix_err))
                } else {
                    // Keeps the errno, so a caller can tell a hangup (`EIO`)
                    // from a failure of its own.
                    Err(IoError::from(nix_err))
                }
            }
        }
    }

    fn flush(&mut self) -> IoResult<()> {
        log::trace!("NixPty::flush called for fd {}", self.master_fd.as_raw_fd());
        Ok(())
    }
}

impl AsRawFd for NixPty {
    fn as_raw_fd(&self) -> RawFd {
        self.master_fd.as_raw_fd()
    }
}

impl PtyChannel for NixPty {
    fn resize(&self, cols: u16, rows: u16) -> anyhow::Result<()> {
        Self::set_pty_size_internal(&*self.master_fd, cols, rows).with_context(|| {
            format!(
                "NixPty: Failed to set PTY size to {}x{} for fd {}",
                cols,
                rows,
                self.master_fd.as_raw_fd()
            )
        })?;

        if let Some(pid) = self.child_pid {
            kill(pid, Some(Signal::SIGWINCH)).with_context(|| {
                format!("NixPty: Failed to send SIGWINCH to child process {}", pid)
            })?;

            log::debug!(
                "NixPty: Resized PTY to {}x{} and sent SIGWINCH to PID {}",
                cols,
                rows,
                pid
            );
        } else {
            log::warn!(
                "NixPty: Resize called on a clone (no PID). PTY size set, but SIGWINCH not sent."
            );
        }

        Ok(())
    }

    fn child_pid(&self) -> Pid {
        self.child_pid.unwrap_or_else(|| Pid::from_raw(0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// Long enough for `/bin/sh -c printf` to run to completion if it is
    /// (wrongly) allowed to.
    const CHILD_HEAD_START: Duration = Duration::from_millis(200);
    const READ_TIMEOUT: Duration = Duration::from_secs(5);

    /// Everything the master yields up to EOF.
    fn read_to_eof(pty: &mut NixPty) -> Vec<u8> {
        let mut output = Vec::new();
        let mut buffer = [0u8; 1024];
        let deadline = Instant::now() + READ_TIMEOUT;
        loop {
            match pty.read(&mut buffer) {
                Ok(0) => return output,
                Ok(len) => output.extend_from_slice(&buffer[..len]),
                Err(e) if e.kind() == IoErrorKind::WouldBlock => {
                    assert!(
                        Instant::now() < deadline,
                        "no EOF from the PTY within {READ_TIMEOUT:?}; read so far: {:?}",
                        String::from_utf8_lossy(&output)
                    );
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => panic!("PTY read failed: {e}"),
            }
        }
    }

    /// Threads opening and closing PTYs at once, and how many each opens.
    const OPENERS: usize = 12;
    const OPENS_EACH: usize = 200;

    #[test]
    fn a_pty_opened_while_others_open_and_close_names_its_own_slave() {
        let openers: Vec<_> = (0..OPENERS)
            .map(|_| {
                std::thread::spawn(|| {
                    for _ in 0..OPENS_EACH {
                        let (_master, slave) = NixPty::open_pair().expect("open a PTY pair");
                        let named = nix::sys::stat::stat(slave.path.as_c_str())
                            .expect("stat the slave by its path");
                        let held = nix::sys::stat::fstat(&slave.fd).expect("stat the slave fd");
                        assert_eq!(named.st_rdev, held.st_rdev);
                    }
                })
            })
            .collect();
        for opener in openers {
            opener.join().expect("an opener panicked");
        }
    }

    #[test]
    fn a_childs_output_survives_a_parent_that_is_slow_to_close_its_slave_fd() {
        let (master_fd, held) = NixPty::open_held(&PtyConfig {
            command_executable: "/bin/sh",
            args: &["-c", "printf 'held-output'"],
            initial_cols: 80,
            initial_rows: 24,
            working_directory: None,
        })
        .expect("spawn held child");

        // The parent descheduled between the spawn and closing its slave fd:
        // an unheld child would have printed and exited by now.
        std::thread::sleep(CHILD_HEAD_START);

        let child_pid = held.release().expect("release held child");
        let mut pty = NixPty {
            master_fd: Arc::new(master_fd),
            child_pid: Some(child_pid),
        };
        let output = read_to_eof(&mut pty);
        assert_eq!(String::from_utf8_lossy(&output), "held-output");
    }
}
