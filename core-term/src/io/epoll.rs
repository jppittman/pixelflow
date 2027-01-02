//! Readiness from `epoll`.

use super::poller::{Interest, Watch};
use nix::errno::Errno;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

pub(super) struct Monitor(OwnedFd);

impl Monitor {
    pub(super) fn new() -> nix::Result<Self> {
        // SAFETY: the call takes no pointer.
        let fd = Errno::result(unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) })?;
        // SAFETY: the kernel has just given this descriptor to nobody else.
        Ok(Self(unsafe { OwnedFd::from_raw_fd(fd) }))
    }

    /// Have [`wait`](Self::wait) return the watch's token once, when it is ready.
    pub(super) fn arm(&self, watch: &Watch) -> nix::Result<()> {
        match self.control(libc::EPOLL_CTL_MOD, watch) {
            Err(Errno::ENOENT) => self.control(libc::EPOLL_CTL_ADD, watch),
            armed => armed,
        }
    }

    /// Forget a watch, armed or not.
    ///
    /// Closing its descriptor would not do it, because the PTY stays open
    /// under other descriptors.
    pub(super) fn forget(&self, watch: &Watch) -> nix::Result<()> {
        self.control(libc::EPOLL_CTL_DEL, watch)
    }

    fn control(&self, operation: libc::c_int, watch: &Watch) -> nix::Result<()> {
        let interest = match watch.interest {
            Interest::Readable => libc::EPOLLIN,
            Interest::Writable => libc::EPOLLOUT,
        };
        let mut event = libc::epoll_event {
            events: (interest | libc::EPOLLONESHOT) as u32,
            u64: watch.token,
        };
        let (epoll, fd) = (self.0.as_raw_fd(), watch.fd.as_raw_fd());
        // SAFETY: `event` lives through the call, and the kernel copies it.
        Errno::result(unsafe { libc::epoll_ctl(epoll, operation, fd, &mut event) }).map(drop)
    }

    /// Wait for an armed watch to be ready, and return its token.
    pub(super) fn wait(&self) -> nix::Result<u64> {
        let mut event = libc::epoll_event { events: 0, u64: 0 };
        // SAFETY: there is room for the one event asked for.
        Errno::result(unsafe { libc::epoll_wait(self.0.as_raw_fd(), &mut event, 1, -1) })?;
        Ok(event.u64)
    }
}
