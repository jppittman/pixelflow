//! Readiness from `kqueue`.

use super::poller::{Interest, Watch};
use nix::errno::Errno;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::ptr::{null, null_mut};

pub(super) struct Monitor(OwnedFd);

impl Monitor {
    pub(super) fn new() -> nix::Result<Self> {
        // SAFETY: the call takes no pointer. The system never passes a kqueue to a child.
        let fd = Errno::result(unsafe { libc::kqueue() })?;
        // SAFETY: the kernel has just given this descriptor to nobody else.
        Ok(Self(unsafe { OwnedFd::from_raw_fd(fd) }))
    }

    /// Have [`wait`](Self::wait) return the watch's token once, when it is ready.
    pub(super) fn arm(&self, watch: &Watch) -> nix::Result<()> {
        self.change(libc::EV_ADD | libc::EV_ONESHOT, watch)
    }

    /// Forget a watch, armed or not.
    pub(super) fn forget(&self, watch: &Watch) -> nix::Result<()> {
        self.change(libc::EV_DELETE, watch)
    }

    fn change(&self, flags: u16, watch: &Watch) -> nix::Result<()> {
        let change = libc::kevent {
            ident: watch.fd.as_raw_fd() as usize,
            filter: match watch.interest {
                Interest::Readable => libc::EVFILT_READ,
                Interest::Writable => libc::EVFILT_WRITE,
            },
            flags,
            fflags: 0,
            data: 0,
            udata: watch.token as *mut libc::c_void,
        };
        let kqueue = self.0.as_raw_fd();
        // SAFETY: `change` lives through the call, and no event is asked for.
        Errno::result(unsafe { libc::kevent(kqueue, &change, 1, null_mut(), 0, null()) }).map(drop)
    }

    /// Wait for an armed watch to be ready, and return its token.
    pub(super) fn wait(&self) -> nix::Result<u64> {
        let mut event = libc::kevent {
            ident: 0,
            filter: 0,
            flags: 0,
            fflags: 0,
            data: 0,
            udata: null_mut(),
        };
        let kqueue = self.0.as_raw_fd();
        // SAFETY: there is room for the one event asked for.
        Errno::result(unsafe { libc::kevent(kqueue, null(), 0, &mut event, 1, null()) })?;
        Ok(event.udata as u64)
    }
}
