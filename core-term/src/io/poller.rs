//! The one thread in the process that waits on descriptors.
//!
//! Whoever wants a descriptor registers it with what to do when it is ready,
//! and arms it. Arming is one-shot: it is answered once, and the next answer
//! has to be asked for. The kernel lets any thread arm while the poller waits,
//! so nothing ever has to interrupt the poller.

use super::monitor::Monitor;
use nix::errno::Errno;
use std::collections::HashMap;
use std::io;
use std::os::fd::{BorrowedFd, OwnedFd};
use std::sync::{LazyLock, Mutex};

/// What a descriptor has to be ready for. A hangup is always reported too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Interest {
    Readable,
    Writable,
}

/// A registration as the kernel knows it.
pub(super) struct Watch {
    /// A descriptor of this watch's own. The kernel tells watches apart by
    /// descriptor number, and a number that cannot close under the watch
    /// cannot be reused under it either.
    pub(super) fd: OwnedFd,
    pub(super) interest: Interest,
    /// Never reused, so an answer that arrives late is nobody else's.
    pub(super) token: u64,
}

type Callback = Box<dyn Fn() + Send>;

#[derive(Default)]
struct Callbacks {
    registered: u64,
    by_token: HashMap<u64, Callback>,
}

struct Poller {
    monitor: Monitor,
    callbacks: Mutex<Callbacks>,
}

static POLLER: LazyLock<&'static Poller> = LazyLock::new(|| {
    let poller: &'static Poller = Box::leak(Box::new(Poller {
        monitor: Monitor::new().expect("open the poller's event queue"),
        callbacks: Mutex::default(),
    }));
    std::thread::Builder::new()
        .name("descriptors".into())
        .spawn(|| poller.run())
        .expect("start the poller thread");
    poller
});

impl Poller {
    fn run(&self) -> ! {
        loop {
            let token = match self.monitor.wait() {
                Ok(token) => token,
                Err(Errno::EINTR) => continue,
                Err(e) => panic!("the poller cannot wait on its descriptors: {e}"),
            };
            // Called under the lock, so that nothing is called after its
            // registration is dropped.
            if let Some(ready) = self.callbacks().by_token.get(&token) {
                ready();
            }
        }
    }

    fn callbacks(&self) -> std::sync::MutexGuard<'_, Callbacks> {
        self.callbacks.lock().expect("a callback panicked")
    }
}

/// A descriptor the poller answers for. Dropping it takes back the question.
pub(super) struct Registration(Watch);

impl Registration {
    /// Have the poller call `ready` each time this is armed and `fd` is then
    /// ready. `ready` runs on the poller's thread, so it must not wait.
    pub(super) fn new(
        fd: BorrowedFd<'_>,
        interest: Interest,
        ready: impl Fn() + Send + 'static,
    ) -> io::Result<Self> {
        let fd = fd.try_clone_to_owned()?;
        let mut callbacks = POLLER.callbacks();
        callbacks.registered += 1;
        let token = callbacks.registered;
        callbacks.by_token.insert(token, Box::new(ready));
        Ok(Self(Watch {
            fd,
            interest,
            token,
        }))
    }

    /// Ask to be called when the descriptor is next ready, or now if it is.
    pub(super) fn arm(&self) -> nix::Result<()> {
        POLLER.monitor.arm(&self.0)
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        let _callback = POLLER.callbacks().by_token.remove(&self.0.token);
        match POLLER.monitor.forget(&self.0) {
            // The kernel does not know a watch that was never armed, or on
            // macOS one that has been answered.
            Ok(()) | Err(Errno::ENOENT) => {}
            Err(e) => log::warn!("The poller could not forget a descriptor: {e}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsFd;
    use std::sync::mpsc::{Receiver, channel};
    use std::time::Duration;

    const SOON: Duration = Duration::from_secs(5);
    /// Long enough for the poller to deliver what it should not.
    const A_WHILE: Duration = Duration::from_millis(50);

    fn register(fd: &OwnedFd, interest: Interest) -> (Registration, Receiver<()>) {
        let (tx, rx) = channel();
        let ready = move || tx.send(()).expect("the test is listening");
        let registration = Registration::new(fd.as_fd(), interest, ready).expect("register");
        (registration, rx)
    }

    #[test]
    fn a_ready_descriptor_answers_each_arming_once() {
        let (read, write) = nix::unistd::pipe().expect("pipe");
        let (registration, ready) = register(&read, Interest::Readable);
        nix::unistd::write(&write, b"x").expect("write");
        assert!(ready.recv_timeout(A_WHILE).is_err(), "it was never armed");
        for _ in 0..3 {
            registration.arm().expect("arm");
            ready.recv_timeout(SOON).expect("the byte is still there");
            assert!(ready.recv_timeout(A_WHILE).is_err(), "it was armed once");
        }
    }

    #[test]
    fn two_registrations_of_one_descriptor_are_answered_apart() {
        let (one, other) = std::os::unix::net::UnixStream::pair().expect("socket pair");
        let one = OwnedFd::from(one);
        let (reads, readable) = register(&one, Interest::Readable);
        let (writes, writable) = register(&one, Interest::Writable);
        reads.arm().expect("arm");
        writes.arm().expect("arm");
        writable.recv_timeout(SOON).expect("there is room");
        assert!(readable.recv_timeout(A_WHILE).is_err(), "nothing was sent");
        drop(writes);
        drop(other);
        readable.recv_timeout(SOON).expect("a hangup is news");
    }

    #[test]
    fn a_dropped_registration_is_never_answered_even_if_its_number_is_reused() {
        let (read, write) = nix::unistd::pipe().expect("pipe");
        for _ in 0..200 {
            let (old, stale) = register(&read, Interest::Readable);
            old.arm().expect("arm");
            drop(old);
            assert!(stale.try_recv().is_err());
            let (new, ready) = register(&read, Interest::Readable);
            new.arm().expect("arm");
            assert!(ready.try_recv().is_err());
        }
        let (last, ready) = register(&read, Interest::Readable);
        last.arm().expect("arm");
        nix::unistd::write(&write, b"x").expect("write");
        ready.recv_timeout(SOON).expect("the byte");
    }
}
