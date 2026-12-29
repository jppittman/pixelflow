//! What a start is doing and what it does next: one value, replaced by its
//! writer and copied by any number of readers. Neither side ever waits.
use super::timeline::Moment;
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering, fence};

/// What a start was asked to be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum State {
    Playing,
    Stopped,
}

/// One `play` or `stop`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Start {
    /// Which request this is. Playing twice restarts, so the state
    /// alone does not say whether a reader has begun it.
    pub(super) serial: u64,
    pub(super) at: Moment,
    pub(super) state: State,
}

/// The latest two starts, in time order. A start stamped ahead leaves the one
/// before it playing until then, and a sink that has not read that one yet
/// still needs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Request {
    pub(super) before: Start,
    pub(super) latest: Start,
}

impl Request {
    /// Before anything was asked for.
    pub(super) const NONE: Self = {
        let silence = Start {
            serial: 0,
            at: Moment::from_nanos(i64::MIN),
            state: State::Stopped,
        };
        Self {
            before: silence,
            latest: silence,
        }
    };

    /// The later request wins. A start takes the place of every one still to
    /// come after it, and leaves the one in force before it.
    fn then(self, start: Start) -> Self {
        let before = [self.latest, self.before]
            .into_iter()
            .find(|earlier| earlier.at <= start.at)
            .unwrap_or(start);
        Self {
            before,
            latest: start,
        }
    }
}

struct StoredStart {
    serial: AtomicU64,
    at: AtomicI64,
    playing: AtomicBool,
}

impl StoredStart {
    fn new(start: Start) -> Self {
        Self {
            serial: AtomicU64::new(start.serial),
            at: AtomicI64::new(start.at.nanos()),
            playing: AtomicBool::new(start.state == State::Playing),
        }
    }

    fn store(&self, start: Start) {
        self.serial.store(start.serial, Ordering::Relaxed);
        self.at.store(start.at.nanos(), Ordering::Relaxed);
        self.playing
            .store(start.state == State::Playing, Ordering::Relaxed);
    }

    fn load(&self) -> Start {
        let playing = self.playing.load(Ordering::Relaxed);
        Start {
            serial: self.serial.load(Ordering::Relaxed),
            at: Moment::from_nanos(self.at.load(Ordering::Relaxed)),
            state: if playing {
                State::Playing
            } else {
                State::Stopped
            },
        }
    }
}

struct Shared {
    /// Twice the latest serial, and odd while a request is being stored.
    version: AtomicU64,
    before: StoredStart,
    latest: StoredStart,
}

/// The one writer. `Cell` keeps it on one thread at a time.
pub(super) struct Writer {
    shared: Arc<Shared>,
    last: Cell<Request>,
}

/// Reading takes nothing away, so each sink has its own reader.
#[derive(Clone)]
pub(super) struct Reader {
    shared: Arc<Shared>,
}

pub(super) fn slot() -> (Writer, Reader) {
    let shared = Arc::new(Shared {
        version: AtomicU64::new(0),
        before: StoredStart::new(Request::NONE.before),
        latest: StoredStart::new(Request::NONE.latest),
    });
    let writer = Writer {
        shared: shared.clone(),
        last: Cell::new(Request::NONE),
    };
    (writer, Reader { shared })
}

impl Writer {
    /// Be `state` from `at`, whether or not the last request was read.
    pub(super) fn request(&self, state: State, at: Moment) {
        let last = self.last.get();
        let serial = last.latest.serial + 1;
        let next = last.then(Start { serial, at, state });
        self.last.set(next);

        let shared = &self.shared;
        shared.version.store(2 * serial - 1, Ordering::Relaxed);
        // A reader that sees any field below also sees the odd version.
        fence(Ordering::Release);
        shared.before.store(next.before);
        shared.latest.store(next.latest);
        shared.version.store(2 * serial, Ordering::Release);
    }
}

impl Reader {
    /// The latest request, or `None` if one is being stored right now. The
    /// audio callback cannot wait, and asks again at its next pull.
    pub(super) fn latest(&self) -> Option<Request> {
        let shared = &self.shared;
        let version = shared.version.load(Ordering::Acquire);
        let request = Request {
            before: shared.before.load(),
            latest: shared.latest.load(),
        };
        fence(Ordering::Acquire);
        let settled =
            version.is_multiple_of(2) && version == shared.version.load(Ordering::Relaxed);
        settled.then_some(request)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(serial: u64) -> State {
        if serial.is_multiple_of(3) {
            State::Stopped
        } else {
            State::Playing
        }
    }

    fn start(serial: u64, at: i64) -> Start {
        Start {
            serial,
            at: Moment::from_nanos(at),
            state: state(serial),
        }
    }

    #[test]
    fn every_reader_sees_the_same_latest_starts() {
        let (writer, reader) = slot();
        assert_eq!(reader.latest(), Some(Request::NONE));
        for (serial, at) in [(1, 10), (2, 20), (3, 30)] {
            writer.request(state(serial), Moment::from_nanos(at));
        }
        let expected = Request {
            before: start(2, 20),
            latest: start(3, 30),
        };
        assert_eq!(reader.latest(), Some(expected));
        assert_eq!(reader.clone().latest(), Some(expected));
        assert_eq!(reader.latest(), Some(expected));
    }

    #[test]
    fn an_earlier_start_takes_the_place_of_one_still_to_come() {
        let request = Request::NONE.then(start(1, 10)).then(start(2, 30));
        assert_eq!(request.before, start(1, 10));
        let request = request.then(start(3, 20));
        assert_eq!(
            [request.before, request.latest],
            [start(1, 10), start(3, 20)]
        );
        let request = request.then(start(4, 5));
        assert_eq!([request.before, request.latest], [start(4, 5); 2]);
    }

    #[test]
    fn a_request_is_never_seen_half_stored() {
        const REQUESTS: u64 = 200_000;
        let (writer, reader) = slot();
        std::thread::scope(|s| {
            s.spawn(move || {
                for serial in 1..=REQUESTS {
                    writer.request(state(serial), Moment::from_nanos(serial as i64));
                }
            });
            let mut seen = 0;
            while seen < REQUESTS {
                let Some(Request { before, latest }) = reader.latest() else {
                    std::hint::spin_loop();
                    continue;
                };
                assert!(latest.serial >= seen, "went back in time");
                seen = latest.serial;
                if seen > 1 {
                    assert_eq!(latest, start(seen, seen as i64));
                    assert_eq!(before, start(seen - 1, seen as i64 - 1));
                }
            }
        });
    }
}
