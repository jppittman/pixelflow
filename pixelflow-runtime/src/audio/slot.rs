//! What a track is playing: one value, replaced by its writer and copied by
//! any number of readers. Neither side ever waits for the other.
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering, fence};

/// The index [`Shared::sound`] holds while the track is stopped.
const STOPPED: usize = usize::MAX;

/// The latest request made of a track.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Request {
    /// Which request this is. The same sound asked for twice restarts, so the
    /// sound alone does not say whether a reader has seen it.
    pub(super) serial: u64,
    /// How many requests so far were stops. A stop that is replaced before
    /// anyone reads it still cuts off what was playing.
    pub(super) stops: u64,
    /// The sound to play, or none to be silent.
    pub(super) sound: Option<usize>,
}

impl Request {
    /// Before anything was asked for.
    pub(super) const NONE: Self = Self {
        serial: 0,
        stops: 0,
        sound: None,
    };
}

struct Shared {
    /// Twice the serial of the stored request, and odd while one is being
    /// stored.
    version: AtomicU64,
    stops: AtomicU64,
    sound: AtomicUsize,
}

/// The one writer. `Cell` keeps it on one thread at a time.
pub(super) struct Writer {
    shared: Arc<Shared>,
    last: Cell<Request>,
}

pub(super) struct Reader {
    shared: Arc<Shared>,
}

pub(super) fn slot() -> (Writer, Reader) {
    let shared = Arc::new(Shared {
        version: AtomicU64::new(0),
        stops: AtomicU64::new(0),
        sound: AtomicUsize::new(STOPPED),
    });
    let writer = Writer {
        shared: shared.clone(),
        last: Cell::new(Request::NONE),
    };
    (writer, Reader { shared })
}

impl Writer {
    /// Replace the request, read or not.
    pub(super) fn replace(&self, sound: Option<usize>) {
        let last = self.last.get();
        let next = Request {
            serial: last.serial + 1,
            stops: last.stops + u64::from(sound.is_none()),
            sound,
        };
        self.last.set(next);

        let shared = &self.shared;
        shared.version.store(2 * next.serial - 1, Ordering::Relaxed);
        // A reader that sees either field below also sees the odd version.
        fence(Ordering::Release);
        shared.stops.store(next.stops, Ordering::Relaxed);
        shared
            .sound
            .store(sound.unwrap_or(STOPPED), Ordering::Relaxed);
        shared.version.store(2 * next.serial, Ordering::Release);
    }

    /// Whether every reader is gone for good. Readers are not made after
    /// the slot, so this never goes back to false.
    pub(super) fn is_abandoned(&self) -> bool {
        Arc::strong_count(&self.shared) == 1
    }
}

impl Reader {
    /// The latest request, or `None` if one is being stored right now. The
    /// audio callback cannot wait, and asks again at its next pull.
    pub(super) fn latest(&self) -> Option<Request> {
        let shared = &self.shared;
        let version = shared.version.load(Ordering::Acquire);
        let stops = shared.stops.load(Ordering::Relaxed);
        let sound = shared.sound.load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        let settled =
            version.is_multiple_of(2) && version == shared.version.load(Ordering::Relaxed);
        settled.then_some(Request {
            serial: version / 2,
            stops,
            sound: (sound != STOPPED).then_some(sound),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reader_sees_only_the_latest_request() {
        let (writer, reader) = slot();
        assert_eq!(reader.latest(), Some(Request::NONE));
        writer.replace(Some(3));
        writer.replace(None);
        writer.replace(Some(4));
        let expected = Request {
            serial: 3,
            stops: 1,
            sound: Some(4),
        };
        assert_eq!(reader.latest(), Some(expected));
        // Reading takes nothing away.
        assert_eq!(reader.latest(), Some(expected));
    }

    #[test]
    fn a_request_is_never_seen_half_stored() {
        const REQUESTS: u64 = 200_000;
        // Every third request is a stop and the rest name their own serial,
        // so a mixture of two requests contradicts itself.
        let sound = |serial: u64| (!serial.is_multiple_of(3)).then_some(serial as usize);
        let (writer, reader) = slot();
        std::thread::scope(|s| {
            s.spawn(move || {
                for serial in 1..=REQUESTS {
                    writer.replace(sound(serial));
                }
            });
            let mut seen = 0;
            while seen < REQUESTS {
                let Some(request) = reader.latest() else {
                    std::hint::spin_loop();
                    continue;
                };
                assert!(request.serial >= seen, "went back in time");
                seen = request.serial;
                assert_eq!(request.stops, seen / 3);
                if seen > 0 {
                    assert_eq!(request.sound, sound(seen));
                }
            }
        });
    }
}
