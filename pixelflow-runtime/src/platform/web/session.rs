//! Browser event-loop session driven by `EngineTroupe::play` / `play_with_audio`.
use super::{WebOps, WebWorkers};
use crate::{
    EngineTroupe,
    audio::{AudioScene, AudioTarget, backend::worklet::Device},
    engine_troupe::Run,
};
use actor_scheduler::{
    WakeHandler, WorkerSpawner,
    spsc::{SpscReceiver, TryRecvError, spsc_channel},
};
use std::{
    cell::RefCell,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

enum Audio {
    Inactive,
    Configured(AudioScene),
    Preparing(SpscReceiver<AudioTarget>),
}

impl Audio {
    fn publish(&mut self) {
        let Self::Preparing(rx) = self else { return };
        match rx.try_recv() {
            Ok(target) => {
                *self = Self::Inactive;
                Device::publish(target);
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => panic!("audio preparation worker disconnected"),
        }
    }
}

struct Session {
    run: Run<WebOps>,
    playing: bool,
    audio: Audio,
    tab_navigation: Arc<AtomicBool>,
}

thread_local! {
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
}

fn session<R>(f: impl FnOnce(&mut Session) -> R) -> R {
    SESSION.with_borrow_mut(|slot| f(slot.as_mut().expect("browser session not started")))
}

pub(crate) fn start_session(engine: EngineTroupe, audio: AudioScene) {
    let tab_navigation = Arc::clone(&engine.tab_navigation);
    let run = engine.raise(WebOps);
    SESSION.with_borrow_mut(|slot| {
        assert!(
            slot.replace(Session {
                run,
                playing: true,
                tab_navigation,
                audio: if audio.has_sources() {
                    Audio::Configured(audio)
                } else {
                    Audio::Inactive
                },
            })
            .is_none(),
            "duplicate browser session"
        );
    });
}

#[unsafe(no_mangle)]
extern "C" fn wants_tab() -> bool {
    session(|s| s.tab_navigation.load(Ordering::Acquire))
}

#[unsafe(no_mangle)]
extern "C" fn dispatch() -> bool {
    session(|s| {
        if !s.playing {
            return false;
        }
        s.playing = super::dispatch(&mut s.run.inbox, &mut s.run.driver);
        s.audio.publish();
        if !s.playing {
            s.run.finish().expect("the engine quit on purpose");
        }
        s.playing
    })
}

#[unsafe(no_mangle)]
extern "C" fn refresh(period_ms: f64) {
    super::refresh(Duration::from_secs_f64(period_ms / 1000.));
    if !dispatch() {
        // The host learns that the run has ended from its own callback.
        super::waker().wake();
    }
}

#[unsafe(no_mangle)]
extern "C" fn has_audio() -> bool {
    session(|s| matches!(s.audio, Audio::Configured(_)))
}

#[unsafe(no_mangle)]
extern "C" fn audio_open(rate: u32) {
    let rate = rate.try_into().expect("zero sample rate");
    let (tx, rx) = spsc_channel(1);
    let scene = session(|s| {
        let Audio::Configured(scene) = std::mem::replace(&mut s.audio, Audio::Preparing(rx)) else {
            panic!("audio is absent or already open");
        };
        scene
    });
    let waker = super::waker();
    WebWorkers.spawn(move || {
        let target = scene.prepare(rate);
        assert!(tx.try_send(target).is_ok(), "cannot deliver prepared audio");
        waker.wake();
    });
}
