//! Browser event-loop session driven by `EngineTroupe::play`, and the audio
//! sinks that wait on it for a context.
use super::{WebOps, WebWorkers, worklet::Device};
use crate::{
    EngineTroupe,
    api::public::{SinkDescriptor, WindowId},
    audio::{AudioScene, AudioTarget},
    engine_troupe::Run,
};
use actor_scheduler::{
    HandlerError, WorkerSpawner,
    mealy::Step,
    spsc::{SpscReceiver, TryRecvError, spsc_channel},
};
use std::{
    cell::RefCell,
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

#[link(wasm_import_module = "kernel")]
unsafe extern "C" {
    /// Open a context for `sink` once the page may make sound. An empty device
    /// name is the system default.
    fn open_sink(sink: u64, device: *const u8, len: usize);
    safe fn close_sink(sink: u64);
}

/// An audio sink on its way to a context.
enum Opening {
    /// The context sets the sample rate, so nothing is compiled before it.
    Waiting(Arc<AudioScene>),
    Preparing(SpscReceiver<AudioTarget>),
    /// The context has the device.
    Open,
}

/// The audio sinks of the page, which outlive no message that names them.
#[derive(Default)]
pub(super) struct Sinks(HashMap<WindowId, Opening>);

thread_local! {
    static SINKS: RefCell<Sinks> = RefCell::default();
}

impl Sinks {
    pub(super) fn open(settings: SinkDescriptor) -> Result<(), HandlerError> {
        let SinkDescriptor { id, device, scene } = settings;
        SINKS.with_borrow_mut(|Sinks(sinks)| {
            if id == WindowId::PRIMARY || sinks.contains_key(&id) {
                return Err(HandlerError::new(format!("Web: {id:?} is already open")));
            }
            sinks.insert(id, Opening::Waiting(scene));
            Ok(())
        })?;
        // The page lists no device without a name, so an empty one is free to
        // mean the default.
        let device = device.as_ref().map_or("", |device| &device.name);
        // SAFETY: the page copies the name before returning.
        unsafe { open_sink(id.0, device.as_ptr(), device.len()) };
        Ok(())
    }

    pub(super) fn close(id: WindowId) -> Result<(), HandlerError> {
        SINKS
            .with_borrow_mut(|Sinks(sinks)| sinks.remove(&id))
            .ok_or_else(|| HandlerError::new(format!("Web: {id:?} is not open")))?;
        close_sink(id.0);
        Ok(())
    }

    /// Hand every scene that has finished compiling to its context.
    fn publish() {
        let mut ready = Vec::new();
        SINKS.with_borrow_mut(|Sinks(sinks)| {
            for (&id, sink) in sinks {
                let Opening::Preparing(rx) = sink else {
                    continue;
                };
                match rx.try_recv() {
                    Ok(target) => {
                        *sink = Opening::Open;
                        ready.push((id, target));
                    }
                    Err(TryRecvError::Empty) => {}
                    Err(TryRecvError::Disconnected) => {
                        panic!("audio preparation worker disconnected")
                    }
                }
            }
        });
        for (id, target) in ready {
            Device::publish(id, target);
        }
    }
}

struct Session {
    run: Run<WebOps>,
    playing: bool,
    tab_navigation: Arc<AtomicBool>,
}

thread_local! {
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
}

fn session<R>(f: impl FnOnce(&mut Session) -> R) -> R {
    SESSION.with_borrow_mut(|slot| f(slot.as_mut().expect("browser session not started")))
}

pub(crate) fn start_session(engine: EngineTroupe) {
    let tab_navigation = Arc::clone(&engine.tab_navigation);
    let run = engine.raise(WebOps);
    SESSION.with_borrow_mut(|slot| {
        assert!(
            slot.replace(Session {
                run,
                playing: true,
                tab_navigation,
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
        match s.run.driver.pass() {
            Step::Halted => s.playing = false,
            // Another turn of the page's loop, so that it stays alive in between.
            Step::Ran | Step::Blocked => super::bell().ring(),
            Step::Idle => {}
        }
        Sinks::publish();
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
        super::bell().ring();
    }
}

/// The context for `sink` exists and runs at `rate`.
#[unsafe(no_mangle)]
extern "C" fn audio_open(sink: u64, rate: u32) {
    let rate = rate.try_into().expect("zero sample rate");
    let (tx, rx) = spsc_channel(1);
    let scene = SINKS.with_borrow_mut(|Sinks(sinks)| {
        let sink = sinks.get_mut(&WindowId(sink)).expect("audio sink closed");
        let Opening::Waiting(scene) = std::mem::replace(sink, Opening::Preparing(rx)) else {
            panic!("audio sink already has a context");
        };
        scene
    });
    let bell = super::bell();
    WebWorkers.spawn(move || {
        // A sink closed meanwhile has dropped the receiver and wants nothing.
        drop(tx.try_send(scene.prepare(rate)));
        bell.ring();
    });
}
