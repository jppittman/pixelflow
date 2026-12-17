//! One outstanding browser request, completed by presentation or a skipped frame.
use super::{Backend, Scene, WebWorkers};
use crate::{
    EngineConfig, EngineEvent, EngineEventData, EngineHandle, EngineTroupe, WindowDescriptor,
    audio::{AudioScene, AudioTarget, backend::worklet::Device},
    platform::PlatformDriver,
};
use actor_scheduler::{
    HandlerError, SchedulerFor, WakeHandler, WorkerSpawner,
    mealy::Transducer,
    spsc::{SpscReceiver, SpscSender, TryRecvError, spsc_channel},
};
use pixelflow_graphics::render::scene::{LinkedProgram, SceneProgram};
use std::{cell::RefCell, time::Duration};

#[link(wasm_import_module = "display")]
unsafe extern "C" {
    safe fn skipped();
}

#[derive(Debug)]
struct Request {
    backend: Backend,
    preview: Option<Scene>,
}

// The application actor publishes the visible screen's keyboard policy.
// The DOM needs a synchronous answer before it can cancel a default action.
static WANTS_TAB: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[unsafe(no_mangle)]
extern "C" fn wants_tab() -> bool {
    WANTS_TAB.load(std::sync::atomic::Ordering::Acquire)
}

struct View<T> {
    uses_tab: fn(&T) -> bool,
    app: T,
    requests: SpscReceiver<Request>,
    skipped: SpscSender<()>,
    last: Option<Scene>,
    backend: Option<Backend>,
}

impl<T: Transducer<Input = EngineEvent, Output = Option<Scene>>> Transducer for View<T> {
    type Input = EngineEvent;
    type Output = Option<Scene>;
    fn step(&mut self, event: EngineEvent) -> Result<Self::Output, HandlerError> {
        if !matches!(
            event,
            EngineEvent::Data(EngineEventData::RequestFrame { .. })
        ) {
            return self.app.step(event);
        }
        let Request { backend, preview } = self
            .requests
            .try_recv()
            .expect("frame without a browser request");
        if let Some(mut scene) = preview {
            self.backend = None;
            scene.select(backend);
            return Ok(Some(scene));
        }
        let next = self.app.step(event)?;
        WANTS_TAB.store(
            (self.uses_tab)(&self.app),
            std::sync::atomic::Ordering::Release,
        );
        let changed = self.backend.replace(backend) != Some(backend);
        if let Some(scene) = next {
            self.last = Some(scene);
        } else if !changed || self.last.is_none() {
            // The engine's ordinary ReturnToken wakes the principal after this write.
            self.skipped
                .try_send(())
                .expect("unclaimed frame completion");
            return Ok(None);
        }
        let mut scene = self.last.clone().expect("missing bound scene");
        scene.select(backend);
        Ok(Some(scene))
    }
}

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
    inbox: SchedulerFor<PlatformDriver>,
    driver: PlatformDriver,
    app: EngineHandle,
    audio: Audio,
    requests: SpscSender<Request>,
    skipped: SpscReceiver<()>,
    previews: Vec<Scene>,
}
thread_local! {
    static SESSION: RefCell<Option<Session>> = const {RefCell::new(None)};
}

fn session<R>(f: impl FnOnce(&mut Session) -> R) -> R {
    SESSION.with_borrow_mut(|slot| f(slot.as_mut().expect("browser session not started")))
}

/// Access the registered application on the browser principal after launch.
/// Use its management lane for window requests outside a driver callback.
pub fn with_engine<R>(f: impl FnOnce(&EngineHandle) -> R) -> R {
    session(|state| f(&state.app))
}

/// Static output of the host compiler shared by both browser renderers.
pub struct Bundle<const N: usize> {
    pub size: [u32; 2],
    pub image: &'static [u8],
    pub slots: [usize; N],
    pub defaults: &'static [f32],
}

impl<const N: usize> Bundle<N> {
    /// Bind the compiled lattice at its declared extent.
    #[must_use]
    pub fn program(&self, extent: [u32; 2]) -> LinkedProgram<N> {
        assert_eq!(
            extent, self.size,
            "browser scene compiled for a different extent"
        );
        LinkedProgram::new(self.slots, self.defaults)
    }

    /// Start a fixed-size application. Optional preview inputs use the same binder.
    pub fn launch<T>(
        &self,
        title: &str,
        app: T,
        audio: AudioScene,
        inputs: impl IntoIterator<Item = [f32; N]>,
    ) where
        T: Transducer<Input = EngineEvent, Output = Option<Scene>> + Send + 'static,
    {
        let [width, height] = self.size;

        let mut program = self.program(self.size);
        let previews = inputs
            .into_iter()
            .map(|values| program.bind(values))
            .collect();
        start(
            title,
            [width, height],
            (app, |_| false),
            audio,
            previews,
            self.image,
            self.defaults.len(),
        );
    }
}

/// Start a fixed-size application that supplies its own packed scenes.
/// The application indicates when plain Tab navigates the displayed content.
pub fn launch<T>(title: &str, size: [u32; 2], app: T, audio: AudioScene, uses_tab: fn(&T) -> bool)
where
    T: Transducer<Input = EngineEvent, Output = Option<Scene>> + Send + 'static,
{
    start(title, size, (app, uses_tab), audio, vec![], &[], 0);
}

fn start<T>(
    title: &str,
    [width, height]: [u32; 2],
    (app, uses_tab): (T, fn(&T) -> bool),
    audio: AudioScene,
    previews: Vec<Scene>,
    image: &'static [u8],
    arguments: usize,
) where
    T: Transducer<Input = EngineEvent, Output = Option<Scene>> + Send + 'static,
{
    let mut config = EngineConfig::default();
    config.window.width = width;
    config.window.height = height;
    config.window.title = title.into();
    config.performance.render_threads = 8.min(height as usize);
    let window = WindowDescriptor {
        width,
        height,
        title: config.window.title.clone(),
        resizable: false,
        ..Default::default()
    };
    // RAF already paces the single outstanding request.
    config.performance.target_fps = 1000;
    super::link(
        [width, height],
        image,
        arguments,
        config.performance.render_threads,
    );
    let mut troupe = EngineTroupe::with_config(config).expect("web engine");
    let (requests, rx) = spsc_channel(1);
    let (tx, skipped) = spsc_channel(1);
    let view = View {
        uses_tab,
        app,
        requests: rx,
        skipped: tx,
        last: None,
        backend: None,
    };
    let handle = troupe
        .engine_handle()
        .register_transducer(view, window)
        .expect("register web application");
    let (inbox, driver) = troupe.launch(WebWorkers);
    SESSION.with_borrow_mut(|slot| {
        assert!(
            slot.replace(Session {
                inbox,
                driver,
                app: handle,
                audio: if audio.has_sources() {
                    Audio::Configured(audio)
                } else {
                    Audio::Inactive
                },
                requests,
                skipped,
                previews
            })
            .is_none(),
            "duplicate session"
        )
    });
}
#[unsafe(no_mangle)]
extern "C" fn dispatch() -> bool {
    session(|s| {
        let running = super::dispatch(&mut s.inbox, &mut s.driver);
        s.audio.publish();
        match s.skipped.try_recv() {
            Ok(()) => skipped(),
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => assert!(!running, "application disconnected"),
        }
        running
    })
}
#[unsafe(no_mangle)]
extern "C" fn refresh(gpu: bool, preview: usize, period_ms: f64) {
    let backend = if gpu { Backend::WebGpu } else { Backend::Simd };
    session(|s| {
        let preview = preview.checked_sub(1).map(|i| s.previews[i].clone());
        s.requests
            .try_send(Request { backend, preview })
            .expect("browser request queue unavailable");
    });
    super::refresh(Duration::from_secs_f64(period_ms / 1000.));
    assert!(dispatch(), "driver stopped during refresh");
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
