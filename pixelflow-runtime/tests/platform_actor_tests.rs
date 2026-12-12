use actor_scheduler::{Actor, ActorStatus, HandlerError, HandlerResult, SystemStatus};
use pixelflow_graphics::render::Frame;
use pixelflow_runtime::api::private::create_engine_actor;
use pixelflow_runtime::display::messages::{DisplayControl, DisplayData, DisplayMgmt};
use pixelflow_runtime::display::ops::{DriverOut, PlatformOps};
use pixelflow_runtime::display::platform::PlatformActor;
use std::sync::{Arc, Mutex};

// Mock Platform Operations
#[derive(Clone)]
struct MockOps {
    // Shared state to verify calls
    pub log: Arc<Mutex<Vec<String>>>,
}

impl MockOps {
    fn new() -> Self {
        Self {
            log: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn push_log(&self, msg: &str) {
        self.log.lock().unwrap().push(msg.to_string());
    }
}

unsafe impl Send for MockOps {}

impl PlatformOps for MockOps {
    fn handle_data(&mut self, msg: DisplayData, _out: &mut DriverOut) -> HandlerResult {
        match msg {
            DisplayData::Present { window } => {
                self.push_log(&format!("Present {:?}", window.id));
            }
        }
        Ok(())
    }

    fn handle_control(&mut self, msg: DisplayControl, _out: &mut DriverOut) -> HandlerResult {
        match msg {
            DisplayControl::SetTitle { id, title } => {
                self.push_log(&format!("SetTitle {:?} {}", id, title));
            }
            _ => self.push_log(&format!("Control {:?}", msg)),
        }
        Ok(())
    }

    fn handle_management(&mut self, msg: DisplayMgmt, _out: &mut DriverOut) -> HandlerResult {
        match msg {
            DisplayMgmt::Create { .. } => {
                self.push_log("Create");
            }
            _ => self.push_log(&format!("Management {:?}", msg)),
        }
        Ok(())
    }

    fn handle_os(
        &mut self,
        _status: SystemStatus,
        _out: &mut DriverOut,
    ) -> Result<ActorStatus, HandlerError> {
        self.push_log("HandleOs");
        Ok(ActorStatus::Idle)
    }
}

#[test]
fn platform_actor_delegation() {
    // 1. Create MockOps
    let ops = MockOps::new();
    let log_ref = ops.log.clone();

    // 2. Create PlatformActor
    // The adapter is what performs sends, so it needs a handle even though MockOps never
    // emits. `_sched` stays bound to keep the receiving end alive for the actor's lifetime.
    let (engine_handle, _sched) = create_engine_actor(None);
    let mut actor = PlatformActor::new(ops, engine_handle);

    // 3. Send messages manually to verify delegation
    // Note: We test `Actor` trait implementation directly, skipping Scheduler for unit test simplicity

    // Test Management (Create)
    actor
        .handle_management(DisplayMgmt::Create {
            settings: Default::default(),
        })
        .expect("handle_management should succeed");

    // Test Control (SetTitle)
    actor
        .handle_control(DisplayControl::SetTitle {
            id: pixelflow_runtime::api::private::WindowId(1),
            title: "Test Window".to_string(),
        })
        .expect("handle_control should succeed");

    // Test Data (Present)
    actor
        .handle_data(DisplayData::Present {
            window: pixelflow_runtime::display::messages::Window {
                id: pixelflow_runtime::api::private::WindowId(1),
                frame: Frame::new(100, 100),
                width_px: 100,
                height_px: 100,
                scale: 1.0,
                generation: Default::default(),
            },
        })
        .expect("handle_data should succeed");

    // Test HandleOs
    actor
        .handle_os(SystemStatus::Busy)
        .expect("handle_os should succeed");

    // 4. Verify Log
    let log = log_ref.lock().unwrap();
    assert_eq!(log.len(), 4);
    assert_eq!(log[0], "Create");
    assert!(log[1].contains("SetTitle WindowId(1) Test Window"));
    assert!(log[2].contains("Present WindowId(1)"));
    assert_eq!(log[3], "HandleOs");
}

/// The point of moving sends out of `PlatformOps`: an implementation can now be driven and
/// observed with no engine, no adapter, no scheduler and no channels anywhere in the picture.
/// Before this, `PlatformOps` held a live `EngineActorHandle` and its outbound events could
/// only be seen by standing up an engine to receive them.
#[test]
fn platform_ops_emit_without_an_engine() {
    use pixelflow_runtime::api::private::WindowId;
    use pixelflow_runtime::display::messages::{DisplayEvent, Window};
    use pixelflow_runtime::display::ops::DriverEmit;
    use pixelflow_runtime::platform::PlatformPixel;

    /// Emits on every lane, so the test can show `DriverOut` accumulating rather than sending.
    struct EmittingOps;

    impl PlatformOps for EmittingOps {
        fn handle_data(&mut self, msg: DisplayData, out: &mut DriverOut) -> HandlerResult {
            let DisplayData::Present { window } = msg;
            // The buffer, after its pixels reached the screen: handed back rather than sent.
            out.blitted(window);
            Ok(())
        }
        fn handle_control(&mut self, _: DisplayControl, _out: &mut DriverOut) -> HandlerResult {
            Ok(())
        }
        fn handle_management(&mut self, _: DisplayMgmt, _out: &mut DriverOut) -> HandlerResult {
            Ok(())
        }
        fn handle_os(
            &mut self,
            _status: SystemStatus,
            out: &mut DriverOut,
        ) -> Result<ActorStatus, HandlerError> {
            // `handle_os` is the reason `DriverOut` carries a Vec rather than an Option: draining
            // the OS queue yields N events from one step.
            out.event(DisplayEvent::FocusGained { id: WindowId(1) });
            out.event(DisplayEvent::FocusLost { id: WindowId(1) });
            Ok(ActorStatus::Idle)
        }
    }

    let mut ops = EmittingOps;
    let mut out = DriverOut::default();

    // An empty step emits nothing, and costs no allocation.
    ops.handle_control(DisplayControl::Bell, &mut out).unwrap();
    assert!(
        out.emits.is_empty(),
        "a step that does nothing must emit nothing"
    );

    // One step, N events.
    ops.handle_os(SystemStatus::Idle, &mut out).unwrap();
    assert_eq!(
        out.emits.len(),
        2,
        "handle_os drains N events in a single step"
    );
    assert!(matches!(
        out.emits[0],
        DriverEmit::Event(DisplayEvent::FocusGained { .. })
    ));
    assert!(matches!(
        out.emits[1],
        DriverEmit::Event(DisplayEvent::FocusLost { .. })
    ));

    // The buffer travels back as a value, so the test can inspect it directly rather than
    // needing an engine to receive it.
    out.emits.clear();
    let window = Window {
        id: WindowId(7),
        frame: Frame::<PlatformPixel>::new(4, 4),
        width_px: 4,
        height_px: 4,
        scale: 1.0,
        generation: Default::default(),
    };
    ops.handle_data(DisplayData::Present { window }, &mut out)
        .unwrap();
    match &out.emits[..] {
        [DriverEmit::Blitted(returned)] => assert_eq!(returned.id, WindowId(7)),
        other => panic!("expected exactly one buffer hand-back, got {:?}", other),
    }
}

/// Regression test: a mock `PlatformOps` whose presenter thread blocks on a gate confirms that:
/// 1. `PlatformActor::handle_data(Present)` returns immediately without waiting for the blit,
/// 2. `PlatformActor::handle_management(RequestWindow)` grants the second buffer immediately,
/// 3. `PlatformActor::handle_os` keeps delivering input events without stalling on the delayed blit,
/// 4. Once the delayed blit finishes, `handle_os` recycles the buffer and wakes a waiting request.
#[test]
fn delayed_presentation_does_not_block_second_grant_or_input_polling() {
    use pixelflow_runtime::api::private::{EngineData, WindowId};
    use pixelflow_runtime::display::messages::{DisplayEvent, Surface, Window};
    use pixelflow_runtime::input::{KeySymbol, Modifiers};
    use std::sync::mpsc;
    use std::thread::{self, JoinHandle};
    use std::time::{Duration, Instant};

    #[derive(Default)]
    struct EngineSpy {
        granted: Vec<Window>,
        events: Vec<DisplayEvent>,
    }

    impl
        Actor<
            EngineData,
            pixelflow_runtime::api::private::EngineControl,
            pixelflow_runtime::api::public::AppManagement,
        > for EngineSpy
    {
        fn handle_data(&mut self, msg: EngineData) -> HandlerResult {
            match msg {
                EngineData::WindowGranted(window) => self.granted.push(window),
                EngineData::FromDriver(event) => self.events.push(event),
                _ => {}
            }
            Ok(())
        }
        fn handle_control(
            &mut self,
            _msg: pixelflow_runtime::api::private::EngineControl,
        ) -> HandlerResult {
            Ok(())
        }
        fn handle_management(
            &mut self,
            _msg: pixelflow_runtime::api::public::AppManagement,
        ) -> HandlerResult {
            Ok(())
        }
        fn handle_os(&mut self, _status: SystemStatus) -> Result<ActorStatus, HandlerError> {
            Ok(ActorStatus::Idle)
        }
    }

    struct DelayedPresenterOps {
        work_tx: Option<mpsc::Sender<Window>>,
        done_rx: mpsc::Receiver<Window>,
        pending_input: Vec<DisplayEvent>,
        worker: Option<JoinHandle<()>>,
    }

    impl DelayedPresenterOps {
        fn new() -> (Self, mpsc::Sender<()>) {
            let (work_tx, work_rx) = mpsc::channel::<Window>();
            let (done_tx, done_rx) = mpsc::channel::<Window>();
            let (release_tx, release_rx) = mpsc::channel::<()>();

            let worker = thread::spawn(move || {
                while let Ok(window) = work_rx.recv() {
                    // Block until the test explicitly releases this blit.
                    if release_rx.recv().is_err() {
                        break;
                    }
                    if done_tx.send(window).is_err() {
                        break;
                    }
                }
            });

            (
                Self {
                    work_tx: Some(work_tx),
                    done_rx,
                    pending_input: Vec::new(),
                    worker: Some(worker),
                },
                release_tx,
            )
        }

        fn drain_blitted(&mut self, out: &mut DriverOut) -> bool {
            let mut drained = false;
            while let Ok(window) = self.done_rx.try_recv() {
                out.blitted(window);
                drained = true;
            }
            drained
        }
    }

    impl Drop for DelayedPresenterOps {
        fn drop(&mut self) {
            drop(self.work_tx.take());
            if let Some(worker) = self.worker.take() {
                worker.join().expect("mock presenter worker exited cleanly");
            }
        }
    }

    impl PlatformOps for DelayedPresenterOps {
        fn handle_data(&mut self, msg: DisplayData, out: &mut DriverOut) -> HandlerResult {
            self.drain_blitted(out);
            let DisplayData::Present { window } = msg;
            if let Some(tx) = &self.work_tx {
                tx.send(window).expect("mock presenter worker alive");
            }
            Ok(())
        }

        fn handle_control(&mut self, _msg: DisplayControl, out: &mut DriverOut) -> HandlerResult {
            self.drain_blitted(out);
            Ok(())
        }

        fn handle_management(&mut self, msg: DisplayMgmt, out: &mut DriverOut) -> HandlerResult {
            self.drain_blitted(out);
            if matches!(msg, DisplayMgmt::Create { .. }) {
                out.event(DisplayEvent::WindowCreated {
                    surface: Surface {
                        id: WindowId(42),
                        width_px: 100,
                        height_px: 100,
                        frame_width: 100,
                        frame_height: 100,
                        scale: 1.0,
                    },
                });
            }
            Ok(())
        }

        fn handle_os(
            &mut self,
            _status: SystemStatus,
            out: &mut DriverOut,
        ) -> Result<ActorStatus, HandlerError> {
            let drained_blits = self.drain_blitted(out);
            let mut had_input = false;
            for event in self.pending_input.drain(..) {
                out.event(event);
                had_input = true;
            }
            Ok(if drained_blits || had_input {
                ActorStatus::Busy
            } else {
                ActorStatus::Idle
            })
        }
    }

    let (mut ops, release_blit) = DelayedPresenterOps::new();
    ops.pending_input.push(DisplayEvent::Key {
        id: WindowId(42),
        symbol: KeySymbol::Char('a'),
        modifiers: Modifiers::empty(),
        text: Some("a".to_string()),
    });

    let (engine_handle, mut engine_sched) = create_engine_actor(None);
    let mut engine_spy = EngineSpy::default();
    let mut actor = PlatformActor::new(ops, engine_handle);

    // 1. Create window -> allocates 2 buffers in WindowKeeper.
    actor
        .handle_management(DisplayMgmt::Create {
            settings: Default::default(),
        })
        .unwrap();
    let _ = engine_sched.poll_once(&mut engine_spy);
    assert!(matches!(
        engine_spy.events.pop(),
        Some(DisplayEvent::WindowCreated { .. })
    ));

    // 2. Request first buffer -> granted immediately.
    actor.handle_management(DisplayMgmt::RequestWindow).unwrap();
    let _ = engine_sched.poll_once(&mut engine_spy);
    let buf1 = engine_spy
        .granted
        .pop()
        .expect("first buffer must be granted immediately");
    let buf1_ptr = buf1.frame.data.as_ptr();

    // 3. Present first buffer -> enqueued asynchronously, returns without blocking.
    let present_start = Instant::now();
    actor
        .handle_data(DisplayData::Present { window: buf1 })
        .unwrap();
    assert!(
        present_start.elapsed() < Duration::from_millis(50),
        "handle_data must dispatch asynchronously without waiting for the delayed blit"
    );

    // 4. Request second buffer while buf1 is STILL blocked in presentation -> granted immediately!
    actor.handle_management(DisplayMgmt::RequestWindow).unwrap();
    let _ = engine_sched.poll_once(&mut engine_spy);
    let buf2 = engine_spy
        .granted
        .pop()
        .expect("second buffer must be granted immediately while first is still blitting");
    assert_ne!(
        buf1_ptr,
        buf2.frame.data.as_ptr(),
        "second grant must be the distinct spare buffer"
    );

    // 5. handle_os processes input events immediately without waiting for buf1's delayed blit.
    let poll_start = Instant::now();
    let status = actor.handle_os(SystemStatus::Idle).unwrap();
    assert!(
        poll_start.elapsed() < Duration::from_millis(50),
        "handle_os must not block on delayed presentation"
    );
    assert_eq!(status, ActorStatus::Busy);
    let _ = engine_sched.poll_once(&mut engine_spy);
    assert!(
        matches!(
            engine_spy.events.pop(),
            Some(DisplayEvent::Key {
                symbol: KeySymbol::Char('a'),
                ..
            })
        ),
        "input event must be delivered while presentation is still in flight"
    );

    // 6. Request a 3rd buffer while buf1 is still presenting and buf2 is held -> waits.
    actor.handle_management(DisplayMgmt::RequestWindow).unwrap();
    let _ = engine_sched.poll_once(&mut engine_spy);
    assert!(
        engine_spy.granted.is_empty(),
        "both buffers are busy; 3rd request waits until one returns"
    );

    // 7. Release buf1 from the delayed presenter -> handle_os recycles it and wakes the 3rd request.
    release_blit.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    while engine_spy.granted.is_empty() && Instant::now() < deadline {
        actor.handle_os(SystemStatus::Busy).unwrap();
        let _ = engine_sched.poll_once(&mut engine_spy);
        thread::sleep(Duration::from_millis(1));
    }
    let recycled = engine_spy
        .granted
        .pop()
        .expect("recycling buf1 from presenter must wake the waiting 3rd request");
    assert_eq!(
        recycled.frame.data.as_ptr(),
        buf1_ptr,
        "the recycled buffer should be buf1"
    );

    // Clean shutdown: release any remaining waits if needed and drop actor before release_blit.
    drop(release_blit);
    drop(actor);
}
