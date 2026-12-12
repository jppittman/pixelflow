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

/// Regression test: with `WindowKeeper`'s double-buffer pool, queuing `Present(buf_a)` on the
/// Data lane and `RequestWindow` on the Management lane in the same pass grants the spare buffer
/// `buf_b` *before* `PlatformOps::handle_data` even begins blitting `buf_a`.
///
/// This is why the pool alone overlaps frame N+1 rasterization with frame N's synchronous blit
/// without any presenter thread.
#[test]
fn request_window_grants_spare_buffer_before_present_blits_in_same_pass() {
    use actor_scheduler::{ActorBuilder, Message};
    use pixelflow_runtime::api::private::{EngineData, WindowId};
    use pixelflow_runtime::display::messages::{DisplayEvent, Surface, Window};
    use std::sync::atomic::{AtomicBool, Ordering};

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

    struct SyncBlitOps {
        blitted_count: Arc<Mutex<usize>>,
        second_grant_observed_before_blit: Arc<AtomicBool>,
        engine_sched_probe: Arc<
            Mutex<
                actor_scheduler::ActorScheduler<
                    EngineData,
                    pixelflow_runtime::api::private::EngineControl,
                    pixelflow_runtime::api::public::AppManagement,
                >,
            >,
        >,
        engine_spy: Arc<Mutex<EngineSpy>>,
    }

    impl PlatformOps for SyncBlitOps {
        fn handle_data(&mut self, msg: DisplayData, out: &mut DriverOut) -> HandlerResult {
            let DisplayData::Present { window } = msg;
            // Before this synchronous blit even runs, poll the engine's inbox: Management
            // (`RequestWindow`) must already have been drained and granted the spare buffer.
            let mut sched = self.engine_sched_probe.lock().unwrap();
            let mut spy = self.engine_spy.lock().unwrap();
            let _ = sched.poll_once(&mut *spy);
            if !spy.granted.is_empty() {
                self.second_grant_observed_before_blit
                    .store(true, Ordering::SeqCst);
            }
            *self.blitted_count.lock().unwrap() += 1;
            out.blitted(window);
            Ok(())
        }

        fn handle_control(&mut self, _msg: DisplayControl, _out: &mut DriverOut) -> HandlerResult {
            Ok(())
        }

        fn handle_management(&mut self, msg: DisplayMgmt, out: &mut DriverOut) -> HandlerResult {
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
            _out: &mut DriverOut,
        ) -> Result<ActorStatus, HandlerError> {
            Ok(ActorStatus::Idle)
        }
    }

    let (engine_handle, engine_sched) = create_engine_actor(None);
    let engine_sched = Arc::new(Mutex::new(engine_sched));
    let engine_spy = Arc::new(Mutex::new(EngineSpy::default()));
    let blitted_count = Arc::new(Mutex::new(0usize));
    let second_grant_observed_before_blit = Arc::new(AtomicBool::new(false));

    let ops = SyncBlitOps {
        blitted_count: Arc::clone(&blitted_count),
        second_grant_observed_before_blit: Arc::clone(&second_grant_observed_before_blit),
        engine_sched_probe: Arc::clone(&engine_sched),
        engine_spy: Arc::clone(&engine_spy),
    };

    let mut builder = ActorBuilder::<DisplayData, DisplayControl, DisplayMgmt>::new(16, None);
    let display_handle = builder.add_producer();
    let mut display_sched = builder.build();
    let mut actor = PlatformActor::new(ops, engine_handle);

    // 1. Create window -> allocates 2 buffers in WindowKeeper.
    display_handle
        .send(Message::Management(DisplayMgmt::Create {
            settings: Default::default(),
        }))
        .unwrap();
    let _ = display_sched.poll_once(&mut actor);
    {
        let mut sched = engine_sched.lock().unwrap();
        let mut spy = engine_spy.lock().unwrap();
        let _ = sched.poll_once(&mut *spy);
        assert!(matches!(
            spy.events.pop(),
            Some(DisplayEvent::WindowCreated { .. })
        ));
    }

    // 2. Request first buffer -> granted immediately.
    display_handle
        .send(Message::Management(DisplayMgmt::RequestWindow))
        .unwrap();
    let _ = display_sched.poll_once(&mut actor);
    let buf1 = {
        let mut sched = engine_sched.lock().unwrap();
        let mut spy = engine_spy.lock().unwrap();
        let _ = sched.poll_once(&mut *spy);
        spy.granted
            .pop()
            .expect("first buffer must be granted immediately")
    };
    let buf1_ptr = buf1.frame.data.as_ptr();

    // 3. Queue Present(buf1) on Data AND RequestWindow on Management in the same pass
    //    (matching CoordinatorNode::flush).
    display_handle
        .send(Message::Data(DisplayData::Present { window: buf1 }))
        .unwrap();
    display_handle
        .send(Message::Management(DisplayMgmt::RequestWindow))
        .unwrap();

    // One scheduler pass drains Management before Data, granting buf2 before handle_data blits buf1.
    let _ = display_sched.poll_once(&mut actor);

    assert!(
        second_grant_observed_before_blit.load(Ordering::SeqCst),
        "spare buffer must be granted via Management before synchronous blit starts on Data"
    );
    assert_eq!(*blitted_count.lock().unwrap(), 1);

    let buf2 = {
        let mut spy = engine_spy.lock().unwrap();
        spy.granted
            .pop()
            .expect("spare buffer must have been granted to the engine")
    };
    assert_ne!(
        buf1_ptr,
        buf2.frame.data.as_ptr(),
        "second grant must be the distinct spare buffer"
    );

    // 4. buf1 was recycled by handle_data's synchronous blit, so a subsequent RequestWindow
    //    gets buf1 back immediately even while buf2 is still held.
    display_handle
        .send(Message::Management(DisplayMgmt::RequestWindow))
        .unwrap();
    let _ = display_sched.poll_once(&mut actor);
    let recycled = {
        let mut sched = engine_sched.lock().unwrap();
        let mut spy = engine_spy.lock().unwrap();
        let _ = sched.poll_once(&mut *spy);
        spy.granted
            .pop()
            .expect("blitted buf1 must be recycled and immediately grantable")
    };
    assert_eq!(recycled.frame.data.as_ptr(), buf1_ptr);
}
