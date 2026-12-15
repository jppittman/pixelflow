use actor_scheduler::{Actor, ActorStatus, HandlerError, HandlerResult, SystemStatus};
use pixelflow_runtime::api::private::create_engine_actor;
use pixelflow_runtime::display::messages::Surface;
use pixelflow_runtime::display::messages::{DisplayControl, DisplayData, DisplayMgmt};
use pixelflow_runtime::display::ops::{DriverOut, PlatformOps};
use pixelflow_runtime::display::platform::PlatformActor;
use pixelflow_runtime::pixel::PlatformFrame;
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
    const FRAMES: usize = 1;

    fn allocate(&mut self, surface: &Surface) -> PlatformFrame {
        self.push_log("Allocate");
        pixelflow_runtime::testing::frame(surface.frame_width, surface.frame_height)
    }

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
                frame: pixelflow_runtime::testing::frame(100, 100),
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

    /// Emits on every lane, so the test can show `DriverOut` accumulating rather than sending.
    struct EmittingOps;

    impl PlatformOps for EmittingOps {
        const FRAMES: usize = 1;
        fn allocate(&mut self, surface: &Surface) -> PlatformFrame {
            pixelflow_runtime::testing::frame(surface.frame_width, surface.frame_height)
        }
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
        frame: pixelflow_runtime::testing::frame(4, 4),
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

/// A request materializes one pool at the latest drawable size in device pixels.
#[test]
fn platform_actor_allocates_only_demanded_surfaces_through_its_ops() {
    check_demanded_pool::<1>();
    check_demanded_pool::<2>();
    check_demanded_pool::<3>();
}

fn check_demanded_pool<const N: usize>() {
    use pixelflow_runtime::api::private::WindowId;
    use pixelflow_runtime::display::messages::DisplayEvent;

    /// Reports a 2x surface for `Create` and `SetSize`, and records every allocation's extent.
    struct RetinaOps<const N: usize> {
        allocated: Arc<Mutex<Vec<(u32, u32)>>>,
    }

    impl<const N: usize> RetinaOps<N> {
        fn surface(width: u32, height: u32) -> Surface {
            Surface {
                id: WindowId(1),
                width_px: width,
                height_px: height,
                frame_width: width * 2,
                frame_height: height * 2,
                scale: 2.0,
            }
        }
    }

    impl<const N: usize> PlatformOps for RetinaOps<N> {
        const FRAMES: usize = N;

        fn allocate(&mut self, surface: &Surface) -> PlatformFrame {
            self.allocated
                .lock()
                .unwrap()
                .push((surface.frame_width, surface.frame_height));
            pixelflow_runtime::testing::frame(surface.frame_width, surface.frame_height)
        }
        fn handle_data(&mut self, _: DisplayData, _out: &mut DriverOut) -> HandlerResult {
            Ok(())
        }
        fn handle_control(&mut self, msg: DisplayControl, out: &mut DriverOut) -> HandlerResult {
            if let DisplayControl::SetSize { width, height, .. } = msg {
                out.event(DisplayEvent::Resized {
                    surface: Self::surface(width, height),
                });
            }
            Ok(())
        }
        fn handle_management(&mut self, msg: DisplayMgmt, out: &mut DriverOut) -> HandlerResult {
            if let DisplayMgmt::Create { settings } = msg {
                out.event(DisplayEvent::WindowCreated {
                    surface: Self::surface(settings.width, settings.height),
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

    let allocated = Arc::new(Mutex::new(Vec::new()));
    let (engine_handle, _sched) = create_engine_actor(None);
    let mut actor = PlatformActor::new(
        RetinaOps::<N> {
            allocated: allocated.clone(),
        },
        engine_handle,
    );

    actor
        .handle_management(DisplayMgmt::Create {
            settings: pixelflow_runtime::api::public::WindowDescriptor {
                width: 40,
                height: 30,
                ..Default::default()
            },
        })
        .expect("create");
    assert!(allocated.lock().unwrap().is_empty());
    actor
        .handle_management(DisplayMgmt::RequestWindow)
        .expect("request initial drawable");
    assert_eq!(
        *allocated.lock().unwrap(),
        vec![(80, 60); N],
        "n = {N}: the first request allocates one pool at the lattice"
    );

    actor
        .handle_control(DisplayControl::SetSize {
            id: WindowId(1),
            width: 45,
            height: 25,
        })
        .expect("intermediate resize");
    actor
        .handle_control(DisplayControl::SetSize {
            id: WindowId(1),
            width: 50,
            height: 20,
        })
        .expect("resize");
    assert_eq!(*allocated.lock().unwrap(), vec![(80, 60); N]);
    actor
        .handle_management(DisplayMgmt::RequestWindow)
        .expect("request resized drawable");
    let allocated = allocated.lock().unwrap();
    assert_eq!(
        allocated.len(),
        2 * N,
        "n = {N}: the next request allocates exactly one replacement pool"
    );
    assert!(
        allocated[N..].iter().all(|&extent| extent == (100, 40)),
        "n = {N}: the resize's frames are at the new lattice: {allocated:?}"
    );
}

/// Regression test: with a 2-frame platform pool (`FRAMES = 2`), queuing `Present(buf_a)` on
/// the Data lane and `RequestWindow` on the Management lane in the same pass grants the spare
/// buffer `buf_b` *before* `PlatformOps::handle_data` even begins blitting `buf_a`.
///
/// This is why a 2-frame pool overlaps frame N+1 rasterization with frame N's synchronous blit
/// without any presenter thread.
#[test]
fn request_window_grants_spare_buffer_before_present_blits_in_same_pass() {
    use actor_scheduler::{ActorBuilder, Message};
    use pixelflow_runtime::api::private::{EngineData, WindowId};
    use pixelflow_runtime::display::messages::{DisplayEvent, Window};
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
        const FRAMES: usize = 2;

        fn allocate(&mut self, surface: &Surface) -> PlatformFrame {
            pixelflow_runtime::testing::frame(surface.frame_width, surface.frame_height)
        }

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

    // 1. Create window -> allocates 2 buffers in WindowKeeper via SyncBlitOps::allocate.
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

#[test]
fn audio_window_reuse_discards_retired_presentations_even_on_a_full_lane() {
    use pixelflow_core::Kernel;
    use pixelflow_runtime::audio::{AudioManagement, AudioScene, WindowError};
    let (engine_handle, _sched) = create_engine_actor(None);
    let ops = MockOps::new();
    let log = ops.log.clone();
    let mut actor = PlatformActor::new(ops, engine_handle);
    let mut manage = |cmd| actor.handle_management(DisplayMgmt::Audio(cmd)).unwrap();
    let grant = |manage: &mut dyn FnMut(AudioManagement)| {
        let (request, mut reply) = AudioManagement::create();
        manage(request);
        reply.try_recv().unwrap()
    };
    assert!(matches!(grant(&mut manage), Err(WindowError::Offline)));
    let mut scene = AudioScene::default();
    let ramp = scene.bind(Kernel::x().periodic_x(0.5), ..);
    manage(scene.reserve_windows(1.try_into().unwrap()));
    let mut device = scene.prepare(8.try_into().unwrap());
    let a = grant(&mut manage).unwrap();
    assert!(matches!(grant(&mut manage), Err(WindowError::Exhausted)));
    a.present(ramp).unwrap();
    let mut output = [0.; 3];
    device.render(&mut output);
    assert_eq!(output, [0., 0.125, 0.25]);
    use actor_scheduler::{mealy::PortTarget, spsc::TrySendError};
    loop {
        match a.try_deliver(ramp) {
            Ok(()) => continue,
            Err(TrySendError::Full(_)) => break,
            Err(TrySendError::Disconnected(_)) => panic!("live device disconnected"),
        }
    }
    manage(AudioManagement::destroy(a));
    let b = grant(&mut manage).unwrap();
    device.render(&mut output);
    assert_eq!(output, [0.; 3]);
    b.present(ramp).unwrap();
    device.render(&mut output);
    assert_eq!(output, [0., 0.125, 0.25]);
    drop(b);
    let c = grant(&mut manage).unwrap();
    device.render(&mut output);
    assert_eq!(output, [0.; 3]);
    c.present(ramp).unwrap();
    manage(AudioManagement::destroy(c));
    let d = grant(&mut manage).unwrap();
    d.present(ramp).unwrap();
    device.render(&mut output);
    assert_eq!(output, [0., 0.125, 0.25]);
    assert!(
        log.lock().unwrap().is_empty(),
        "OS display backend received an audio message"
    );
}
