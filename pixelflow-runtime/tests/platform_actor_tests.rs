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

/// Regression test confirming:
/// 1. Presentation dispatches asynchronously without blocking `handle_os`.
/// 2. Frame N+1 renders into a distinct swapchain buffer while Frame N is in flight.
/// 3. Rapid `surface_changed` resizes retire old-generation native buffers only
///    after asynchronous completion signals arrive, with zero leaks.
#[test]
fn async_swapchain_presentation_and_rapid_resize_retirement() {
    use pixelflow_graphics::render::FrameStorage;
    use pixelflow_runtime::api::private::{EngineData, WindowId};
    use pixelflow_runtime::display::messages::{DisplayEvent, Surface, Window};
    use pixelflow_runtime::platform::PlatformPixel;
    use std::any::Any;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct NativeSlot {
        slot_id: usize,
        pixels: Vec<PlatformPixel>,
        drops: Arc<AtomicUsize>,
    }

    impl Drop for NativeSlot {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl FrameStorage<PlatformPixel> for NativeSlot {
        fn as_slice(&self) -> &[PlatformPixel] {
            &self.pixels
        }
        fn as_slice_mut(&mut self) -> &mut [PlatformPixel] {
            &mut self.pixels
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    struct AsyncSwapchainOps {
        next_slot_id: usize,
        drops: Arc<AtomicUsize>,
        pending_events: VecDeque<DisplayEvent>,
        in_flight: Arc<Mutex<VecDeque<Window>>>,
        completed: Arc<Mutex<VecDeque<Window>>>,
    }

    impl AsyncSwapchainOps {
        fn new(
            drops: Arc<AtomicUsize>,
            in_flight: Arc<Mutex<VecDeque<Window>>>,
            completed: Arc<Mutex<VecDeque<Window>>>,
        ) -> Self {
            Self {
                next_slot_id: 0,
                drops,
                pending_events: VecDeque::new(),
                in_flight,
                completed,
            }
        }
    }

    impl PlatformOps for AsyncSwapchainOps {
        fn allocate_swapchain(&mut self, surface: Surface) -> Vec<Frame<PlatformPixel>> {
            let len = (surface.frame_width as usize) * (surface.frame_height as usize);
            (0..2)
                .map(|_| {
                    let slot_id = self.next_slot_id;
                    self.next_slot_id += 1;
                    Frame::from_storage(
                        Box::new(NativeSlot {
                            slot_id,
                            pixels: vec![PlatformPixel::default(); len],
                            drops: Arc::clone(&self.drops),
                        }),
                        surface.frame_width,
                        surface.frame_height,
                    )
                })
                .collect()
        }

        fn handle_data(&mut self, msg: DisplayData, _out: &mut DriverOut) -> HandlerResult {
            let DisplayData::Present { window } = msg;
            // Asynchronous dispatch: do NOT call out.blitted(window) yet.
            self.in_flight.lock().unwrap().push_back(window);
            Ok(())
        }

        fn handle_control(&mut self, msg: DisplayControl, out: &mut DriverOut) -> HandlerResult {
            if let DisplayControl::SetSize { id, width, height } = msg {
                out.event(DisplayEvent::Resized {
                    surface: Surface {
                        id,
                        width_px: width,
                        height_px: height,
                        frame_width: width,
                        frame_height: height,
                        scale: 1.0,
                    },
                });
            }
            Ok(())
        }

        fn handle_management(&mut self, msg: DisplayMgmt, out: &mut DriverOut) -> HandlerResult {
            if let DisplayMgmt::Create { settings } = msg {
                out.event(DisplayEvent::WindowCreated {
                    surface: Surface {
                        id: WindowId(1),
                        width_px: settings.width,
                        height_px: settings.height,
                        frame_width: settings.width,
                        frame_height: settings.height,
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
            let mut did_work = false;
            while let Some(ev) = self.pending_events.pop_front() {
                out.event(ev);
                did_work = true;
            }
            while let Some(win) = self.completed.lock().unwrap().pop_front() {
                out.blitted(win);
                did_work = true;
            }
            Ok(if did_work {
                ActorStatus::Busy
            } else {
                ActorStatus::Idle
            })
        }
    }

    let drops = Arc::new(AtomicUsize::new(0));
    let in_flight = Arc::new(Mutex::new(VecDeque::new()));
    let completed = Arc::new(Mutex::new(VecDeque::new()));

    let ops = AsyncSwapchainOps::new(
        Arc::clone(&drops),
        Arc::clone(&in_flight),
        Arc::clone(&completed),
    );
    let (engine_handle, mut engine_sched) = create_engine_actor(None);
    let mut actor = PlatformActor::new(ops, engine_handle);

    struct GrantCollector(Vec<Window>);
    impl
        Actor<
            EngineData,
            pixelflow_runtime::api::private::EngineControl,
            pixelflow_runtime::api::public::AppManagement,
        > for GrantCollector
    {
        fn handle_data(&mut self, data: EngineData) -> HandlerResult {
            if let EngineData::WindowGranted(w) = data {
                self.0.push(w);
            }
            Ok(())
        }
        fn handle_control(
            &mut self,
            _: pixelflow_runtime::api::private::EngineControl,
        ) -> HandlerResult {
            Ok(())
        }
        fn handle_management(
            &mut self,
            _: pixelflow_runtime::api::public::AppManagement,
        ) -> HandlerResult {
            Ok(())
        }
        fn handle_os(&mut self, _: SystemStatus) -> Result<ActorStatus, HandlerError> {
            Ok(ActorStatus::Idle)
        }
    }

    let mut collector = GrantCollector(Vec::new());
    let mut drain_grants = || -> Vec<Window> {
        engine_sched.poll_once(&mut collector);
        std::mem::take(&mut collector.0)
    };

    // 1. Create window -> allocates 2 native swapchain slots (0, 1).
    actor
        .handle_management(DisplayMgmt::Create {
            settings: pixelflow_runtime::api::public::WindowDescriptor {
                width: 8,
                height: 8,
                title: "Swapchain".into(),
                ..Default::default()
            },
        })
        .unwrap();
    let _ = drain_grants();

    // 2. Request Frame N (slot 0) and present it asynchronously.
    actor.handle_management(DisplayMgmt::RequestWindow).unwrap();
    let frame_n = drain_grants().pop().expect("slot 0 granted");
    let slot_n = frame_n.frame.storage_ref::<NativeSlot>().unwrap().slot_id;
    actor
        .handle_data(DisplayData::Present { window: frame_n })
        .unwrap();
    assert_eq!(in_flight.lock().unwrap().len(), 1);

    // 3. handle_os must return immediately without blocking even though Frame N is in flight.
    let status = actor.handle_os(SystemStatus::Busy).unwrap();
    assert_eq!(status, ActorStatus::Idle);
    assert_eq!(in_flight.lock().unwrap().len(), 1);

    // 4. Request Frame N+1 while Frame N is still in flight -> gets distinct slot 1!
    actor.handle_management(DisplayMgmt::RequestWindow).unwrap();
    let frame_n1 = drain_grants().pop().expect("slot 1 granted concurrently");
    let slot_n1 = frame_n1.frame.storage_ref::<NativeSlot>().unwrap().slot_id;
    assert_ne!(
        slot_n, slot_n1,
        "frame N+1 must render into a distinct swapchain buffer while frame N is in flight"
    );

    // 5. Rapid resizes (Gen 2 -> Gen 3) while slot 0 is in flight and slot 1 is with renderer.
    actor
        .handle_control(DisplayControl::SetSize {
            id: WindowId(1),
            width: 16,
            height: 16,
        })
        .unwrap();
    actor
        .handle_control(DisplayControl::SetSize {
            id: WindowId(1),
            width: 32,
            height: 32,
        })
        .unwrap();
    // Only Gen 2's 2 idle slots were dropped; both Gen 1 slots remain alive.
    assert_eq!(drops.load(Ordering::SeqCst), 2);

    // 6. Frame N+1 (Gen 1) finishes rendering and is presented -> superseded and dropped.
    actor
        .handle_data(DisplayData::Present { window: frame_n1 })
        .unwrap();
    assert_eq!(drops.load(Ordering::SeqCst), 3);
    // Frame N (Gen 1) is STILL alive in flight!
    assert_eq!(in_flight.lock().unwrap().len(), 1);

    // 7. OS/GPU signals completion for Frame N -> handle_os recycles it -> superseded and dropped now!
    let done = in_flight.lock().unwrap().pop_front().unwrap();
    completed.lock().unwrap().push_back(done);
    let status = actor.handle_os(SystemStatus::Busy).unwrap();
    assert_eq!(status, ActorStatus::Busy);
    assert_eq!(drops.load(Ordering::SeqCst), 4);

    // 8. Dropping the actor frees Gen 3's 2 slots -> all 6 native buffers freed, zero leaks.
    drop(actor);
    assert_eq!(drops.load(Ordering::SeqCst), 6);
}
