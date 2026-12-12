#![cfg(target_os = "linux")]
//! Live X11 MIT-SHM zero-copy swapchain integration tests.
//!
//! These tests exercise real `XShmCreateImage` / `XShmAttach` / `XShmPutImage`
//! / `XShmCompletionEvent` recycling and verify zero leaked System V shared
//! memory segments under rapid resizes. They skip cleanly when `DISPLAY` is
//! unset (e.g. headless CI without Xvfb).

use actor_scheduler::{Actor, ActorStatus, HandlerError, HandlerResult, SystemStatus};
use pixelflow_runtime::api::private::{create_engine_actor, EngineControl, EngineData};
use pixelflow_runtime::api::public::{AppManagement, WindowDescriptor};
use pixelflow_runtime::display::messages::{
    DisplayControl, DisplayData, DisplayEvent, DisplayMgmt, Surface, Window,
};
use pixelflow_runtime::display::ops::{DriverEmit, DriverOut, PlatformOps};
use pixelflow_runtime::display::platform::PlatformActor;
use pixelflow_runtime::platform::linux::window::ShmFrameStorage;
use pixelflow_runtime::platform::linux::LinuxOps;
use std::time::{Duration, Instant};

fn has_x11_display() -> bool {
    std::env::var("DISPLAY").is_ok_and(|d| !d.is_empty())
}

fn count_proc_sysvipc_shm() -> Option<usize> {
    let content = std::fs::read_to_string("/proc/sysvipc/shm").ok()?;
    // First line is the header row.
    Some(content.lines().skip(1).count())
}

#[test]
fn linux_shm_swapchain_presents_async_and_recycles_with_zero_leaks() {
    if !has_x11_display() {
        eprintln!("Skipping live X11 MIT-SHM test: DISPLAY is not set");
        return;
    }

    let shm_before = count_proc_sysvipc_shm();

    {
        let ops = LinuxOps::new().expect("LinuxOps::new");
        let (engine_handle, mut engine_sched) = create_engine_actor(None);
        let mut actor = PlatformActor::new(ops, engine_handle);

        struct GrantCollector(Vec<Window>);
        impl Actor<EngineData, EngineControl, AppManagement> for GrantCollector {
            fn handle_data(&mut self, data: EngineData) -> HandlerResult {
                if let EngineData::WindowGranted(w) = data {
                    self.0.push(w);
                }
                Ok(())
            }
            fn handle_control(&mut self, _: EngineControl) -> HandlerResult {
                Ok(())
            }
            fn handle_management(&mut self, _: AppManagement) -> HandlerResult {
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

        // 1. Create X11 window -> provisions 2 MIT-SHM swapchain buffers.
        actor
            .handle_management(DisplayMgmt::Create {
                settings: WindowDescriptor {
                    width: 256,
                    height: 256,
                    title: "MIT-SHM Swapchain Test".into(),
                    ..Default::default()
                },
            })
            .unwrap();
        let _ = drain_grants();

        // 2. Request Frame N and write pixels directly into SHM memory.
        actor.handle_management(DisplayMgmt::RequestWindow).unwrap();
        let mut frame_n = drain_grants()
            .pop()
            .expect("first swapchain buffer granted");
        let has_shm = frame_n.frame.storage_ref::<ShmFrameStorage>().is_some();
        if std::env::var("PIXELFLOW_REQUIRE_SHM").is_ok_and(|v| v == "1") {
            assert!(
                has_shm,
                "PIXELFLOW_REQUIRE_SHM=1: Linux swapchain slot must be backed by ShmFrameStorage"
            );
        }
        eprintln!(
            "linux_shm_swapchain_presents_async_and_recycles_with_zero_leaks: backend={}",
            if has_shm {
                "MIT-SHM"
            } else {
                "fallback-XPutImage"
            }
        );
        let ptr_n = frame_n.frame.as_u32_slice().as_ptr() as usize;
        frame_n.frame.as_u32_slice_mut().fill(0xFF11_2233);

        // 3. Present Frame N asynchronously.
        actor
            .handle_data(DisplayData::Present { window: frame_n })
            .unwrap();

        // 4. Request Frame N+1 immediately while Frame N is in flight on the X server.
        actor.handle_management(DisplayMgmt::RequestWindow).unwrap();
        let mut frame_n1 = drain_grants()
            .pop()
            .expect("second distinct swapchain buffer granted while Frame N is in flight");
        let ptr_n1 = frame_n1.frame.as_u32_slice().as_ptr() as usize;
        assert_ne!(
            ptr_n, ptr_n1,
            "Frame N+1 must write into a distinct MIT-SHM segment"
        );
        frame_n1.frame.as_u32_slice_mut().fill(0xFF44_5566);

        // 5. Present Frame N+1 as well, then pump handle_os(Busy) (non-blocking) until
        //    XShmCompletionEvent recycles a buffer and satisfies a new request.
        actor
            .handle_data(DisplayData::Present { window: frame_n1 })
            .unwrap();
        actor.handle_management(DisplayMgmt::RequestWindow).unwrap();

        let deadline = Instant::now() + Duration::from_secs(2);
        let mut recycled = None;
        while Instant::now() < deadline {
            actor.handle_os(SystemStatus::Busy).unwrap();
            if let Some(w) = drain_grants().pop() {
                recycled = Some(w);
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        let recycled = recycled.expect("XShmCompletionEvent must recycle buffer to WindowKeeper");
        let ptr_recycled = recycled.frame.as_u32_slice().as_ptr() as usize;
        assert!(
            ptr_recycled == ptr_n || ptr_recycled == ptr_n1,
            "recycled buffer must come from the current generation's SHM pool"
        );

        // 6. Trigger rapid resizes while a frame is in flight and verify clean teardown.
        actor
            .handle_data(DisplayData::Present { window: recycled })
            .unwrap();
        for &(w, h) in &[(320, 240), (640, 480), (512, 384)] {
            actor
                .handle_control(DisplayControl::SetSize {
                    id: pixelflow_runtime::api::private::WindowId(1),
                    width: w,
                    height: h,
                })
                .unwrap();
            actor.handle_os(SystemStatus::Busy).unwrap();
        }

        // Destroy window cleanly.
        actor
            .handle_management(DisplayMgmt::Destroy {
                id: pixelflow_runtime::api::private::WindowId(1),
            })
            .unwrap();
    }

    // Give Xvfb a brief moment to process XShmDetach / connection close.
    std::thread::sleep(Duration::from_millis(20));

    if let (Some(before), Some(after)) = (shm_before, count_proc_sysvipc_shm()) {
        assert!(
            after <= before,
            "MIT-SHM segment leak detected in /proc/sysvipc/shm: before={before}, after={after}"
        );
    }
}

#[test]
fn linux_ops_allocate_swapchain_and_present_2560x1584_zero_copy() {
    if !has_x11_display() {
        eprintln!("Skipping live X11 2560x1584 benchmark test: DISPLAY is not set");
        return;
    }

    const W: u32 = 2560;
    const H: u32 = 1584;
    const FRAMES: usize = 30;

    let mut ops = LinuxOps::new().expect("LinuxOps::new");
    let mut out = DriverOut::default();

    ops.handle_management(
        DisplayMgmt::Create {
            settings: WindowDescriptor {
                width: W,
                height: H,
                title: "2560x1584 Zero-Copy Bench".into(),
                ..Default::default()
            },
        },
        &mut out,
    )
    .unwrap();

    let surface = out
        .emits
        .drain(..)
        .find_map(|e| match e {
            DriverEmit::Event(DisplayEvent::WindowCreated { surface }) => Some(surface),
            _ => None,
        })
        .expect("WindowCreated emitted");

    let surface = Surface {
        width_px: W,
        height_px: H,
        frame_width: W,
        frame_height: H,
        ..surface
    };

    let require_shm = std::env::var("PIXELFLOW_REQUIRE_SHM").is_ok_and(|v| v == "1");
    let mut using_shm = true;
    let mut pool: Vec<Window> = ops
        .allocate_swapchain(surface)
        .into_iter()
        .map(|frame| {
            let is_shm = frame.storage_ref::<ShmFrameStorage>().is_some();
            if require_shm {
                assert!(
                    is_shm,
                    "PIXELFLOW_REQUIRE_SHM=1: 2560x1584 slot must use MIT-SHM"
                );
            }
            using_shm &= is_shm;
            Window {
                id: surface.id,
                frame,
                width_px: W,
                height_px: H,
                scale: 1.0,
                generation: pixelflow_runtime::display::messages::Generation::NONE.next(),
            }
        })
        .collect();
    assert_eq!(pool.len(), 2);

    // Warmup
    let w0 = pool.pop().unwrap();
    ops.handle_data(DisplayData::Present { window: w0 }, &mut out)
        .unwrap();
    while pool.len() < 2 {
        let _ = ops.handle_os(SystemStatus::Busy, &mut out).unwrap();
        for emit in out.emits.drain(..) {
            if let DriverEmit::Blitted(w) = emit {
                pool.push(w);
            }
        }
    }

    // Measure async zero-copy submit + completion recycling over FRAMES frames.
    let start = Instant::now();
    let mut dispatch_total = Duration::ZERO;
    for _ in 0..FRAMES {
        while pool.is_empty() {
            let status = ops.handle_os(SystemStatus::Busy, &mut out).unwrap();
            for emit in out.emits.drain(..) {
                if let DriverEmit::Blitted(w) = emit {
                    pool.push(w);
                }
            }
            if status == ActorStatus::Idle && pool.is_empty() {
                std::thread::yield_now();
            }
        }
        let win = pool.pop().unwrap();
        let t0 = Instant::now();
        ops.handle_data(DisplayData::Present { window: win }, &mut out)
            .unwrap();
        dispatch_total += t0.elapsed();
    }
    // Wait for remaining in-flight frames to complete.
    while pool.len() < 2 {
        let _ = ops.handle_os(SystemStatus::Busy, &mut out).unwrap();
        for emit in out.emits.drain(..) {
            if let DriverEmit::Blitted(w) = emit {
                pool.push(w);
            }
        }
    }
    let total = start.elapsed();

    eprintln!(
        "{} 2560x1584 ({:.2} MB): dispatch={:.3} ms/frame, pipelined_total={:.3} ms/frame",
        if using_shm {
            "ZERO-COPY MIT-SHM"
        } else {
            "FALLBACK ASYNC XPutImage"
        },
        (W as f64 * H as f64 * 4.0) / (1024.0 * 1024.0),
        dispatch_total.as_secs_f64() * 1000.0 / FRAMES as f64,
        total.as_secs_f64() * 1000.0 / FRAMES as f64,
    );

    ops.handle_management(DisplayMgmt::Destroy { id: surface.id }, &mut out)
        .unwrap();
}
