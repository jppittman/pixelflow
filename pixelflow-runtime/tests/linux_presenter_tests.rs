#![cfg(target_os = "linux")]

use pixelflow_graphics::render::color::Bgra8;
use pixelflow_graphics::render::Frame;
use pixelflow_runtime::api::public::{WindowDescriptor, WindowId};
use pixelflow_runtime::display::messages::{Generation, Window};
use pixelflow_runtime::platform::linux::window::{ShmMode, X11Window};
use pixelflow_runtime::platform::waker::X11Waker;
use std::time::{Duration, Instant};

fn make_window(id: WindowId, width: u32, height: u32, fill: Bgra8) -> Window {
    let mut frame = Frame::<Bgra8>::new(width, height);
    frame.data.fill(fill);
    Window {
        id,
        frame,
        width_px: width,
        height_px: height,
        scale: 1.0,
        generation: Generation::NONE.next(),
    }
}

fn recv_blitted_blocking(win: &X11Window, timeout: Duration) -> Window {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(returned) = win.try_recv_blitted() {
            return returned;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for X11Presenter to return blitted window"
        );
        std::thread::sleep(Duration::from_micros(200));
    }
}

/// Verifies MIT-SHM async presentation, dynamic SHM reallocation across resizes,
/// and deterministic teardown when an X11 display is available (run under `xvfb-run`).
#[test]
#[ignore = "Requires X11 display server (run via xvfb-run -a)"]
fn x11_presenter_shm_and_resize_and_teardown() {
    let waker = X11Waker::new();
    let desc = WindowDescriptor {
        width: 320,
        height: 240,
        title: "shm-test".to_string(),
        ..Default::default()
    };
    let mut win = X11Window::new_with_shm_mode(&desc, &waker, ShmMode::Auto)
        .expect("X11Window::new should succeed under Xvfb");
    let id = WindowId(win.window);

    let buf1 = make_window(id, 320, 240, Bgra8::new(10, 20, 30, 255));
    win.present_async(buf1).expect("submit frame 1");
    let returned1 = recv_blitted_blocking(&win, Duration::from_secs(5));
    assert_eq!((returned1.frame.width, returned1.frame.height), (320, 240));
    assert!(
        win.is_shm_active(),
        "Xvfb should support MIT-SHM on local display"
    );

    // Resize to a different dimension -> SHM segment must reallocate cleanly without leaking.
    let buf2 = make_window(id, 640, 480, Bgra8::new(40, 50, 60, 255));
    win.present_async(buf2).expect("submit resized frame");
    let returned2 = recv_blitted_blocking(&win, Duration::from_secs(5));
    assert_eq!((returned2.frame.width, returned2.frame.height), (640, 480));
    assert!(win.is_shm_active());

    drop(win);
}

/// Verifies `XPutImage` fallback off the event thread when MIT-SHM is disabled.
#[test]
#[ignore = "Requires X11 display server (run via xvfb-run -a)"]
fn x11_presenter_put_image_fallback_off_event_thread() {
    let waker = X11Waker::new();
    let desc = WindowDescriptor {
        width: 320,
        height: 240,
        title: "fallback-test".to_string(),
        ..Default::default()
    };
    let mut win = X11Window::new_with_shm_mode(&desc, &waker, ShmMode::Disabled)
        .expect("X11Window::new_with_shm_mode(Disabled) should succeed under Xvfb");
    let id = WindowId(win.window);

    let buf = make_window(id, 320, 240, Bgra8::new(90, 80, 70, 255));
    win.present_async(buf).expect("submit fallback frame");
    let returned = recv_blitted_blocking(&win, Duration::from_secs(5));
    assert_eq!((returned.frame.width, returned.frame.height), (320, 240));
    assert!(
        !win.is_shm_active(),
        "MIT-SHM must remain inactive in Disabled fallback mode"
    );

    drop(win);
}

/// Before-and-after 2560x1584 benchmark comparing:
/// - Baseline: single-buffered synchronous `XPutImage` (render + present sequential on event thread)
/// - New: double-buffered asynchronous MIT-SHM (render overlaps with off-thread presentation;
///   event-thread submit latency is non-blocking)
#[test]
#[ignore = "Requires X11 display server (run via xvfb-run -a)"]
fn bench_2560x1584_sync_put_image_vs_async_double_buffer_shm() {
    const W: u32 = 2560;
    const H: u32 = 1584;
    const FRAMES: usize = 12;
    const SIMULATED_RENDER: Duration = Duration::from_millis(8);

    let waker = X11Waker::new();
    let desc = WindowDescriptor {
        width: W,
        height: H,
        title: "bench-2560x1584".to_string(),
        ..Default::default()
    };
    let mut win = X11Window::new_with_shm_mode(&desc, &waker, ShmMode::Auto)
        .expect("X11Window creation should succeed under Xvfb");
    let id = WindowId(win.window);

    // Warm up one frame so SHM segment is allocated before timing.
    let warm = make_window(id, W, H, Bgra8::new(1, 2, 3, 255));
    win.present_async(warm).unwrap();
    let mut buf_a = recv_blitted_blocking(&win, Duration::from_secs(5));
    let buf_b = make_window(id, W, H, Bgra8::new(4, 5, 6, 255));

    // 1. Baseline: single-buffered synchronous XPutImage on the event thread.
    let mut sync_present_total = Duration::ZERO;
    let baseline_start = Instant::now();
    for _ in 0..FRAMES {
        // Simulate render
        std::thread::sleep(SIMULATED_RENDER);
        // Synchronous present blocks the event thread
        let t0 = Instant::now();
        let (returned_frame, res) = win.present(buf_a.frame);
        sync_present_total += t0.elapsed();
        res.expect("sync XPutImage should succeed");
        buf_a.frame = returned_frame;
    }
    let baseline_total = baseline_start.elapsed();

    // 2. New: double-buffered async MIT-SHM off the event thread.
    let mut event_thread_submit_max = Duration::ZERO;
    let mut event_thread_submit_total = Duration::ZERO;
    let async_start = Instant::now();

    // Prime frame 0
    std::thread::sleep(SIMULATED_RENDER);
    let t0 = Instant::now();
    win.present_async(buf_a).unwrap();
    let dt = t0.elapsed();
    event_thread_submit_total += dt;
    event_thread_submit_max = event_thread_submit_max.max(dt);
    let mut current = buf_b;

    for _ in 1..FRAMES {
        // Frame N+1 renders into `current` WHILE frame N blits on the presenter thread!
        std::thread::sleep(SIMULATED_RENDER);
        let t0 = Instant::now();
        win.present_async(current).unwrap();
        let dt = t0.elapsed();
        event_thread_submit_total += dt;
        event_thread_submit_max = event_thread_submit_max.max(dt);

        // Wait for the previous frame's buffer to recycle for frame N+2.
        current = recv_blitted_blocking(&win, Duration::from_secs(5));
    }
    // Drain the final in-flight frame.
    let _last = recv_blitted_blocking(&win, Duration::from_secs(5));
    let async_total = async_start.elapsed();

    let baseline_per_frame = baseline_total / FRAMES as u32;
    let async_per_frame = async_total / FRAMES as u32;
    let sync_present_avg = sync_present_total / FRAMES as u32;
    let async_submit_avg = event_thread_submit_total / FRAMES as u32;

    eprintln!(
        "\n=== 2560x1584 Presentation Benchmark ({FRAMES} frames, render={SIMULATED_RENDER:?}) ===\n\
         Baseline (single-buf sync XPutImage): total={baseline_total:?}, frame={baseline_per_frame:?}, event_thread_block={sync_present_avg:?}\n\
         Double-buf async MIT-SHM:             total={async_total:?}, frame={async_per_frame:?}, event_thread_submit_avg={async_submit_avg:?}, max={event_thread_submit_max:?}\n\
         MIT-SHM active: {}\n",
        win.is_shm_active()
    );

    assert!(
        win.is_shm_active(),
        "MIT-SHM should be active for the benchmark"
    );
    assert!(
        async_total < baseline_total,
        "double-buffered async MIT-SHM ({async_total:?}) should beat single-buffered sync XPutImage ({baseline_total:?})"
    );
    assert!(
        event_thread_submit_max < Duration::from_millis(5),
        "event thread dispatch must be non-blocking (got max {event_thread_submit_max:?})"
    );
}
