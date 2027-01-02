//! The tests, and the runner that calls them on the main thread.

use actor_scheduler::SystemStatus;
use pixelflow_runtime::api::public::{ColorSpace, WindowDescriptor};
use pixelflow_runtime::display::messages::{DisplayEvent, DisplayMgmt, Surface, Window, WindowId};
use pixelflow_runtime::display::ops::{DriverEmit, DriverOut, PlatformOps};
use pixelflow_runtime::display::window_keeper::{Presented, WindowKeeper};
use pixelflow_runtime::platform::PlatformMemory;
use pixelflow_runtime::platform::macos::{MetalOps, Presentation};
use std::ffi::c_void;
use std::fs::File;
use std::time::Duration;

type Test = fn(&mut MetalOps);

/// Every test, by name. Each opens its own window and destroys it.
const TESTS: &[(&str, Test)] = &[
    (
        "it_should_show_frames_through_a_plain_layer_that_never_redraws",
        plain_layer,
    ),
    (
        "it_should_lend_three_surface_frames_per_window",
        three_frames,
    ),
    (
        "it_should_tag_every_lent_surface_with_the_windows_color_space",
        tagged_srgb,
    ),
    (
        "it_should_run_the_display_link_only_while_a_displaced_surface_is_held",
        link_follows_held,
    ),
    (
        "it_should_hold_a_displaced_surface_while_in_use_and_release_it_once_after",
        release_after_use,
    ),
    (
        "it_should_leak_no_surface_across_resizes_and_destroy",
        no_leak_across_resizes,
    ),
    (
        "display_link_drives_frames_before_the_first_present",
        native_refresh,
    ),
];

fn native_refresh(ops: &mut MetalOps) {
    ops.observe_refresh();
    let surface = open(ops, 200, 120);
    let mut previous = None;
    let mut count = 0;
    while count < 6 {
        let mut out = DriverOut::default();
        ops.handle_os(SystemStatus::Idle, &mut out)
            .expect("pump refresh");
        let Some(sample) = out.refresh else { continue };
        assert!(sample.target_timestamp > sample.timestamp);
        assert_eq!(
            sample.target_timestamp - sample.timestamp,
            sample.refresh_interval
        );
        if let Some(last) = previous {
            assert!(sample.timestamp > last);
        }
        previous = Some(sample.timestamp);
        count += 1;
    }
    close(ops, surface.id);
}

/// How long one test may take before the runner says which one hung and exits. A pump that
/// is never woken blocks forever; this turns that into a named failure.
const WATCHDOG: Duration = Duration::from_secs(60);

/// Passes with a surface forced in use, during which it must not be released. At 60–120 Hz
/// this is a quarter to half a second of refreshes.
const PASSES_WHILE_IN_USE: usize = 30;

pub fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let has = |flag: &str| args.iter().any(|a| a == flag);
    if has("--list") {
        // No ignored tests: listing them prints nothing.
        if !has("--ignored") {
            for (name, _) in TESTS {
                println!("{name}: test");
            }
        }
        return;
    }
    if has("--ignored") {
        return;
    }
    let exact = has("--exact");
    let filters: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let selected = |name: &str| {
        filters.is_empty()
            || filters.iter().any(|f| match exact {
                true => name == f.as_str(),
                false => name.contains(f.as_str()),
            })
    };

    let mut stage = Stage::take();
    let mut ran = 0;
    for (name, test) in TESTS.iter().filter(|(name, _)| selected(name)) {
        println!("test {name} ...");
        let watchdog = start_watchdog(name);
        test(stage.ops());
        drop(watchdog);
        println!("test {name} ... ok");
        ran += 1;
    }
    println!("test result: ok. {ran} passed; 0 failed");
}

/// This process's turn at the screen, and the platform ops that exist only within it.
///
/// A test runner starts each test of this target in a process of its own, several at once, and
/// each asks to become the active application. macOS grants that to one of them. A window of a
/// process that lost stays behind the windows of whatever application is in front, the window
/// server reports it occluded, and the ops withhold refreshes from an occluded window: a test
/// that waits for a refresh then waits forever. So the processes take turns, and a turn lasts
/// from before the ops ask to be active until every window they made is gone.
///
/// The stage owns the ops and only lends them, so nothing can hold them, or a window of theirs,
/// once the turn has passed. The turn is an exclusive lock on one file: the kernel ends it with
/// the process, however the process ends.
struct Stage {
    /// Never dropped: `MetalOps`'s `Drop` terminates `NSApp`, which exits the process with
    /// status 0. Dropped while a failed test unwinds, it would turn the failure into a pass.
    ops: std::mem::ManuallyDrop<MetalOps>,
    /// Declared after the ops, so it is released after them.
    #[expect(
        dead_code,
        reason = "held for its lock, which closing the file releases"
    )]
    turn: File,
}

impl Stage {
    /// Blocks until no other process holds the turn, then starts the ops.
    fn take() -> Self {
        let path = std::env::temp_dir().join("pixelflow-macos-presentation.turn");
        let turn = File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
            .unwrap_or_else(|e| panic!("cannot open the screen turn {}: {e}", path.display()));
        turn.lock()
            .unwrap_or_else(|e| panic!("cannot take the screen turn {}: {e}", path.display()));
        let ops = std::mem::ManuallyDrop::new(MetalOps::new().expect("MetalOps::new failed"));
        Self { ops, turn }
    }

    fn ops(&mut self) -> &mut MetalOps {
        &mut self.ops
    }
}

/// A thread that exits the process, naming `name`, unless dropped within [`WATCHDOG`].
fn start_watchdog(name: &'static str) -> std::sync::mpsc::Sender<()> {
    let (done, finished) = std::sync::mpsc::channel::<()>();
    std::thread::spawn(move || {
        if let Err(std::sync::mpsc::RecvTimeoutError::Timeout) = finished.recv_timeout(WATCHDOG) {
            eprintln!("test {name} hung for {WATCHDOG:?}: the pump was never woken");
            std::process::exit(101);
        }
    });
    done
}

// --- Objective-C and IOSurface, as much as the tests need ---

type Id = *mut c_void;

#[link(name = "Cocoa", kind = "framework")]
unsafe extern "C" {
    fn objc_msgSend();
    fn sel_registerName(name: *const std::ffi::c_char) -> *mut c_void;
    fn objc_getClass(name: *const std::ffi::c_char) -> Id;
}

#[link(name = "IOSurface", kind = "framework")]
unsafe extern "C" {
    fn IOSurfaceIncrementUseCount(surface: *mut c_void);
    fn IOSurfaceDecrementUseCount(surface: *mut c_void);
    fn IOSurfaceGetBaseAddress(surface: *mut c_void) -> *mut c_void;
    fn IOSurfaceCopyValue(surface: *mut c_void, key: *const c_void) -> *const c_void;
    static kIOSurfaceColorSpace: *const c_void;
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    static kCGColorSpaceSRGB: *const c_void;
    fn CGColorSpaceCreateWithName(name: *const c_void) -> *mut c_void;
    fn CGColorSpaceCopyPropertyList(space: *mut c_void) -> *const c_void;
    fn CGColorSpaceRelease(space: *mut c_void);
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFEqual(a: *const c_void, b: *const c_void) -> u8;
    fn CFRelease(cf: *const c_void);
}

/// Whether `surface` carries the sRGB color space, as the window server reads it.
fn is_tagged_srgb(surface: *mut c_void) -> bool {
    unsafe {
        let stored = IOSurfaceCopyValue(surface, kIOSurfaceColorSpace);
        if stored.is_null() {
            return false;
        }
        let space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        let srgb = CGColorSpaceCopyPropertyList(space);
        CGColorSpaceRelease(space);
        let equal = CFEqual(stored, srgb) != 0;
        CFRelease(srgb);
        CFRelease(stored);
        equal
    }
}

/// `[obj sel]` returning `R`.
unsafe fn send<R>(obj: Id, sel: &std::ffi::CStr) -> R {
    let f: unsafe extern "C" fn(Id, *mut c_void) -> R =
        unsafe { std::mem::transmute(objc_msgSend as unsafe extern "C" fn()) };
    unsafe { f(obj, sel_registerName(sel.as_ptr())) }
}

/// The layer of window `id`'s content view. A `WindowId` is its `NSWindow` pointer.
fn layer_of(id: WindowId) -> Id {
    unsafe {
        let view: Id = send(id.0 as Id, c"contentView");
        send(view, c"layer")
    }
}

/// `[obj isKindOfClass:NSClassFromString(name)]`, as the `BOOL` byte.
fn is_kind_of(obj: Id, name: &std::ffi::CStr) -> i8 {
    unsafe {
        let class = objc_getClass(name.as_ptr());
        let f: unsafe extern "C" fn(Id, *mut c_void, Id) -> i8 =
            std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f(obj, sel_registerName(c"isKindOfClass:".as_ptr()), class)
    }
}

fn nsstring(s: Id) -> String {
    let utf8: *const std::ffi::c_char = unsafe { send(s, c"UTF8String") };
    unsafe { std::ffi::CStr::from_ptr(utf8) }
        .to_string_lossy()
        .into_owned()
}

// --- Driving the ops the way `PlatformActor` does ---

fn open(ops: &mut MetalOps, width: u32, height: u32) -> Surface {
    let mut out = DriverOut::default();
    let settings = WindowDescriptor {
        title: "macos_presentation".to_string(),
        size: pixelflow_runtime::geometry::LogicalSize::new(width, height),
        color_space: ColorSpace::Srgb,
        ..Default::default()
    };
    ops.handle_management(DisplayMgmt::Create { settings }, &mut out)
        .expect("Create failed");
    out.emits
        .into_iter()
        .find_map(|emit| match emit {
            DriverEmit::Event(DisplayEvent::WindowCreated { surface }) => Some(surface),
            _ => None,
        })
        .expect("no WindowCreated")
}

fn close(ops: &mut MetalOps, id: WindowId) {
    let mut out = DriverOut::default();
    ops.handle_management(DisplayMgmt::Destroy { id }, &mut out)
        .expect("Destroy failed");
    assert!(
        ops.presentation(id).is_none(),
        "the window outlived Destroy"
    );
}

fn keeper_for(ops: &mut MetalOps, surface: Surface) -> WindowKeeper {
    let mut keeper = WindowKeeper::new(MetalOps::FRAMES);
    keeper.surface_changed(surface, |s| ops.allocate(s));
    keeper
}

fn lend(keeper: &mut WindowKeeper) -> Option<Window> {
    keeper.request();
    keeper.pending_grant()
}

fn present(ops: &mut MetalOps, keeper: &mut WindowKeeper, window: Window) {
    let mut out = DriverOut::default();
    if let Presented::Blit(window) = keeper.presented(window) {
        ops.handle_data(
            pixelflow_runtime::display::messages::DisplayData::Present { window },
            &mut out,
        )
        .expect("Present failed");
    }
    assert!(
        out.emits.is_empty(),
        "a present returned something at once: {:?}",
        out.emits
    );
}

/// One `handle_os` pass, blocking until something wakes the pump. The frames it gives back.
fn pass(ops: &mut MetalOps) -> (Vec<Window>, Vec<DisplayEvent>) {
    drain(ops, SystemStatus::Idle)
}

fn drain(ops: &mut MetalOps, status: SystemStatus) -> (Vec<Window>, Vec<DisplayEvent>) {
    let mut out = DriverOut::default();
    ops.handle_os(status, &mut out).expect("handle_os failed");
    let (mut released, mut events) = (Vec::new(), Vec::new());
    for emit in out.emits {
        match emit {
            DriverEmit::Blitted(window) => released.push(window),
            DriverEmit::Event(event) => events.push(event),
        }
    }
    (released, events)
}

/// One `handle_os` pass that does not wait for anything.
fn pass_now(ops: &mut MetalOps) -> (Vec<Window>, Vec<DisplayEvent>) {
    drain(ops, SystemStatus::Busy)
}

fn state(ops: &MetalOps, id: WindowId) -> Presentation {
    ops.presentation(id).expect("no such window")
}

// --- The tests ---

fn plain_layer(ops: &mut MetalOps) {
    let surface = open(ops, 160, 100);
    let layer = layer_of(surface.id);
    assert!(!layer.is_null(), "the content view has no layer");
    unsafe {
        assert_eq!(
            is_kind_of(layer, c"CALayer"),
            1,
            "the layer is a Core Animation layer"
        );
        assert_eq!(
            is_kind_of(layer, c"CAMetalLayer"),
            0,
            "and not Metal's: presentation does not go through Metal"
        );
        let gravity: Id = send(layer, c"contentsGravity");
        assert_eq!(
            nsstring(gravity),
            "topLeft",
            "a resize must not stretch the shown frame"
        );
        let scale: f64 = send(layer, c"contentsScale");
        assert_eq!(scale, surface.scale, "one frame pixel is one device pixel");
        let view: Id = send(surface.id.0 as Id, c"contentView");
        let policy: isize = send(view, c"layerContentsRedrawPolicy");
        assert_eq!(policy, 0, "AppKit must never redraw over the shown surface");
    }
    close(ops, surface.id);
}

fn three_frames(ops: &mut MetalOps) {
    assert_eq!(MetalOps::FRAMES, 3);
    let surface = open(ops, 120, 80);
    let mut keeper = keeper_for(ops, surface);
    let lent: Vec<Window> = std::iter::from_fn(|| lend(&mut keeper)).collect();
    assert_eq!(lent.len(), 3, "the keeper lends three, then none");
    let mut bases: Vec<_> = lent
        .iter()
        .map(|w| {
            let base = unsafe { IOSurfaceGetBaseAddress(w.frame.data.as_io_surface()) };
            assert_eq!(w.frame.data.as_ptr().cast::<c_void>(), base.cast_const());
            assert_eq!(
                (w.frame.width, w.frame.height),
                (
                    surface.physical.width() as usize,
                    surface.physical.height() as usize
                )
            );
            base
        })
        .collect();
    bases.sort();
    bases.dedup();
    assert_eq!(bases.len(), 3, "three distinct surfaces");
    drop(lent);
    close(ops, surface.id);
}

fn tagged_srgb(ops: &mut MetalOps) {
    let surface = open(ops, 120, 80);
    let mut keeper = keeper_for(ops, surface);
    let lent: Vec<Window> = std::iter::from_fn(|| lend(&mut keeper)).collect();
    assert_eq!(lent.len(), MetalOps::FRAMES);
    for window in &lent {
        assert!(
            is_tagged_srgb(window.frame.data.as_io_surface()),
            "a lent surface is not tagged sRGB, so the window server would show it unconverted"
        );
    }
    drop(lent);
    close(ops, surface.id);
}

fn link_follows_held(ops: &mut MetalOps) {
    let surface = open(ops, 120, 80);
    let id = surface.id;
    let mut keeper = keeper_for(ops, surface);
    let idle = Presentation {
        shown: false,
        held: 0,
        link_running: false,
    };
    assert_eq!(
        state(ops, id),
        idle,
        "a new window holds nothing and its link is paused"
    );

    let first = lend(&mut keeper).expect("a frame");
    present(ops, &mut keeper, first);
    assert_eq!(
        state(ops, id),
        Presentation {
            shown: true,
            held: 0,
            link_running: false
        },
        "a shown frame is not held: nothing to wait for"
    );

    let second = lend(&mut keeper).expect("a frame");
    present(ops, &mut keeper, second);
    assert_eq!(
        state(ops, id),
        Presentation {
            shown: true,
            held: 1,
            link_running: true
        },
        "a displaced frame is held and the link runs"
    );

    // The refresh wakes the pump until the window server lets go.
    while state(ops, id).held > 0 {
        let (released, _) = pass(ops);
        released.into_iter().for_each(|w| keeper.rest(w));
    }
    assert_eq!(
        state(ops, id),
        Presentation {
            shown: true,
            held: 0,
            link_running: false
        },
        "with nothing held the link is paused again"
    );
    close(ops, id);
}

fn release_after_use(ops: &mut MetalOps) {
    let surface = open(ops, 200, 120);
    let id = surface.id;
    let mut keeper = keeper_for(ops, surface);

    let first = lend(&mut keeper).expect("a frame");
    let first_surface = first.frame.data.as_io_surface();
    present(ops, &mut keeper, first);
    // Pinned in use, as if the window server never let go.
    unsafe { IOSurfaceIncrementUseCount(first_surface) };
    let second = lend(&mut keeper).expect("a frame");
    present(ops, &mut keeper, second);

    for n in 0..PASSES_WHILE_IN_USE {
        let (released, _) = pass(ops);
        assert!(released.is_empty(), "released while in use, at pass {n}");
        let now = state(ops, id);
        assert_eq!(now.held, 1, "pass {n}");
        assert!(
            now.link_running,
            "the link runs while a surface is held (pass {n})"
        );
    }

    unsafe { IOSurfaceDecrementUseCount(first_surface) };
    let released = loop {
        let (released, _) = pass(ops);
        if !released.is_empty() {
            break released;
        }
    };
    assert_eq!(released.len(), 1, "one surface was held, one comes back");
    let back = &released[0];
    assert_eq!(
        back.frame.data.as_io_surface(),
        first_surface,
        "the displaced surface came back"
    );
    let base = unsafe { IOSurfaceGetBaseAddress(first_surface) };
    assert_eq!(
        back.frame.data.as_ptr().cast::<c_void>(),
        base.cast_const(),
        "locked again, at its base"
    );
    assert_eq!(
        state(ops, id),
        Presentation {
            shown: true,
            held: 0,
            link_running: false
        }
    );

    // Exactly once: later passes give nothing more back. Something must wake them, and nothing
    // is held, so ask the pump not to wait.
    for _ in 0..5 {
        let (again, _) = pass_now(ops);
        assert!(again.is_empty(), "a surface was given back twice");
    }
    released.into_iter().for_each(|w| keeper.rest(w));
    close(ops, id);
}

fn no_leak_across_resizes(ops: &mut MetalOps) {
    let before = PlatformMemory::live();
    let surface = open(ops, 160, 100);
    let id = surface.id;
    let mut keeper = keeper_for(ops, surface);

    for step in 0..6u32 {
        // Two frames out to the window: one shown, one held (or shown, if the first is done).
        for _ in 0..2 {
            let window = lend(&mut keeper).expect("a frame");
            present(ops, &mut keeper, window);
        }
        // A third lent and not yet back, as the renderer would have it during the resize.
        let in_flight = lend(&mut keeper);

        // The platform reports a new lattice. Which OS event reported it does not matter here
        // (`poll_resize` is not what is under test): what does is that the keeper drops the old
        // generation's resting frames, the renderer's comes back superseded, and the shown and
        // held ones are given back when displaced and dropped there.
        let resized = Surface {
            physical: pixelflow_runtime::geometry::PhysicalSize::new(
                surface.physical.width() + 40 * (step + 1),
                surface.physical.height() + 20 * (step + 1),
            ),
            ..surface
        };
        keeper.surface_changed(resized, |s| ops.allocate(s));
        // The renderer's frame comes back superseded and is dropped by the keeper.
        if let Some(window) = in_flight {
            assert!(matches!(keeper.presented(window), Presented::Superseded));
        }
    }
    // Let the window server finish with everything displaced.
    while state(ops, id).held > 0 {
        let (released, _) = pass(ops);
        released.into_iter().for_each(|w| keeper.rest(w));
    }
    close(ops, id);
    drop(keeper);
    assert_eq!(
        PlatformMemory::live(),
        before,
        "every surface allocated across six resizes is released after Destroy"
    );
}
