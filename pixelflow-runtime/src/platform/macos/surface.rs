//! Frame memory the window server reads: an `IOSurface` in `PlatformPixel`'s byte order.
//!
//! A surface is in one of two states, and each is its own type, so the state is never a
//! question asked at runtime:
//!
//! - [`IoSurfaceMemory`] is **locked** for the CPU. It is `PlatformMemory`: it derefs to the
//!   pixels, so it is what a frame is written through, and it is the only form that ever leaves
//!   the platform (lent to the renderer, resting in the keeper).
//! - [`Unlocked`] is a surface the window server may read: shown as a layer's contents, or
//!   displaced and not yet let go. It has no deref, so writing a surface that is not locked is
//!   not a check that could be forgotten, it is a program that does not compile.
//!
//! The only ways between them are [`IoSurfaceMemory::unlock`] and [`Unlocked::lock`], each
//! consuming the other, and each asserting that IOKit agreed
//! (`docs/runtime/2026-12-11-zero-copy-presentation.md` §5, PR 3).

use crate::api::public::ColorSpace;
use crate::platform::PlatformPixel;
use crate::platform::macos::sys::Id;
use pixelflow_graphics::render::color::Pixel;
use pixelflow_graphics::render::scene::RenderTarget;
#[cfg(feature = "metal")]
use pixelflow_graphics::render::scene::Scene;
use std::ffi::c_void;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};

type IoSurfaceRef = *mut c_void;
type CfTypeRef = *const c_void;
type CfAllocatorRef = *const c_void;
type CfStringRef = *const c_void;
type CfDictionaryRef = *const c_void;
type CfIndex = isize;

/// `kCFNumberSInt64Type`.
const CF_NUMBER_SINT64: CfIndex = 4;
/// `kIOReturnSuccess`.
const IO_RETURN_SUCCESS: i32 = 0;
/// `IOSurfaceLock` options: none, i.e. read-write.
const LOCK_READ_WRITE: u32 = 0;
/// Bytes in one [`PlatformPixel`]: the surface's bytes per element.
const BYTES_PER_PIXEL: usize = std::mem::size_of::<PlatformPixel>();
/// The four-character codes of the 8-bit-per-channel formats Core Animation shows from an
/// `IOSurface` as they are, the letters naming the channels in memory order. Facts about the
/// window server, not about our pixel: which one a frame uses is read off `PlatformPixel`.
const SHOWABLE_FORMATS: [[u8; 4]; 1] = [*b"BGRA"];

/// The surface's pixel format: `PlatformPixel`'s channels in memory order, read off
/// [`Pixel::packed_shifts`], the one statement of the byte order.
///
/// # Panics
///
/// Panics if `PlatformPixel` has no packed form, or its order is not one the window server can
/// show from a surface: frames in that order could never reach the screen without a copy.
fn pixel_format() -> u32 {
    let shifts = PlatformPixel::packed_shifts()
        .expect("PlatformPixel has no packed RGBA form, so no IOSurface format holds it");
    let mut order = [0u8; 4];
    for (channel, shift) in b"RGBA".iter().zip(shifts) {
        assert!(
            shift % 8 == 0 && shift < 32,
            "PlatformPixel packs a channel at bit {shift}, not at a byte"
        );
        order[(shift / 8) as usize] = *channel;
    }
    assert!(
        SHOWABLE_FORMATS.contains(&order),
        "PlatformPixel's byte order {:?} is not one Core Animation shows from an IOSurface ({:?})",
        String::from_utf8_lossy(&order),
        SHOWABLE_FORMATS.map(|f| String::from_utf8_lossy(&f).into_owned()),
    );
    u32::from_be_bytes(order)
}

#[repr(C)]
struct CfDictionaryCallBacks {
    _opaque: [u8; 0],
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFTypeDictionaryKeyCallBacks: CfDictionaryCallBacks;
    static kCFTypeDictionaryValueCallBacks: CfDictionaryCallBacks;
    fn CFDictionaryCreate(
        allocator: CfAllocatorRef,
        keys: *const CfTypeRef,
        values: *const CfTypeRef,
        count: CfIndex,
        key_callbacks: *const CfDictionaryCallBacks,
        value_callbacks: *const CfDictionaryCallBacks,
    ) -> CfDictionaryRef;
    fn CFNumberCreate(allocator: CfAllocatorRef, kind: CfIndex, value: *const c_void) -> CfTypeRef;
    fn CFRelease(cf: CfTypeRef);
    fn CFEqual(a: CfTypeRef, b: CfTypeRef) -> u8;
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    static kCGColorSpaceSRGB: CfStringRef;
    fn CGColorSpaceCreateWithName(name: CfStringRef) -> *mut c_void;
    fn CGColorSpaceCopyPropertyList(space: *mut c_void) -> CfTypeRef;
    fn CGColorSpaceRelease(space: *mut c_void);
}

#[link(name = "IOSurface", kind = "framework")]
unsafe extern "C" {
    static kIOSurfaceWidth: CfStringRef;
    static kIOSurfaceHeight: CfStringRef;
    static kIOSurfaceBytesPerElement: CfStringRef;
    static kIOSurfacePixelFormat: CfStringRef;
    static kIOSurfaceColorSpace: CfStringRef;
    fn IOSurfaceSetValue(surface: IoSurfaceRef, key: CfStringRef, value: CfTypeRef);
    fn IOSurfaceCopyValue(surface: IoSurfaceRef, key: CfStringRef) -> CfTypeRef;
    fn IOSurfaceCreate(properties: CfDictionaryRef) -> IoSurfaceRef;
    fn IOSurfaceLock(surface: IoSurfaceRef, options: u32, seed: *mut u32) -> i32;
    fn IOSurfaceUnlock(surface: IoSurfaceRef, options: u32, seed: *mut u32) -> i32;
    fn IOSurfaceGetBaseAddress(surface: IoSurfaceRef) -> *mut c_void;
    fn IOSurfaceGetBytesPerRow(surface: IoSurfaceRef) -> usize;
    fn IOSurfaceGetWidth(surface: IoSurfaceRef) -> usize;
    fn IOSurfaceGetHeight(surface: IoSurfaceRef) -> usize;
    fn IOSurfaceGetAllocSize(surface: IoSurfaceRef) -> usize;
    fn IOSurfaceIsInUse(surface: IoSurfaceRef) -> u8;
}

/// Surfaces this process holds a handle to, for leak checks.
static LIVE: AtomicUsize = AtomicUsize::new(0);

/// One retained `IOSurfaceRef`, released when dropped. Owned by exactly one of the two states.
#[derive(Debug)]
struct Owned {
    raw: NonNull<c_void>,
    #[cfg(feature = "metal")]
    texture: Option<pixelflow_codegen::metal::Surface>,
}

impl Owned {
    fn raw(&self) -> IoSurfaceRef {
        self.raw.as_ptr()
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: `self.raw` is a +1 reference from `IOSurfaceCreate`, released exactly once here.
        unsafe { CFRelease(self.raw()) };
        LIVE.fetch_sub(1, Ordering::SeqCst);
    }
}

/// An `IOSurface` locked for the CPU: macOS's `PlatformMemory`.
///
/// Derefs to `pitch × height` pixels over the surface's base address, where
/// `pitch = bytesPerRow / 4` is the surface's own, not the frame width.
#[derive(Debug)]
pub struct IoSurfaceMemory {
    surface: Owned,
    /// The base address, valid while locked: this type exists only while it is.
    base: NonNull<PlatformPixel>,
    /// `pitch × height` pixels.
    len: usize,
}

// SAFETY: an `IOSurfaceRef` is a Core Foundation object whose retain/release are atomic and
// whose IOSurface calls may be made from any thread; nothing here is tied to the thread that
// created it. `base` is ordinary process memory mapped for as long as the surface is locked, and
// it is locked for this value's whole life (it is unlocked only by `unlock`, which consumes it).
// The Metal path consumes the locked value before GPU access and relocks after completion.
unsafe impl Send for IoSurfaceMemory {}

impl IoSurfaceMemory {
    /// A new `width × height` surface in `PlatformPixel`'s format, locked, tagged with
    /// `color_space` so the window server converts its values for the display.
    ///
    /// Returns the memory and its pitch in pixels.
    ///
    /// # Panics
    ///
    /// Panics if IOKit refuses the surface, or returns one of a different shape, or with rows
    /// that are not a whole number of pixels: a platform that cannot make a frame for a window
    /// it reported cannot show it.
    #[must_use]
    pub fn new(width: u32, height: u32, color_space: ColorSpace) -> (Self, u32) {
        let surface = create(width, height);
        tag(&surface, color_space);
        let raw = surface.raw();
        // SAFETY: `raw` is a live surface we own.
        let (bytes_per_row, alloc_size, got_width, got_height) = unsafe {
            (
                IOSurfaceGetBytesPerRow(raw),
                IOSurfaceGetAllocSize(raw),
                IOSurfaceGetWidth(raw),
                IOSurfaceGetHeight(raw),
            )
        };
        assert_eq!(
            (got_width, got_height),
            (width as usize, height as usize),
            "IOSurfaceCreate made a {got_width}x{got_height} surface for {width}x{height}"
        );
        assert_eq!(
            bytes_per_row % BYTES_PER_PIXEL,
            0,
            "an IOSurface row of {bytes_per_row} bytes is not a whole number of pixels"
        );
        let pitch = bytes_per_row / BYTES_PER_PIXEL;
        let len = pitch * height as usize;
        assert!(
            alloc_size >= len * BYTES_PER_PIXEL,
            "an IOSurface of {alloc_size} bytes cannot hold {height} rows of {bytes_per_row}"
        );
        let pitch = u32::try_from(pitch).expect("an IOSurface pitch past u32 pixels");
        (Unlocked { surface, len }.lock(), pitch)
    }

    /// Render into the frame's own storage, returning CPU access after GPU completion.
    /// The texture follows the surface through presentation and reuse.
    #[cfg(feature = "metal")]
    pub fn render_metal(
        self,
        program: &mut pixelflow_codegen::metal::Program<pixelflow_codegen::metal::Surface>,
    ) -> Result<(Self, pixelflow_codegen::metal::Timings), Box<dyn std::error::Error>> {
        let mut target = self.unlock();
        let raw = target.surface.raw;
        let view = match &mut target.surface.texture {
            Some(view) => view,
            slot => {
                // SAFETY: we own the displaced surface exclusively, unlocked
                // until render completes, and retain the view with its owner.
                slot.insert(unsafe { pixelflow_codegen::metal::Surface::new(raw)? })
            }
        };
        let timing = program.render(view)?;
        Ok((target.lock(), timing))
    }

    /// Hand the surface to the window server: unlock it. The result cannot be written.
    ///
    /// # Panics
    ///
    /// Panics if `IOSurfaceUnlock` fails, which means the lock this type stands for was not held.
    #[must_use]
    pub fn unlock(self) -> Unlocked {
        let Self { surface, len, .. } = self;
        // SAFETY: the surface is live and, by this type, locked read-write.
        let status =
            unsafe { IOSurfaceUnlock(surface.raw(), LOCK_READ_WRITE, std::ptr::null_mut()) };
        assert_eq!(
            status, IO_RETURN_SUCCESS,
            "IOSurfaceUnlock failed ({status:#x}) on a surface this process had locked"
        );
        Unlocked { surface, len }
    }

    /// The `IOSurfaceRef`, still owned by `self`: for the FFI that inspects it (a test forcing
    /// it in use, or comparing base addresses), never to retain or release.
    #[must_use]
    pub fn as_io_surface(&self) -> *mut c_void {
        self.surface.raw()
    }

    /// Surfaces this process holds a handle to right now, in either state. A count that grows
    /// across resizes is a leak.
    #[must_use]
    pub fn live() -> usize {
        LIVE.load(Ordering::SeqCst)
    }
}

#[cfg(not(feature = "metal"))]
impl RenderTarget<PlatformPixel> for IoSurfaceMemory {}

#[cfg(feature = "metal")]
impl RenderTarget<PlatformPixel> for IoSurfaceMemory {
    const DEVICE: Option<fn(&Scene) -> bool> = Some(|scene| matches!(scene, Scene::Metal(_)));

    fn render_scene(
        mut frame: crate::platform::PlatformFrame,
        scene: &Scene,
    ) -> crate::platform::PlatformFrame {
        if let Scene::Metal(submission) = scene {
            (frame.data, _) = frame
                .data
                .render_metal(&mut submission.program())
                .expect("render Metal scene into IOSurface");
            return frame;
        }
        scene.render(&mut frame);
        frame
    }
}

impl Deref for IoSurfaceMemory {
    type Target = [PlatformPixel];

    fn deref(&self) -> &[PlatformPixel] {
        // SAFETY: `base` is the locked surface's base address, valid for `len` pixels
        // (`pitch × height ≤ allocSize`, checked at creation) while the lock is held, which it is
        // for as long as this value exists. `PlatformPixel` is a `u32` wrapper, and IOSurface
        // rows are at least 4-byte aligned.
        unsafe { std::slice::from_raw_parts(self.base.as_ptr(), self.len) }
    }
}

impl DerefMut for IoSurfaceMemory {
    fn deref_mut(&mut self) -> &mut [PlatformPixel] {
        // SAFETY: as `deref`; `&mut self` makes the borrow exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.base.as_ptr(), self.len) }
    }
}

/// An `IOSurface` the window server may be reading. It has no pixels to offer: the only things
/// to do with it are show it, ask whether it is still in use, and [`lock`](Self::lock) it back.
#[derive(Debug)]
pub struct Unlocked {
    surface: Owned,
    len: usize,
}

impl Unlocked {
    /// Take the surface back for the CPU.
    ///
    /// # Panics
    ///
    /// Panics if `IOSurfaceLock` fails or the locked surface has no base address.
    #[must_use]
    pub fn lock(self) -> IoSurfaceMemory {
        let Self { surface, len } = self;
        let raw = surface.raw();
        // SAFETY: `raw` is live and, by this type, not locked by us.
        let status = unsafe { IOSurfaceLock(raw, LOCK_READ_WRITE, std::ptr::null_mut()) };
        assert_eq!(
            status, IO_RETURN_SUCCESS,
            "IOSurfaceLock failed ({status:#x})"
        );
        // SAFETY: locked just above.
        let base = unsafe { IOSurfaceGetBaseAddress(raw) }.cast::<PlatformPixel>();
        let base = NonNull::new(base).expect("a locked IOSurface has no base address");
        IoSurfaceMemory { surface, base, len }
    }

    /// Whether the window server still reads this surface. Meaningful only once it has been
    /// displaced: a surface just shown can read "not in use" before the server marks it.
    #[must_use]
    pub fn is_in_use(&self) -> bool {
        // SAFETY: the surface is live.
        unsafe { IOSurfaceIsInUse(self.surface.raw()) != 0 }
    }

    /// The surface as the `id` a layer's `setContents:` takes. Borrowed: the layer retains it.
    #[must_use]
    pub fn as_contents(&self) -> Id {
        self.surface.raw()
    }
}

/// The Core Graphics name of the color space a `ColorSpace` means.
fn color_space_name(color_space: ColorSpace) -> CfStringRef {
    // SAFETY: reading an immutable framework constant.
    match color_space {
        ColorSpace::Srgb => unsafe { kCGColorSpaceSRGB },
    }
}

/// Tag `surface` with `color_space`, as the property list of the named `CGColorSpace` — the form
/// the window server reads from `kIOSurfaceColorSpace`.
///
/// # Panics
///
/// Panics if the color space cannot be made or the tag does not read back: an untagged surface
/// would be shown unconverted, plausible and wrong.
fn tag(surface: &Owned, color_space: ColorSpace) {
    // SAFETY: Core Graphics and IOSurface calls on live objects; everything created here is
    // released here, and the surface retains what it stores.
    unsafe {
        let space = CGColorSpaceCreateWithName(color_space_name(color_space));
        assert!(!space.is_null(), "no CGColorSpace for {color_space:?}");
        let list = CGColorSpaceCopyPropertyList(space);
        CGColorSpaceRelease(space);
        assert!(
            !list.is_null(),
            "{color_space:?} has no property list to tag a surface with"
        );
        IOSurfaceSetValue(surface.raw(), kIOSurfaceColorSpace, list);
        let stored = IOSurfaceCopyValue(surface.raw(), kIOSurfaceColorSpace);
        let took = !stored.is_null() && CFEqual(stored, list) != 0;
        if !stored.is_null() {
            CFRelease(stored);
        }
        CFRelease(list);
        assert!(
            took,
            "IOSurfaceSetValue did not tag the surface {color_space:?}"
        );
    }
}

/// `IOSurfaceCreate` with width, height, `PlatformPixel`'s size and format; no row size, so
/// IOKit picks its own alignment and the caller reads it back.
fn create(width: u32, height: u32) -> Owned {
    let values: [i64; 4] = [
        i64::from(width),
        i64::from(height),
        BYTES_PER_PIXEL as i64,
        i64::from(pixel_format()),
    ];
    // SAFETY: plain Core Foundation construction; every object created here is released here
    // except the surface, whose +1 is moved into `Owned`.
    unsafe {
        let keys: [CfTypeRef; 4] = [
            kIOSurfaceWidth,
            kIOSurfaceHeight,
            kIOSurfaceBytesPerElement,
            kIOSurfacePixelFormat,
        ];
        let numbers: [CfTypeRef; 4] = values.map(|value| {
            let number = CFNumberCreate(
                std::ptr::null(),
                CF_NUMBER_SINT64,
                std::ptr::from_ref(&value).cast(),
            );
            assert!(!number.is_null(), "CFNumberCreate failed for {value}");
            number
        });
        let properties = CFDictionaryCreate(
            std::ptr::null(),
            keys.as_ptr(),
            numbers.as_ptr(),
            keys.len() as CfIndex,
            &raw const kCFTypeDictionaryKeyCallBacks,
            &raw const kCFTypeDictionaryValueCallBacks,
        );
        assert!(!properties.is_null(), "CFDictionaryCreate failed");
        let surface = IOSurfaceCreate(properties);
        CFRelease(properties);
        for number in numbers {
            CFRelease(number);
        }
        let surface = NonNull::new(surface)
            .unwrap_or_else(|| panic!("IOSurfaceCreate refused a {width}x{height} surface"));
        LIVE.fetch_add(1, Ordering::SeqCst);
        Owned {
            raw: surface,
            #[cfg(feature = "metal")]
            texture: None,
        }
    }
}

impl crate::testing::TestMemory for IoSurfaceMemory {
    fn with_extent(width: u32, height: u32) -> (Self, u32) {
        Self::new(width, height, ColorSpace::Srgb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platform::PlatformFrame;
    use pixelflow_core::Kernel;
    use pixelflow_graphics::render::Frame;
    use pixelflow_graphics::render::scene::{Scene, compile_platform_packed};
    use pixelflow_graphics::scene3d::Rgba;

    /// A frame over a fresh surface, as `MetalOps::allocate` makes one.
    fn surface_frame(width: u32, height: u32) -> PlatformFrame {
        let (memory, pitch) = IoSurfaceMemory::new(width, height, ColorSpace::Srgb);
        PlatformFrame::from_memory(memory, width, height, pitch)
    }

    /// Every pixel a different colour: red ramps along x, green along y.
    fn ramp(width: u32, height: u32) -> Scene {
        let red = Kernel::x().mul(&Kernel::constant(1.0 / width as f32));
        let green = Kernel::y().mul(&Kernel::constant(1.0 / height as f32));
        let color = Rgba::from([red, green, Kernel::constant(0.5), Kernel::constant(1.0)]);
        Scene::Packed(compile_platform_packed(&color, [width, height]).frame())
    }

    #[test]
    fn it_should_lend_the_surfaces_own_memory_as_the_frames_pixels() {
        let frame = surface_frame(37, 11);
        // SAFETY: the surface is live and locked (it is an `IoSurfaceMemory`).
        let base = unsafe { IOSurfaceGetBaseAddress(frame.data.as_io_surface()) };
        assert_eq!(frame.data.as_ptr().cast::<c_void>(), base.cast_const());
        assert!(frame.pitch() >= frame.width);
        assert_eq!(
            frame.bytes_per_row(),
            // SAFETY: as above.
            unsafe { IOSurfaceGetBytesPerRow(frame.data.as_io_surface()) }
        );
    }

    #[test]
    fn it_should_collapse_into_the_surface_the_same_bytes_as_into_a_heap_frame_of_its_pitch() {
        // An odd width, so the surface's row alignment makes pitch > width.
        let (width, height) = (61, 23);
        let scene = ramp(width, height);
        let mut surface = surface_frame(width, height);
        assert!(
            surface.pitch() > surface.width,
            "the test wants a pitched surface"
        );
        let mut heap = Frame::<PlatformPixel>::from_memory(
            vec![PlatformPixel::default(); surface.pitch() * height as usize],
            width,
            height,
            surface.pitch() as u32,
        );
        scene.render(&mut surface);
        scene.render(&mut heap);

        let pitch = surface.pitch();
        let word = |frame: &[PlatformPixel], x: usize, y: usize| frame[y * pitch + x].0;
        for y in 0..height as usize {
            for x in 0..width as usize {
                assert_eq!(
                    word(&surface.data, x, y),
                    word(&heap.data, x, y),
                    "pixel ({x}, {y})"
                );
            }
        }
        // Channels read back through the pixel's own byte order.
        let shifts = PlatformPixel::packed_shifts().expect("the platform pixel is packed");
        let rgba = |w: u32| shifts.map(|shift| (w >> shift) as u8);
        let [r, g, b, a] = rgba(word(&surface.data, width as usize - 1, height as usize - 1));
        assert_eq!((b, a), (127, 255), "blue is 0.5 and alpha opaque: {b} {a}");
        assert!(
            r > 240 && g > 240,
            "the far corner is red and green: {r} {g}"
        );
        let [r0, g0, _, _] = rgba(word(&surface.data, 0, 0));
        assert!(r0 < 16 && g0 < 16, "the near corner has neither: {r0} {g0}");
    }

    #[test]
    fn it_should_tag_a_new_surface_with_the_srgb_color_space() {
        let frame = surface_frame(4, 4);
        // SAFETY: reading a property of a live surface and comparing it with a fresh list.
        unsafe {
            let stored = IOSurfaceCopyValue(frame.data.as_io_surface(), kIOSurfaceColorSpace);
            assert!(!stored.is_null(), "the surface carries no color space");
            let space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
            let srgb = CGColorSpaceCopyPropertyList(space);
            CGColorSpaceRelease(space);
            assert_ne!(
                CFEqual(stored, srgb),
                0,
                "the surface's color space is not sRGB"
            );
            CFRelease(srgb);
            CFRelease(stored);
        }
    }

    #[test]
    fn it_should_survive_an_unlock_and_relock_with_its_pixels() {
        let mut frame = surface_frame(8, 2);
        frame.data[3] = PlatformPixel::new(1, 2, 3, 4);
        let (width, height, pitch) = (
            frame.width as u32,
            frame.height as u32,
            frame.pitch() as u32,
        );
        let shown = frame.data.unlock();
        let back = PlatformFrame::from_memory(shown.lock(), width, height, pitch);
        assert_eq!(back.data[3], PlatformPixel::new(1, 2, 3, 4));
    }
}

#[cfg(all(test, feature = "metal"))]
use pixelflow_graphics::render::psychedelic;

#[cfg(all(test, feature = "metal"))]
mod metal_tests {
    use super::*;
    use pixelflow_core::Uniform;
    use pixelflow_graphics::{render::packed::compile_surface, scene3d::Rgba};
    use std::time::Instant;

    #[test]
    fn shared_surface_matches_cpu() -> Result<(), Box<dyn std::error::Error>> {
        use pixelflow_graphics::render::{Frame, scene::compile_platform_packed};
        let extent = [37, 11];
        let time = Uniform::new(1.25);
        let color = Rgba::from(psychedelic::channels(37, 11, time));
        let mut program = compile_surface(&color, extent)?;
        let (mut memory, pitch) = IoSurfaceMemory::new(37, 11, ColorSpace::Srgb);
        let raw = memory.as_io_surface();
        let cpu = compile_platform_packed(&color, extent);
        let mut frame = Frame::<PlatformPixel>::new(37, 11);
        pixelflow_graphics::render::scene::Scene::Packed(cpu.frame_with(&cpu.block()))
            .render(&mut frame);
        for _ in 0..2 {
            (memory, _) = memory.render_metal(&mut program)?;
            assert_eq!(raw, memory.as_io_surface());
            let (rows, tail) = frame.as_slice().as_chunks::<37>();
            assert!(tail.is_empty());
            assert_eq!(rows.len(), 11);
            assert!(pitch >= 37);
            assert!(memory.len() >= rows.len() * pitch as usize);
            for (actual, expected) in memory.chunks_exact(pitch as usize).zip(rows) {
                for (a, b) in actual.iter().zip(expected) {
                    assert!(
                        a.0.to_le_bytes()
                            .into_iter()
                            .zip(b.0.to_le_bytes())
                            .all(|(x, y)| x.abs_diff(y) <= 1)
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "release benchmark on a physical Metal device"]
    fn surface_latency() -> Result<(), Box<dyn std::error::Error>> {
        let time = Uniform::new(0.);
        let color = Rgba::from(psychedelic::channels(1920, 1080, time));
        let start = Instant::now();
        let mut program = compile_surface(&color, [1920, 1080])?;
        eprintln!("compile {:?}", start.elapsed());
        let mut frames: std::collections::VecDeque<_> = (0..3)
            .map(|_| IoSurfaceMemory::new(1920, 1080, ColorSpace::Srgb).0)
            .collect();
        let mut wall = Vec::new();
        let mut gpu = Vec::new();
        for i in 0..140 {
            program.set(time, i as f32 / 60.)?;
            let frame = frames.pop_front().expect("three frames");
            let start = Instant::now();
            let (frame, timing) = frame.render_metal(&mut program)?;
            let elapsed = start.elapsed();
            if i >= 20 {
                wall.push(elapsed);
                gpu.push(timing.execution);
            }
            frames.push_back(frame);
        }
        wall.sort_unstable();
        gpu.sort_unstable();
        eprintln!(
            "surface gpu {:?} wall {:?} p95 {:?}",
            gpu[60], wall[60], wall[113]
        );
        Ok(())
    }
}
