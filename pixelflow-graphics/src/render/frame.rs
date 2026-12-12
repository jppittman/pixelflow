// pixelflow-render/src/frame.rs
//! Framebuffer type for rendered output.
//!
//! Frame is both a target (write into via execute) AND a Surface (read from).
//! This enables Frame-to-Frame compositing operations.

use std::any::Any;
use std::fmt;
use std::ops::{Deref, DerefMut};

use super::color::Pixel;

/// Platform-owned or external backing storage for a [`Frame`].
///
/// Implementations own a contiguous pixel allocation (such as a Linux MIT-SHM
/// segment or a macOS shared `MTLBuffer`) and release their OS resources on
/// [`Drop`]. Must be [`Send`] so a frame can move between the display actor
/// and the renderer actor without copying pixels.
pub trait FrameStorage<P: Pixel>: Send + fmt::Debug + 'static {
    /// Immutable view of the backing pixels.
    fn as_slice(&self) -> &[P];

    /// Mutable view of the backing pixels.
    fn as_slice_mut(&mut self) -> &mut [P];

    /// Type-erased reference for platform backends to recover native handles.
    fn as_any(&self) -> &dyn Any;

    /// Mutable type-erased reference for platform backends.
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Backing pixel storage for a [`Frame`].
///
/// Heap frames store a `Vec<P>` directly with no boxing or dynamic dispatch.
/// Platform swapchain frames wrap a [`FrameStorage`] implementation so the
/// rasterizer writes straight into OS-owned memory.
pub enum PixelBuffer<P: Pixel> {
    /// Standard heap-allocated pixel buffer.
    Heap(Vec<P>),
    /// Platform-owned native pixel buffer (e.g., X11 MIT-SHM or Metal `MTLBuffer`).
    External(Box<dyn FrameStorage<P>>),
}

impl<P: Pixel> PixelBuffer<P> {
    /// Immutable view of the pixels.
    #[must_use]
    #[inline]
    pub fn as_slice(&self) -> &[P] {
        match self {
            Self::Heap(v) => v.as_slice(),
            Self::External(s) => s.as_slice(),
        }
    }

    /// Mutable view of the pixels.
    #[inline]
    pub fn as_slice_mut(&mut self) -> &mut [P] {
        match self {
            Self::Heap(v) => v.as_mut_slice(),
            Self::External(s) => s.as_slice_mut(),
        }
    }

    /// Downcast an [`External`](Self::External) backing store to its concrete type.
    #[must_use]
    pub fn downcast_ref<T: 'static>(&self) -> Option<&T> {
        match self {
            Self::Heap(_) => None,
            Self::External(s) => s.as_any().downcast_ref::<T>(),
        }
    }

    /// Mutably downcast an [`External`](Self::External) backing store to its concrete type.
    pub fn downcast_mut<T: 'static>(&mut self) -> Option<&mut T> {
        match self {
            Self::Heap(_) => None,
            Self::External(s) => s.as_any_mut().downcast_mut::<T>(),
        }
    }

    /// Returns `true` if this buffer is backed by external/platform-owned storage.
    #[must_use]
    pub fn is_external(&self) -> bool {
        matches!(self, Self::External(_))
    }
}

impl<P: Pixel> Deref for PixelBuffer<P> {
    type Target = [P];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<P: Pixel> DerefMut for PixelBuffer<P> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_slice_mut()
    }
}

impl<P: Pixel> Clone for PixelBuffer<P> {
    fn clone(&self) -> Self {
        Self::Heap(self.as_slice().to_vec())
    }
}

impl<P: Pixel> fmt::Debug for PixelBuffer<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Heap(v) => f
                .debug_struct("PixelBuffer::Heap")
                .field("len", &v.len())
                .finish(),
            Self::External(s) => f.debug_tuple("PixelBuffer::External").field(s).finish(),
        }
    }
}

impl<P: Pixel + PartialEq> PartialEq for PixelBuffer<P> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<P: Pixel + Eq> Eq for PixelBuffer<P> {}

impl<'a, P: Pixel> IntoIterator for &'a PixelBuffer<P> {
    type Item = &'a P;
    type IntoIter = std::slice::Iter<'a, P>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a, P: Pixel> IntoIterator for &'a mut PixelBuffer<P> {
    type Item = &'a mut P;
    type IntoIter = std::slice::IterMut<'a, P>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice_mut().iter_mut()
    }
}

impl<P: Pixel> From<Vec<P>> for PixelBuffer<P> {
    fn from(vec: Vec<P>) -> Self {
        Self::Heap(vec)
    }
}

impl<P: Pixel> FromIterator<P> for PixelBuffer<P> {
    fn from_iter<I: IntoIterator<Item = P>>(iter: I) -> Self {
        Self::Heap(iter.into_iter().collect())
    }
}

impl<P: Pixel> Default for PixelBuffer<P> {
    fn default() -> Self {
        Self::Heap(Vec::new())
    }
}

/// A framebuffer of pixels in a specific format.
///
/// Frames are the result of `materialize` operations.
#[derive(Clone, Debug)]
pub struct Frame<P: Pixel> {
    /// Width in pixels
    pub width: usize,
    /// Height in pixels
    pub height: usize,
    /// Pixel data (row-major), either heap-owned or platform-owned.
    pub data: PixelBuffer<P>,
}

impl<P: Pixel> Frame<P> {
    /// Create a new frame filled with the default pixel (typically black/transparent).
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        let size = (width as usize) * (height as usize);
        let data = PixelBuffer::Heap(vec![P::default(); size]);
        Self {
            data,
            width: width as usize,
            height: height as usize,
        }
    }

    /// Create a frame from existing pixel data.
    ///
    /// # Panics
    /// Panics if data length doesn't match width * height.
    #[must_use]
    pub fn from_data(data: Vec<P>, width: u32, height: u32) -> Self {
        assert_eq!(data.len(), (width as usize) * (height as usize));
        Self {
            data: PixelBuffer::Heap(data),
            width: width as usize,
            height: height as usize,
        }
    }

    /// Create a frame backed by platform-owned or external storage.
    ///
    /// # Panics
    /// Panics if `storage.as_slice().len()` does not match `width * height`.
    #[must_use]
    pub fn from_storage(storage: Box<dyn FrameStorage<P>>, width: u32, height: u32) -> Self {
        assert_eq!(
            storage.as_slice().len(),
            (width as usize) * (height as usize),
            "FrameStorage length must equal width * height"
        );
        Self {
            data: PixelBuffer::External(storage),
            width: width as usize,
            height: height as usize,
        }
    }

    /// Downcast the frame's external storage to a concrete platform type, if any.
    #[must_use]
    pub fn storage_ref<T: 'static>(&self) -> Option<&T> {
        self.data.downcast_ref::<T>()
    }

    /// Mutably downcast the frame's external storage to a concrete platform type, if any.
    pub fn storage_mut<T: 'static>(&mut self) -> Option<&mut T> {
        self.data.downcast_mut::<T>()
    }

    /// Convert to a different pixel format.
    pub fn convert<D: Pixel + From<P>>(self) -> Frame<D> {
        let data: Vec<D> = self.data.as_slice().iter().copied().map(D::from).collect();
        Frame {
            data: PixelBuffer::Heap(data),
            width: self.width,
            height: self.height,
        }
    }

    /// Get raw bytes (for passing to platform APIs).
    ///
    /// # Safety
    /// The returned slice aliases self.data. Don't use both simultaneously.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        let slice = self.data.as_slice();
        unsafe {
            std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice))
        }
    }

    /// Get mutable raw bytes.
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        let slice = self.data.as_slice_mut();
        unsafe {
            std::slice::from_raw_parts_mut(
                slice.as_mut_ptr() as *mut u8,
                std::mem::size_of_val(slice),
            )
        }
    }

    /// This frame's pixels as the packed `u32` words they are.
    ///
    /// # Panics
    ///
    /// Panics unless `P` has `u32`'s layout — `Rgba8` and `Bgra8` are
    /// `#[repr(transparent)]` wrappers of one. Both size and alignment are
    /// checked: a `P` of four `u8`s would be the right size and the wrong
    /// alignment, and the cast below assumes both.
    #[must_use]
    pub fn as_u32_slice(&self) -> &[u32] {
        Self::assert_u32_layout();
        let slice = self.data.as_slice();
        unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u32, slice.len()) }
    }

    /// [`Frame::as_u32_slice`], mutably — how a renderer that produces packed
    /// words writes them straight into the frame.
    ///
    /// # Panics
    ///
    /// Panics unless `P` has `u32`'s layout.
    pub fn as_u32_slice_mut(&mut self) -> &mut [u32] {
        Self::assert_u32_layout();
        let slice = self.data.as_slice_mut();
        unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr() as *mut u32, slice.len()) }
    }

    /// # Panics
    ///
    /// Panics unless `P` has `u32`'s size and alignment.
    fn assert_u32_layout() {
        assert_eq!(
            (std::mem::size_of::<P>(), std::mem::align_of::<P>(),),
            (std::mem::size_of::<u32>(), std::mem::align_of::<u32>()),
            "{} is not laid out as a packed u32 word",
            std::any::type_name::<P>()
        );
    }

    /// Get mutable pixel slice (for execute).
    pub fn as_slice_mut(&mut self) -> &mut [P] {
        self.data.as_slice_mut()
    }

    /// Get immutable pixel slice.
    #[must_use]
    pub fn as_slice(&self) -> &[P] {
        self.data.as_slice()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::color::{Bgra8, Rgba8};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[derive(Debug)]
    struct TrackedStorage<P: Pixel> {
        pixels: Vec<P>,
        tag: u64,
        drops: Arc<AtomicUsize>,
    }

    impl<P: Pixel> Drop for TrackedStorage<P> {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl<P: Pixel + 'static> FrameStorage<P> for TrackedStorage<P> {
        fn as_slice(&self) -> &[P] {
            &self.pixels
        }

        fn as_slice_mut(&mut self) -> &mut [P] {
            &mut self.pixels
        }

        fn as_any(&self) -> &dyn Any {
            self
        }

        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    #[test]
    fn external_storage_exposes_slices_u32_bytes_and_drops_cleanly() {
        let drops = Arc::new(AtomicUsize::new(0));
        let storage = TrackedStorage {
            pixels: vec![Bgra8::default(); 16],
            tag: 0xDEAD_BEEF,
            drops: Arc::clone(&drops),
        };
        let mut frame = Frame::from_storage(Box::new(storage), 4, 4);

        assert!(frame.data.is_external());
        assert_eq!(frame.as_slice().len(), 16);
        assert_eq!(frame.as_bytes().len(), 64);

        // Write via as_u32_slice_mut and verify via as_slice and as_bytes
        frame.as_u32_slice_mut()[0] = 0x1122_3344;
        assert_eq!(frame.as_u32_slice()[0], 0x1122_3344);
        assert_eq!(frame.as_slice()[0].0, 0x1122_3344);
        assert_eq!(frame.as_bytes()[..4], 0x1122_3344u32.to_ne_bytes());

        // Downcast recovers the concrete platform storage
        let recovered = frame
            .storage_ref::<TrackedStorage<Bgra8>>()
            .expect("should downcast to TrackedStorage");
        assert_eq!(recovered.tag, 0xDEAD_BEEF);

        // Cloning an external frame produces an independent heap copy
        let cloned = frame.clone();
        assert!(!cloned.data.is_external());
        assert_eq!(cloned.data, frame.data);

        // Frame is Send across threads and drops storage exactly once
        let handle = std::thread::spawn(move || {
            assert_eq!(frame.as_u32_slice()[0], 0x1122_3344);
            drop(frame);
        });
        handle.join().unwrap();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn heap_frame_retains_identical_semantics() {
        let mut frame = Frame::<Rgba8>::new(2, 2);
        assert!(!frame.data.is_external());
        assert!(frame.storage_ref::<TrackedStorage<Rgba8>>().is_none());
        frame.as_u32_slice_mut().fill(0xAABB_CCDD);
        assert_eq!(frame.as_u32_slice(), &[0xAABB_CCDD; 4]);
        let bgra: Frame<Bgra8> = frame.convert();
        assert_eq!(bgra.width, 2);
        assert_eq!(bgra.height, 2);
    }
}
