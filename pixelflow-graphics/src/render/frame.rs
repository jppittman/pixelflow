//! The frame: a table of pixels over a lattice, stored in some memory.
//!
//! A frame is a discrete kernel (DENOTATION §5–6): `index(frame)(x, y) =
//! memory[y · pitch + x]` for `x < width`, `y < height`. Where the table lives
//! — a heap `Vec`, or memory a platform's compositor reads directly — is the
//! `M` parameter and is not part of the meaning. Rows are `pitch ≥ width`
//! elements apart; the `pitch - width` elements after each row are padding,
//! never written by a collapse and never read as a pixel
//! (`docs/runtime/2026-12-11-zero-copy-presentation.md` §2).

use super::color::Pixel;
use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};

/// A `width × height` table of pixels whose rows are `pitch` elements apart
/// in `M`.
///
/// `M` defaults to `Vec<P>`, the heap frame every caller that does not care
/// where its pixels live gets from [`Frame::new`], with `pitch == width`. A
/// platform that can lend memory its compositor reads names its own `M` and
/// builds frames with [`Frame::from_memory`].
#[derive(Clone, Debug)]
pub struct Frame<P: Pixel, M = Vec<P>> {
    /// Width in pixels
    pub width: usize,
    /// Height in pixels
    pub height: usize,
    /// Distance between rows, in elements. Private so it cannot drift from
    /// the memory it was checked against at construction.
    pitch: usize,
    /// The table's storage: `height` rows, `pitch` elements apart. Only the
    /// first `pitch * height` elements belong to the frame.
    pub data: M,
    /// `M` holds the pixels; this names their type for an `M` that is not
    /// itself generic over it.
    _pixel: PhantomData<P>,
}

impl<P: Pixel> Frame<P> {
    /// A heap frame filled with the default pixel (typically
    /// black/transparent), with `pitch == width`.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        let size = (width as usize) * (height as usize);
        Self::from_data(vec![P::default(); size], width, height)
    }

    /// A heap frame over existing, densely packed pixel data
    /// (`pitch == width`).
    ///
    /// # Panics
    /// Panics if data length doesn't match width * height.
    #[must_use]
    pub fn from_data(data: Vec<P>, width: u32, height: u32) -> Self {
        assert_eq!(
            data.len(),
            (width as usize) * (height as usize),
            "Frame::from_data: {}x{} pixels need exactly {} elements",
            width,
            height,
            (width as usize) * (height as usize)
        );
        Self {
            data,
            width: width as usize,
            height: height as usize,
            pitch: width as usize,
            _pixel: PhantomData,
        }
    }
}

impl<P: Pixel, M: Deref<Target = [P]>> Frame<P, M> {
    /// A frame over `memory`, whose rows are `pitch` elements apart.
    ///
    /// The memory must hold every row whole, padding included:
    /// `memory.len() >= pitch * height`. That is the size every platform
    /// allocates (an X11 image is `bytes_per_line × height`, an `IOSurface`
    /// is `bytesPerRow × height` or more), and requiring it keeps every row
    /// the same length, so the frame can be walked in whole rows. Anything
    /// past `pitch * height` is not the frame's.
    ///
    /// # Panics
    ///
    /// Panics if `pitch < width` (rows would overlap) or if `memory` is
    /// shorter than `pitch * height`.
    #[must_use]
    pub fn from_memory(memory: M, width: u32, height: u32, pitch: u32) -> Self {
        let (width, height, pitch) = (width as usize, height as usize, pitch as usize);
        assert!(
            pitch >= width,
            "Frame::from_memory: pitch {pitch} is narrower than a {width}-pixel row"
        );
        let needed = pitch
            .checked_mul(height)
            .expect("Frame::from_memory: pitch * height overflows usize");
        assert!(
            memory.len() >= needed,
            "Frame::from_memory: {height} rows {pitch} apart need {needed} elements, \
             the memory holds {}",
            memory.len()
        );
        Self {
            width,
            height,
            pitch,
            data: memory,
            _pixel: PhantomData,
        }
    }

    /// Distance between rows, in pixels. At least [`width`](Self::width).
    #[must_use]
    pub fn pitch(&self) -> usize {
        self.pitch
    }

    /// Distance between rows, in bytes — the `bytes_per_line` /
    /// `bytesPerRow` a platform API asks for alongside [`as_bytes`](Self::as_bytes).
    #[must_use]
    pub fn bytes_per_row(&self) -> usize {
        self.pitch * std::mem::size_of::<P>()
    }

    /// The frame's storage: `height` rows `pitch` elements apart, the padding
    /// after each row included.
    fn storage(&self) -> &[P] {
        &self.data[..self.pitch * self.height]
    }

    /// Convert to a densely packed heap frame of a different pixel format.
    ///
    /// Reads each row's `width` pixels and skips the padding, so the result
    /// indexes the same as `self` whatever its pitch.
    pub fn convert<D: Pixel + From<P>>(&self) -> Frame<D> {
        let data: Vec<D> = self
            .storage()
            .chunks(self.pitch.max(1))
            .flat_map(|row| row[..self.width].iter().map(|&p| D::from(p)))
            .collect();
        Frame::from_data(data, self.width as u32, self.height as u32)
    }

    /// The frame's storage as raw bytes, for platform APIs: `height` rows of
    /// [`bytes_per_row`](Self::bytes_per_row) bytes, padding included.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        let storage = self.storage();
        // SAFETY: `P: Pixel` is plain old data (`Copy`, no padding in the
        // formats this crate defines), and the byte slice covers exactly the
        // pixel slice's memory, borrowed for the same lifetime.
        unsafe {
            std::slice::from_raw_parts(
                storage.as_ptr() as *const u8,
                std::mem::size_of_val(storage),
            )
        }
    }

    /// This frame's storage as the packed `u32` words its pixels are:
    /// `height` rows `pitch` words apart, padding included.
    ///
    /// # Panics
    ///
    /// Panics unless `P` has `u32`'s layout — `Rgba8` and `Bgra8` are
    /// `#[repr(transparent)]` wrappers of one. Both size and alignment are
    /// checked: a `P` of four `u8`s would be the right size and the wrong
    /// alignment, and the cast below assumes both.
    #[must_use]
    pub fn as_u32_slice(&self) -> &[u32] {
        assert_u32_layout::<P>();
        let storage = self.storage();
        // SAFETY: `P` has `u32`'s size and alignment (asserted above), and
        // the word slice covers exactly the pixel slice's memory.
        unsafe { std::slice::from_raw_parts(storage.as_ptr() as *const u32, storage.len()) }
    }

    /// The pixels as one dense `width * height` slice.
    ///
    /// # Panics
    ///
    /// Panics if the frame is pitched (`pitch > width`): its pixels are not
    /// contiguous, and a slice that included the padding would index wrong
    /// from the second row on.
    #[must_use]
    pub fn as_slice(&self) -> &[P] {
        self.assert_dense("as_slice");
        self.storage()
    }

    /// # Panics
    ///
    /// Panics unless rows are packed back to back.
    fn assert_dense(&self, what: &str) {
        assert_eq!(
            self.pitch, self.width,
            "Frame::{what}: a frame with pitch {} > width {} has padding between \
             rows; index it as data[y * pitch + x]",
            self.pitch, self.width
        );
    }
}

impl<P: Pixel, M: DerefMut<Target = [P]>> Frame<P, M> {
    /// [`storage`](Self::storage), mutably.
    fn storage_mut(&mut self) -> &mut [P] {
        let len = self.pitch * self.height;
        &mut self.data[..len]
    }

    /// [`Frame::as_bytes`], mutably.
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        let storage = self.storage_mut();
        // SAFETY: as for `as_bytes`, with the unique borrow carried through.
        unsafe {
            std::slice::from_raw_parts_mut(
                storage.as_mut_ptr() as *mut u8,
                std::mem::size_of_val(storage),
            )
        }
    }

    /// [`Frame::as_u32_slice`], mutably — how a renderer that produces packed
    /// words writes them straight into the frame, `pitch` words per row.
    ///
    /// # Panics
    ///
    /// Panics unless `P` has `u32`'s layout.
    pub fn as_u32_slice_mut(&mut self) -> &mut [u32] {
        assert_u32_layout::<P>();
        let storage = self.storage_mut();
        // SAFETY: as for `as_u32_slice`, with the unique borrow carried through.
        unsafe { std::slice::from_raw_parts_mut(storage.as_mut_ptr() as *mut u32, storage.len()) }
    }

    /// [`Frame::as_slice`], mutably.
    ///
    /// # Panics
    ///
    /// Panics if the frame is pitched (`pitch > width`).
    pub fn as_slice_mut(&mut self) -> &mut [P] {
        self.assert_dense("as_slice_mut");
        self.storage_mut()
    }
}

/// # Panics
///
/// Panics unless `P` has `u32`'s size and alignment.
fn assert_u32_layout<P>() {
    assert_eq!(
        (std::mem::size_of::<P>(), std::mem::align_of::<P>()),
        (std::mem::size_of::<u32>(), std::mem::align_of::<u32>()),
        "{} is not laid out as a packed u32 word",
        std::any::type_name::<P>()
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::color::Rgba8;

    /// A 3×2 frame whose rows are 5 apart, padding filled with a sentinel.
    fn pitched() -> Frame<Rgba8> {
        let mut memory = vec![Rgba8(0xDEAD_BEEF); 5 * 2];
        for y in 0..2 {
            for x in 0..3 {
                memory[y * 5 + x] = Rgba8((y * 3 + x) as u32);
            }
        }
        Frame::from_memory(memory, 3, 2, 5)
    }

    #[test]
    #[should_panic(expected = "narrower than")]
    fn a_pitch_narrower_than_a_row_is_refused() {
        let _frame = Frame::<Rgba8>::from_memory(vec![Rgba8::default(); 16], 4, 4, 3);
    }

    #[test]
    #[should_panic(expected = "need 10 elements")]
    fn memory_shorter_than_every_row_at_its_pitch_is_refused() {
        let _frame = Frame::<Rgba8>::from_memory(vec![Rgba8::default(); 9], 3, 2, 5);
    }

    #[test]
    fn converting_a_pitched_frame_drops_the_padding_and_keeps_the_pixels() {
        let dense: Frame<Rgba8> = pitched().convert();
        assert_eq!(dense.pitch(), 3);
        assert_eq!(
            dense.as_slice().iter().map(|p| p.0).collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4, 5]
        );
    }

    #[test]
    fn the_bytes_of_a_pitched_frame_are_its_rows_at_their_pitch() {
        let frame = pitched();
        assert_eq!(frame.bytes_per_row(), 20);
        assert_eq!(frame.as_bytes().len(), 2 * 20);
    }

    #[test]
    #[should_panic(expected = "has padding between rows")]
    fn a_pitched_frame_is_not_one_dense_slice() {
        let frame = pitched();
        let _pixels = frame.as_slice();
    }
}
