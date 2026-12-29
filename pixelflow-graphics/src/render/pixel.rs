// pixelflow-graphics/src/render/pixel.rs
//! Pixel format trait for generic color operations.

use core::fmt::Debug;

/// Trait for pixel types that can be used in surfaces and frames.
///
/// Pixels must be POD-like (Copy + 'static) and convertible to/from u32.
/// This trait assumes the underlying storage is effectively an array of u32s.
pub trait Pixel: Copy + Default + Debug + PartialEq + 'static + Send + Sync {
    /// Create from raw u32 value.
    fn from_u32(v: u32) -> Self;

    /// Convert to raw u32 value.
    fn to_u32(self) -> u32;

    /// Create from normalized RGBA components [0, 1].
    fn from_rgba(r: f32, g: f32, b: f32, a: f32) -> Self;

    /// Bit position of each `(r, g, b, a)` channel in this format's packed
    /// `u32`, or `None` for formats that are not a packed RGBA word.
    ///
    /// This is [`Pixel::from_rgba`]'s byte order stated as data, so a JIT
    /// kernel can pack straight to this format instead of computing four
    /// floats for a scalar pack to place. A renderer that hands a kernel
    /// these shifts and then stores the result as `Self` cannot disagree
    /// with `from_rgba` — same source. `None` means "no packed form": such a
    /// format must go through `from_rgba`.
    #[must_use]
    fn packed_shifts() -> Option<[u32; 4]> {
        None
    }

    // Note: No batch methods here. The Engine knows how to load
    // pixel types into SIMD lanes (assuming valid layout).
}

impl Pixel for u8 {
    #[inline(always)]
    fn from_u32(v: u32) -> Self {
        v as u8
    }
    #[inline(always)]
    fn to_u32(self) -> u32 {
        self as u32
    }
    #[inline(always)]
    fn from_rgba(r: f32, _g: f32, _b: f32, _a: f32) -> Self {
        crate::colors::quantize_clamped_truncating(r).get()
    }
}

impl Pixel for u32 {
    #[inline(always)]
    fn from_u32(v: u32) -> Self {
        v
    }
    #[inline(always)]
    fn to_u32(self) -> u32 {
        self
    }
    #[inline(always)]
    fn from_rgba(r: f32, g: f32, b: f32, a: f32) -> Self {
        use crate::colors::quantize_clamped_truncating;
        u32::from_le_bytes([
            quantize_clamped_truncating(r).get(),
            quantize_clamped_truncating(g).get(),
            quantize_clamped_truncating(b).get(),
            quantize_clamped_truncating(a).get(),
        ])
    }

    // Same layout `from_rgba` above encodes: r is byte 0. Without this
    // override the default `None` made `Frame<u32>` — a perfectly packed
    // RGBA target — panic at the format guard.
    fn packed_shifts() -> Option<[u32; 4]> {
        Some([0, 8, 16, 24])
    }
}

/// The byte lanes `P` packs into.
///
/// # Panics
///
/// Panics for a `P` with no packed RGBA form.
pub(crate) fn packed_shifts_of<P: Pixel>(what: &str) -> [u32; 4] {
    P::packed_shifts().unwrap_or_else(|| {
        panic!(
            "{what}: {} has no byte lanes to pack RGBA into",
            core::any::type_name::<P>()
        )
    })
}
