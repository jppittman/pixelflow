//! Typed dual-space geometry for display surfaces, windows, and pointer input.
//!
//! PixelFlow separates two coordinate spaces across every platform boundary:
//! - **Logical space** ([`LogicalSize`], [`LogicalPoint`]): density-independent
//!   points used for application layout, PTY grid sizing, and pointer hit-testing.
//! - **Physical space** ([`PhysicalSize`]): authoritative device pixels of the
//!   platform's framebuffer / sample lattice.
//!
//! Encoding the space in distinct types ensures physical pixel extents and
//! logical point extents cannot be silently conflated across backends.

use serde::{Deserialize, Serialize};

/// A 2D extent in density-independent logical points (layout and input space).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct LogicalSize {
    pub width: u32,
    pub height: u32,
}

impl LogicalSize {
    /// Creates a logical extent from point dimensions.
    #[must_use]
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    /// Returns `true` when either dimension is zero.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// Converts this logical extent to device pixels at `scale`.
    ///
    /// # Panics
    ///
    /// Panics if `scale` is not finite or not strictly positive.
    #[must_use]
    pub fn to_physical(self, scale: f64) -> PhysicalSize {
        assert!(
            scale.is_finite() && scale > 0.0,
            "invalid display scale: {scale}"
        );
        PhysicalSize {
            width: (f64::from(self.width) * scale).round() as u32,
            height: (f64::from(self.height) * scale).round() as u32,
        }
    }
}

/// A 2D extent in device pixels (framebuffer / sample lattice space).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct PhysicalSize {
    pub width: u32,
    pub height: u32,
}

impl PhysicalSize {
    /// Creates a physical extent from device-pixel dimensions.
    #[must_use]
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    /// Returns `true` when either dimension is zero.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// Returns `[width, height]` in device pixels.
    #[must_use]
    pub const fn as_array(self) -> [u32; 2] {
        [self.width, self.height]
    }

    /// Converts this physical extent to logical points at `scale`. A side that
    /// has a pixel has at least one point.
    ///
    /// # Panics
    ///
    /// Panics if `scale` is not finite or not strictly positive.
    #[must_use]
    pub fn to_logical(self, scale: f64) -> LogicalSize {
        assert!(
            scale.is_finite() && scale > 0.0,
            "invalid display scale: {scale}"
        );
        let points = |pixels: u32| ((f64::from(pixels) / scale).round() as u32).max(pixels.min(1));
        LogicalSize {
            width: points(self.width),
            height: points(self.height),
        }
    }
}

/// A 2D pointer coordinate in density-independent logical points (top-left origin).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct LogicalPoint {
    pub x: u32,
    pub y: u32,
}

impl LogicalPoint {
    /// Creates a logical point from top-left-origin point coordinates.
    #[must_use]
    pub const fn new(x: u32, y: u32) -> Self {
        Self { x, y }
    }

    /// Converts a signed physical device-pixel coordinate into a logical point at `scale`.
    ///
    /// Negative coordinates (e.g. pointer dragged past the top or left window edge)
    /// clamp to `0`. Positive coordinates floor after dividing by `scale` so every
    /// device pixel inside a cell maps to that cell rather than spilling into the next.
    ///
    /// # Panics
    ///
    /// Panics if `scale` is not finite or not strictly positive.
    #[must_use]
    pub fn from_physical(x: i32, y: i32, scale: f64) -> Self {
        assert!(
            scale.is_finite() && scale > 0.0,
            "invalid display scale: {scale}"
        );
        let lx = (f64::from(x.max(0)) / scale).floor() as u32;
        let ly = (f64::from(y.max(0)) / scale).floor() as u32;
        Self { x: lx, y: ly }
    }

    /// Converts floating-point logical coordinates (such as Cocoa `NSPoint` after Y-flip)
    /// into a [`LogicalPoint`], clamping negative or non-finite values to `0`.
    #[must_use]
    pub fn from_logical_f64(x: f64, y: f64) -> Self {
        let clamp = |v: f64| {
            if v.is_finite() && v > 0.0 {
                v.floor() as u32
            } else {
                0
            }
        };
        Self {
            x: clamp(x),
            y: clamp(y),
        }
    }

    /// Converts signed integer logical coordinates (such as browser CSS pixels)
    /// into a [`LogicalPoint`], clamping negative values to `0`.
    #[must_use]
    pub fn from_logical_i32(x: i32, y: i32) -> Self {
        Self {
            x: x.max(0) as u32,
            y: y.max(0) as u32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_side_with_a_pixel_keeps_a_point_and_an_empty_one_has_none() {
        assert_eq!(
            PhysicalSize::new(1, 0).to_logical(3.0),
            LogicalSize::new(1, 0)
        );
    }

    #[test]
    fn logical_and_physical_sizes_convert_accurately_across_integer_and_fractional_scales() {
        let cases = [
            (1.0, (800, 600), (800, 600)),
            (1.25, (800, 600), (1000, 750)),
            (1.25, (801, 601), (1001, 751)),
            (1.5, (800, 600), (1200, 900)),
            (1.5, (801, 601), (1202, 902)),
            (2.0, (800, 600), (1600, 1200)),
        ];

        for (scale, (lw, lh), (pw, ph)) in cases {
            let logical = LogicalSize::new(lw, lh);
            let physical = logical.to_physical(scale);
            assert_eq!(
                physical,
                PhysicalSize::new(pw, ph),
                "scale={scale}: logical {logical:?} -> physical"
            );
            assert_eq!(
                physical.to_logical(scale),
                logical,
                "scale={scale}: physical {physical:?} -> logical round-trip"
            );
        }
    }

    #[test]
    fn physical_pointer_maps_every_pixel_in_a_cell_to_the_expected_logical_point() {
        // At 2.0x scale, a 10pt cell spans device pixels [0..20).
        // Pixel 19 (rightmost pixel of cell 0) must stay at logical x=9, not round up to 10.
        assert_eq!(
            LogicalPoint::from_physical(0, 0, 2.0),
            LogicalPoint::new(0, 0)
        );
        assert_eq!(
            LogicalPoint::from_physical(19, 31, 2.0),
            LogicalPoint::new(9, 15)
        );
        assert_eq!(
            LogicalPoint::from_physical(20, 32, 2.0),
            LogicalPoint::new(10, 16)
        );

        // Fractional scales: 1.5x (10pt cell = 15px) and 1.25x (10pt cell = 12.5px).
        assert_eq!(
            LogicalPoint::from_physical(14, 23, 1.5),
            LogicalPoint::new(9, 15)
        );
        assert_eq!(
            LogicalPoint::from_physical(15, 24, 1.5),
            LogicalPoint::new(10, 16)
        );
        assert_eq!(
            LogicalPoint::from_physical(12, 19, 1.25),
            LogicalPoint::new(9, 15)
        );
        assert_eq!(
            LogicalPoint::from_physical(13, 20, 1.25),
            LogicalPoint::new(10, 16)
        );
    }

    #[test]
    fn negative_pointer_coordinates_clamp_to_zero() {
        assert_eq!(
            LogicalPoint::from_physical(-10, -25, 2.0),
            LogicalPoint::new(0, 0)
        );
        assert_eq!(
            LogicalPoint::from_logical_f64(-3.5, -0.1),
            LogicalPoint::new(0, 0)
        );
        assert_eq!(
            LogicalPoint::from_logical_f64(f64::NAN, f64::NEG_INFINITY),
            LogicalPoint::new(0, 0)
        );
        assert_eq!(
            LogicalPoint::from_logical_i32(-5, 42),
            LogicalPoint::new(0, 42)
        );
    }

    #[test]
    fn macos_style_flipped_logical_coordinates_construct_logical_points() {
        let window_height = 600.0;
        // Top-left in Cocoa is (0, window_height); bottom-right is (800, 0).
        assert_eq!(
            LogicalPoint::from_logical_f64(0.0, window_height - 600.0),
            LogicalPoint::new(0, 0)
        );
        assert_eq!(
            LogicalPoint::from_logical_f64(123.7, window_height - 450.2),
            LogicalPoint::new(123, 149)
        );
        // Dragging above the top edge yields pos.y > window_height -> negative flipped Y -> clamps to 0.
        assert_eq!(
            LogicalPoint::from_logical_f64(50.0, window_height - 620.0),
            LogicalPoint::new(50, 0)
        );
    }
}
