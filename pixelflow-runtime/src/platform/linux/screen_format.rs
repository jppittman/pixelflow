//! The screen's pixel layout, checked once against the one frames are written in.
//!
//! The X server reads a frame's bytes unconverted, on the shared path and the heap path alike,
//! so the default visual must lay a pixel out the way `PlatformPixel` does. What that is has
//! one home, `Pixel::packed_shifts` (pixelflow-graphics `render/pixel.rs`); the layout expected
//! here is derived from it, never restated. It is a property of the screen, not of MIT-SHM:
//! checked once, when the platform starts, and a screen that does not match is refused there,
//! naming what it has.

use super::connection::Connection;
use crate::platform::PlatformPixel;
use pixelflow_graphics::render::color::Pixel;
use std::fmt;
use std::os::raw::{c_int, c_ulong};
use x11::xlib;

/// All of one 8-bit channel, before it is shifted into place.
const CHANNEL: c_ulong = 0xff;

/// How a pixel sits in its word: its width, and where red, green and blue are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PixelLayout {
    pub(super) bits_per_pixel: c_int,
    pub(super) red_mask: c_ulong,
    pub(super) green_mask: c_ulong,
    pub(super) blue_mask: c_ulong,
}

impl PixelLayout {
    /// The layout of `P`, from its size and `P::packed_shifts`.
    ///
    /// # Panics
    ///
    /// Panics if `P` has no packed form: a platform pixel is the word the kernel stores.
    pub(super) fn of<P: Pixel>() -> Self {
        let [red, green, blue, _alpha] = P::packed_shifts()
            .expect("a platform pixel must be packed: Pixel::packed_shifts returned None");
        Self {
            bits_per_pixel: c_int::try_from(std::mem::size_of::<P>() * 8)
                .expect("a pixel's width in bits fits a c_int"),
            red_mask: CHANNEL << red,
            green_mask: CHANNEL << green,
            blue_mask: CHANNEL << blue,
        }
    }

    /// The layout frames on this platform are written in.
    pub(super) fn platform() -> Self {
        Self::of::<PlatformPixel>()
    }
}

impl fmt::Display for PixelLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} bits per pixel, R {:#x}, G {:#x}, B {:#x}",
            self.bits_per_pixel, self.red_mask, self.green_mask, self.blue_mask
        )
    }
}

/// How the default visual of the default screen stores a pixel in a `ZPixmap` image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ScreenFormat {
    pub(super) depth: c_int,
    /// Of the server's `ZPixmap` format at `depth`; `None` if it lists no format for it.
    pub(super) bits_per_pixel: Option<c_int>,
    pub(super) red_mask: c_ulong,
    pub(super) green_mask: c_ulong,
    pub(super) blue_mask: c_ulong,
    /// `LSBFirst` or `MSBFirst`: the order of a pixel's bytes in an image.
    pub(super) byte_order: c_int,
}

impl ScreenFormat {
    /// The default screen's layout, as the server reports it.
    pub(super) fn query(connection: &Connection) -> Self {
        let display = connection.display();
        // SAFETY: queries on a live display; the format list is freed before returning.
        unsafe {
            let screen = xlib::XDefaultScreen(display);
            let depth = xlib::XDefaultDepth(display, screen);
            let visual = xlib::XDefaultVisual(display, screen);
            let mut count: c_int = 0;
            let formats = xlib::XListPixmapFormats(display, &mut count);
            let bits_per_pixel = if formats.is_null() {
                None
            } else {
                let listed = std::slice::from_raw_parts(formats, count.max(0) as usize);
                let found = listed
                    .iter()
                    .find(|format| format.depth == depth)
                    .map(|format| format.bits_per_pixel);
                xlib::XFree(formats.cast());
                found
            };
            Self {
                depth,
                bits_per_pixel,
                red_mask: (*visual).red_mask,
                green_mask: (*visual).green_mask,
                blue_mask: (*visual).blue_mask,
                byte_order: xlib::XImageByteOrder(display),
            }
        }
    }

    /// Whether a pixel laid out as `expected` is, byte for byte, this screen's pixel.
    pub(super) fn holds_pixels(&self, expected: &PixelLayout) -> Result<(), String> {
        let matches = self.bits_per_pixel == Some(expected.bits_per_pixel)
            && (self.red_mask, self.green_mask, self.blue_mask)
                == (expected.red_mask, expected.green_mask, expected.blue_mask)
            // The shifts are positions in the native little-endian word the kernel stores.
            && self.byte_order == xlib::LSBFirst;
        if matches {
            return Ok(());
        }
        Err(format!(
            "the X screen's default visual is {self}; frames are {expected}, LSBFirst"
        ))
    }
}

impl fmt::Display for ScreenFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let bits = match self.bits_per_pixel {
            Some(bits) => format!("{bits} bits per pixel"),
            None => "no ZPixmap format".to_string(),
        };
        let order = match self.byte_order {
            xlib::LSBFirst => "LSBFirst",
            _ => "MSBFirst",
        };
        write!(
            f,
            "depth {}, {bits}, R {:#x}, G {:#x}, B {:#x}, {order}",
            self.depth, self.red_mask, self.green_mask, self.blue_mask
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A screen that stores exactly `layout`, at depth 24.
    fn screen_of(layout: PixelLayout) -> ScreenFormat {
        ScreenFormat {
            depth: 24,
            bits_per_pixel: Some(layout.bits_per_pixel),
            red_mask: layout.red_mask,
            green_mask: layout.green_mask,
            blue_mask: layout.blue_mask,
            byte_order: xlib::LSBFirst,
        }
    }

    #[test]
    fn it_should_accept_a_screen_laid_out_as_the_platform_pixel() {
        let expected = PixelLayout::platform();
        assert_eq!(screen_of(expected).holds_pixels(&expected), Ok(()));
    }

    #[test]
    fn it_should_refuse_a_24_bit_packed_screen_and_name_both_layouts() {
        let expected = PixelLayout::platform();
        let packed = ScreenFormat {
            bits_per_pixel: Some(24),
            ..screen_of(expected)
        };
        let why = packed
            .holds_pixels(&expected)
            .expect_err("24 bits per pixel is not a 32-bit platform pixel");
        assert!(why.contains("depth 24, 24 bits per pixel"), "{why}");
        assert!(why.contains(&expected.to_string()), "{why}");
    }

    #[test]
    fn it_should_refuse_a_16_bit_screen() {
        let rgb565 = ScreenFormat {
            depth: 16,
            bits_per_pixel: Some(16),
            red_mask: 0xf800,
            green_mask: 0x07e0,
            blue_mask: 0x001f,
            byte_order: xlib::LSBFirst,
        };
        let why = rgb565
            .holds_pixels(&PixelLayout::platform())
            .expect_err("RGB565 is not a 32-bit platform pixel");
        assert!(why.contains("depth 16, 16 bits per pixel"), "{why}");
    }

    #[test]
    fn it_should_refuse_swapped_channels_and_big_endian_images() {
        let expected = PixelLayout::platform();
        let swapped = ScreenFormat {
            red_mask: expected.blue_mask,
            blue_mask: expected.red_mask,
            ..screen_of(expected)
        };
        assert!(
            swapped.holds_pixels(&expected).is_err(),
            "red and blue swapped"
        );
        let big_endian = ScreenFormat {
            byte_order: xlib::MSBFirst,
            ..screen_of(expected)
        };
        assert!(big_endian.holds_pixels(&expected).is_err(), "MSBFirst");
    }

    #[test]
    fn it_should_refuse_a_depth_with_no_zpixmap_format() {
        let expected = PixelLayout::platform();
        let unlisted = ScreenFormat {
            bits_per_pixel: None,
            ..screen_of(expected)
        };
        assert!(unlisted.holds_pixels(&expected).is_err());
    }
}
