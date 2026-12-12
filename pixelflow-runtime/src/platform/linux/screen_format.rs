//! The screen's pixel layout, checked once against the one frames are written in.
//!
//! A frame is `Bgra8`: bytes `[B, G, R, A]` in memory, the little-endian word `0xAARRGGBB`
//! (`pixelflow-graphics` `render/color.rs`). The X server reads those bytes unconverted, on
//! the shared path and the heap path alike, so its default visual must lay a pixel out the
//! same way. That is a property of the screen, not of MIT-SHM: checked once, when the platform
//! starts, and a screen that does not match is refused there, naming what it has.

use super::connection::Connection;
use pixelflow_graphics::render::color::Bgra8;
use std::fmt;
use std::os::raw::{c_int, c_ulong};
use x11::xlib;

/// Bits in one `Bgra8` pixel.
const BITS_PER_PIXEL: c_int = (std::mem::size_of::<Bgra8>() * 8) as c_int;
/// Where `Bgra8`'s channels sit in its little-endian word.
const RED_MASK: c_ulong = 0x00ff_0000;
const GREEN_MASK: c_ulong = 0x0000_ff00;
const BLUE_MASK: c_ulong = 0x0000_00ff;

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

    /// Whether a `Bgra8` frame's bytes are this screen's pixels.
    pub(super) fn holds_bgra8(&self) -> Result<(), String> {
        let matches = self.bits_per_pixel == Some(BITS_PER_PIXEL)
            && (self.red_mask, self.green_mask, self.blue_mask)
                == (RED_MASK, GREEN_MASK, BLUE_MASK)
            && self.byte_order == xlib::LSBFirst;
        if matches {
            return Ok(());
        }
        Err(format!(
            "the X screen's default visual is {self}; frames are 32-bit BGRA \
             (R {RED_MASK:#08x}, G {GREEN_MASK:#06x}, B {BLUE_MASK:#04x}, LSBFirst)"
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
            "depth {}, {bits}, R {:#08x}, G {:#06x}, B {:#04x}, {order}",
            self.depth, self.red_mask, self.green_mask, self.blue_mask
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bgra() -> ScreenFormat {
        ScreenFormat {
            depth: 24,
            bits_per_pixel: Some(32),
            red_mask: 0xff_0000,
            green_mask: 0xff00,
            blue_mask: 0xff,
            byte_order: xlib::LSBFirst,
        }
    }

    #[test]
    fn it_should_accept_a_32_bit_bgra_screen() {
        assert_eq!(bgra().holds_bgra8(), Ok(()));
    }

    #[test]
    fn it_should_refuse_a_24_bit_packed_screen_and_name_its_layout() {
        let packed = ScreenFormat {
            bits_per_pixel: Some(24),
            ..bgra()
        };
        let why = packed
            .holds_bgra8()
            .expect_err("24 bits per pixel is not Bgra8");
        assert!(why.contains("depth 24, 24 bits per pixel"), "{why}");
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
        let why = rgb565.holds_bgra8().expect_err("RGB565 is not Bgra8");
        assert!(why.contains("depth 16, 16 bits per pixel"), "{why}");
    }

    #[test]
    fn it_should_refuse_swapped_channels_and_big_endian_images() {
        let rgba = ScreenFormat {
            red_mask: 0xff,
            blue_mask: 0xff_0000,
            ..bgra()
        };
        assert!(rgba.holds_bgra8().is_err(), "red and blue swapped");
        let big_endian = ScreenFormat {
            byte_order: xlib::MSBFirst,
            ..bgra()
        };
        assert!(big_endian.holds_bgra8().is_err(), "MSBFirst");
    }

    #[test]
    fn it_should_refuse_a_depth_with_no_zpixmap_format() {
        let unlisted = ScreenFormat {
            bits_per_pixel: None,
            ..bgra()
        };
        assert!(unlisted.holds_bgra8().is_err());
    }
}
