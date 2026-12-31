//! Continuous color fields and their pullbacks. The final color cube
//! quantizes logical RGBA into the selected pixel format exactly once.
//!
//! A function over a named refinement takes that type and nothing looser.
//! [`channel_from_byte`] asks for a [`Byte`]:
//!
//! ```
//! use pixelflow_graphics::colors::{Byte, channel_from_byte};
//! let _channel = channel_from_byte(Byte::of(128));
//! ```
//!
//! and a raw `u8`, which carries no such evidence, does not compile, nor does
//! a [`Channel`], a different refinement:
//!
//! ```compile_fail
//! use pixelflow_graphics::colors::channel_from_byte;
//! let _channel = channel_from_byte(128u8);
//! ```
//!
//! ```compile_fail
//! use pixelflow_graphics::colors::{Channel, channel_from_byte};
//! let _channel = channel_from_byte(Channel::of(0.5));
//! ```
use crate::render::Pixel;
use pixelflow_core::{DiscreteManifold, Kernel, KernelFn};
use pixelflow_ir::Bits;

fn k(v: f32) -> Kernel {
    Kernel::constant(v)
}

pixelflow_compiler::kernel! {
    /// A normalized color channel in `[0, 1]`.
    pub type Channel = {v in Real | 0 <= v and v <= 1};

    /// An 8-bit quantized color channel in `0..=255` (compiler selects `u8`).
    pub type Byte = {v in Count | 0 <= v and v <= 255};

    /// Packed 4-channel 8-bit RGBA color (4 bytes, compiler-chosen `u8` lanes).
    pub struct RgbaBytes {
        pub r: Byte,
        pub g: Byte,
        pub b: Byte,
        pub a: Byte,
    }

    const INV_255: f32 = 1.0 / 255.0;

    /// Normalize an 8-bit channel to `[0, 1]` within half an 8-bit step.
    pub fn channel_from_byte(b: Byte) -> Real where abs_error <= 1 / 510 {
        (b as f32) * INV_255
    }

    fn byte(value: f32) -> u32 {
        (value * 255.0).clamp(0.0, 255.0).trunc_to_int()
    }

    /// Pack normalized channels in physical byte order, low byte first.
    pub fn ColorCube(r: f32, g: f32, b: f32, a: f32) -> u32 {
        byte(r) | (byte(g) << 8) | (byte(b) << 16) | (byte(a) << 24)
    }
}

/// The one quantization of a normalized [`Channel`] to a [`Byte`]: scale by
/// 255 and truncate, so `0.25` is `63`. [`ColorCube`] is the same policy in
/// the kernel (`byte`), and [`Pixel::from_rgba`] reads this one; a test bakes
/// both and compares the words.
#[inline]
#[must_use]
pub fn quantize_truncating(c: Channel) -> Byte {
    Byte::of((c.get() * 255.0) as u8)
}

/// Clamp a possibly out-of-range float to `[0, 1]` (mapping NaN to `0`) and
/// quantize via [`quantize_truncating`].
#[inline]
#[must_use]
pub fn quantize_clamped_truncating(value: f32) -> Byte {
    if value.is_nan() {
        return Byte::of(0);
    }
    quantize_truncating(Channel::clamp(value))
}

/// Single host normalization from an 8-bit [`Byte`] to a [`Channel`] in `[0, 1]`.
#[inline]
#[must_use]
pub fn normalize_byte(b: Byte) -> Channel {
    Channel::of(f32::from(b) / 255.0)
}

/// Pack logical RGBA fields for a particular pixel format.
///
/// # Panics
/// If the format does not assign four distinct byte lanes.
pub fn color_cube_for<P: Pixel>() -> KernelFn<4, impl Fn([Kernel; 4]) -> Bits> {
    ColorCube
        .kernel()
        .at(byte_order(crate::render::pixel::packed_shifts_of::<P>(
            "color_cube_for",
        )))
}

fn byte_order(shifts: [u32; 4]) -> KernelFn<4, impl Fn([Kernel; 4]) -> [Kernel; 4]> {
    let mut slots = [0, 1, 2, 3];
    slots.sort_unstable_by_key(|&i| shifts[i]);
    assert_eq!(
        slots.map(|i| shifts[i]),
        [0, 8, 16, 24],
        "shifts {shifts:?} must be a permutation of the byte lanes"
    );
    KernelFn::new(move |rgba| {
        let mut channels = rgba.map(Some);
        slots.map(|i| channels[i].take().expect("validated channel permutation"))
    })
}

/// Interpolate towards a material, saturating its coverage to the unit interval.
#[must_use]
pub fn tint(material: impl Into<Rgba>, coverage: impl Into<Kernel>, back: &Rgba) -> Rgba {
    material
        .into()
        .mix(coverage.into().clamp(&k(0.), &k(1.)), back)
}

/// Four continuous channel fields or a whole-color choice. Selecting
/// before packing keeps a single conditional around the two packed words.
#[derive(Clone)]
pub struct Rgba(Node);

/// The two ways a colour is written. Private: what a colour *is* is the four
/// channels at its leaves, and the only thing anyone outside may do with the
/// shape is [`Rgba::fold`] it.
#[derive(Clone)]
enum Node {
    /// Red, green, blue, alpha, each in `[0, 1]`.
    Channels([Kernel; 4]),
    /// `mask ? if_true : if_false` — one choice, whole colours.
    Choice {
        mask: Kernel,
        if_true: Box<Rgba>,
        if_false: Box<Rgba>,
    },
}

impl Rgba {
    /// A colour from its four channels.
    #[must_use]
    pub fn new(
        r: impl Into<Kernel>,
        g: impl Into<Kernel>,
        b: impl Into<Kernel>,
        a: impl Into<Kernel>,
    ) -> Self {
        Self(Node::Channels([r.into(), g.into(), b.into(), a.into()]))
    }

    /// A display-space opaque color from a 0xRRGGBB literal.
    #[must_use]
    pub fn rgb(hex: u32) -> Self {
        assert!(hex <= 0xff_ffff, "expected a 24-bit RGB color");
        let [_, r, g, b] = hex.to_be_bytes();
        Self::from([r, g, b])
    }

    /// Logical 0xRRGGBBAA in all formats, including a leading zero red byte.
    #[must_use]
    pub fn from_rgba_bytes(value: u32) -> Self {
        let [r, g, b, a] = value.to_be_bytes();
        Self::from_bytes(RgbaBytes {
            r: Byte::of(r),
            g: Byte::of(g),
            b: Byte::of(b),
            a: Byte::of(a),
        })
    }

    /// A constant color from a compiler-packed [`RgbaBytes`] record.
    #[must_use]
    pub fn from_bytes(bytes: RgbaBytes) -> Self {
        Self::from([bytes.r, bytes.g, bytes.b, bytes.a].map(|c| k(normalize_byte(c).get())))
    }

    /// Transparent black, also the identity for premultiplied source-over.
    #[must_use]
    pub fn clear() -> Self {
        Self::from_rgba_bytes(0)
    }

    /// Pull both the predicates and the channels through a coordinate map.
    #[must_use]
    pub fn at(&self, x: impl Into<Kernel>, y: impl Into<Kernel>) -> Self {
        let (x, y) = (x.into(), y.into());
        self.fold(
            &|c| Self::from(c.each_ref().map(|v| v.at(&x, &y))),
            &|mask, yes: Self, no| yes.select(&mask.at(&x, &y), &no),
        )
    }

    /// Apply a display-space saturation and brightness adjustment, preserving alpha.
    /// A saturation of zero uses Rec. 709 luma rounded to hundredths.
    #[must_use]
    pub fn grade(&self, saturation: f32, brightness: f32) -> Self {
        assert!(
            saturation.is_finite() && brightness.is_finite(),
            "nonfinite color grade"
        );
        self.map_channels(&|[r, g, b, a]| {
            let luma = r.mul(&k(0.21)).add(&g.mul(&k(0.72))).add(&b.mul(&k(0.07)));
            let gray = luma.mul(&k(1. - saturation));
            let adjust = |v: &Kernel| v.mul(&k(saturation)).add(&gray).mul(&k(brightness));
            [adjust(r), adjust(g), adjust(b), a.clone()]
        })
    }

    /// Compose a premultiplied layer over another without quantizing either.
    #[must_use]
    pub fn over(&self, background: &Self) -> Self {
        background.premultiplied_over().apply(self.channels())
    }

    /// Pack a finished color for the caller's pixel format.
    /// Panics if the format has no valid four-byte layout.
    #[must_use]
    pub fn packed_for<P: Pixel>(&self) -> Kernel {
        self.pack_with(color_cube_for::<P>())
    }

    pub(crate) fn packed(&self, shifts: [u32; 4]) -> Kernel {
        self.pack_with(ColorCube.kernel().at(byte_order(shifts)))
    }

    fn pack_with(&self, cube: KernelFn<4, impl Fn([Kernel; 4]) -> Bits>) -> Kernel {
        self.fold(
            &|channels| cube.apply(channels.clone()),
            &|mask, yes: Bits, no| Bits::select(mask, &yes, &no),
        )
        .into_kernel()
    }

    /// A straight RGBA sample over a premultiplied (or opaque) background.
    /// Only the sample is pulled through subsequent coordinate maps. The
    /// captured background stays in its original frame. The result is premultiplied.
    pub fn straight_over(&self) -> KernelFn<4, impl Fn([Kernel; 4]) -> Self + '_> {
        KernelFn::new(move |[r, g, b, alpha]| Self::new(r, g, b, 1.).mix(alpha, self))
    }

    /// An already premultiplied RGBA sample over this premultiplied background.
    /// The input alpha attenuates only the background.
    pub fn premultiplied_over(&self) -> KernelFn<4, impl Fn([Kernel; 4]) -> Self + '_> {
        KernelFn::new(move |front: [Kernel; 4]| {
            let rest = k(1.).sub(&front[3]);
            let back = self.channels();
            Self::from(core::array::from_fn(|i| front[i].add(&back[i].mul(&rest))))
        })
    }

    /// Interpolate all four channels using coverage in [0, 1].
    /// Zero chooses the background, one chooses self. Coverage is independent
    /// of material alpha. This is linear interpolation, not source-over.
    #[must_use]
    pub fn mix(&self, coverage: impl Into<Kernel>, background: &Self) -> Self {
        let coverage = coverage.into();
        let front = self.channels();
        let back = background.channels();
        // b + (a - b) * t keeps equal channels (especially opaque alpha) exact.
        Self::from(core::array::from_fn(|i| {
            back[i].add(&front[i].sub(&back[i]).mul(&coverage))
        }))
    }

    // A channel consumer projects each input independently. Distributing a
    // binary operation through both choice trees would build their Cartesian
    // product before the compiler even sees the shared predicates.
    fn channels(&self) -> [Kernel; 4] {
        self.fold(
            &|channels| channels.clone(),
            &|mask, yes: [Kernel; 4], no| core::array::from_fn(|i| mask.select(&yes[i], &no[i])),
        )
    }

    /// Keep RGB and replace alpha with one. An opaque backdrop can discard
    /// its entire alpha expression before the compiler discovers static planes.
    #[must_use]
    pub fn opaque(&self) -> Self {
        self.map_channels(&|[r, g, b, _]| [r.clone(), g.clone(), b.clone(), k(1.)])
    }

    /// An opaque flat grey — the matte material.
    #[must_use]
    pub fn opaque_gray(level: f32) -> Self {
        Self::new(k(level), k(level), k(level), k(1.0))
    }

    /// Lower this colour, leaves first: `pack` turns four channels into one
    /// value of the caller's choosing, `choose` blends two such values under a
    /// mask.
    ///
    /// The catamorphism is the whole interface to the tree's shape, and the
    /// only one — which is how "a choice is one `If`" stays a property of
    /// the type rather than of every caller's discipline. There is no way to
    /// reach the arms of a choice and pack them separately, so the packer
    /// ([`crate::render::scene::compile_packed_for`]) cannot accidentally be
    /// written as four `If`s again, and a caller that only wants to count
    /// nodes or size the code gets the same one traversal.
    pub fn fold<T>(
        &self,
        pack: &dyn Fn(&[Kernel; 4]) -> T,
        choose: &dyn Fn(&Kernel, T, T) -> T,
    ) -> T {
        match &self.0 {
            Node::Channels(channels) => pack(channels),
            Node::Choice {
                mask,
                if_true,
                if_false,
            } => choose(
                mask,
                if_true.fold(pack, choose),
                if_false.fold(pack, choose),
            ),
        }
    }

    /// `mask ? self : other` — one node, whatever the two colours are.
    ///
    /// Use a comparison mask covering the entire foreground, including its
    /// antialiasing fringe. As with [`crate::scene3d::Hit::select`], the packed renderer can
    /// skip an arm when no pixel in the batch needs it.
    #[must_use]
    pub fn select(&self, mask: &Kernel, other: &Self) -> Self {
        Self(Node::Choice {
            mask: mask.clone(),
            if_true: Box::new(self.clone()),
            if_false: Box::new(other.clone()),
        })
    }

    /// The same colour with `f` applied to every leaf's four channels — a
    /// tint, or a scene rebuilt with one channel live. The choices and their
    /// masks are untouched, so the geometry is the same expression it was.
    #[must_use]
    pub fn map_channels(&self, f: &dyn Fn(&[Kernel; 4]) -> [Kernel; 4]) -> Self {
        match &self.0 {
            Node::Channels(channels) => Self(Node::Channels(f(channels))),
            Node::Choice {
                mask,
                if_true,
                if_false,
            } => Self(Node::Choice {
                mask: mask.clone(),
                if_true: Box::new(if_true.map_channels(f)),
                if_false: Box::new(if_false.map_channels(f)),
            }),
        }
    }
}

/// Logical RGB up to 0xffffff. Larger integers are RRGGBBAA.
/// Use [`Rgba::from_rgba_bytes`] when a leading zero red byte makes the forms ambiguous.
impl From<u32> for Rgba {
    fn from(value: u32) -> Self {
        if value <= 0xffffff {
            return Self::rgb(value);
        }
        Self::from_rgba_bytes(value)
    }
}

impl From<[u8; 3]> for Rgba {
    fn from([r, g, b]: [u8; 3]) -> Self {
        Self::from_bytes(RgbaBytes {
            r: Byte::of(r),
            g: Byte::of(g),
            b: Byte::of(b),
            a: Byte::of(Byte::MAX),
        })
    }
}

impl From<RgbaBytes> for Rgba {
    fn from(bytes: RgbaBytes) -> Self {
        Self::from_bytes(bytes)
    }
}

impl From<&Rgba> for Rgba {
    fn from(color: &Rgba) -> Self {
        color.clone()
    }
}

/// Four channel kernels are a colour with no choice in it — the leaf every
/// procedural shader already writes.
impl From<[Kernel; 4]> for Rgba {
    fn from(channels: [Kernel; 4]) -> Self {
        Self(Node::Channels(channels))
    }
}

impl From<&[Kernel; 4]> for Rgba {
    fn from(channels: &[Kernel; 4]) -> Self {
        Self(Node::Channels(channels.clone()))
    }
}

/// A bilinear color field. Integer coordinates are texel centers.
/// RGB data is opaque and RGBA data has straight alpha.
pub struct Texture([Kernel; 4]);

impl Texture {
    /// Read interleaved RGBA bytes. Panics on a size mismatch or empty texture.
    #[must_use]
    pub fn from_rgba8(bytes: &[u8], width: usize, height: usize) -> Self {
        Self(Self::planes::<4>(bytes, width, height))
    }

    /// Sample three independently replaceable planes as one opaque texture.
    ///
    /// # Panics
    /// Each channel must describe the same grid.
    #[must_use]
    pub fn rgb_inputs([r, g, b]: [pixelflow_core::DiscreteParam; 3]) -> Self {
        assert_eq!(r.extent(), g.extent());
        assert_eq!(g.extent(), b.extent());
        Self([r.bilinear(), g.bilinear(), b.bilinear(), k(1.)])
    }

    /// Read interleaved RGB bytes. Panics on a size mismatch or empty texture.
    #[must_use]
    pub fn from_rgb8(bytes: &[u8], width: usize, height: usize) -> Self {
        let [r, g, b] = Self::planes::<3>(bytes, width, height);
        Self([r, g, b, k(1.)])
    }

    fn planes<const N: usize>(bytes: &[u8], w: usize, h: usize) -> [Kernel; N] {
        assert!(w > 0 && h > 0, "empty texture");
        let (pixels, tail) = bytes.as_chunks::<N>();
        assert!(
            tail.is_empty() && w.checked_mul(h) == Some(pixels.len()),
            "incorrect texture dimensions"
        );
        core::array::from_fn(|channel| {
            let samples = pixels
                .iter()
                .map(|p| f32::from(p[channel]) / 255.)
                .collect();
            DiscreteManifold::new(samples, w, h).bilinear().kernel()
        })
    }

    /// Sample the texture in continuous logical channels, before blending.
    #[must_use]
    pub fn at(&self, x: impl Into<Kernel>, y: impl Into<Kernel>) -> Rgba {
        Rgba::from(self.rgba().apply([x.into(), y.into()]))
    }

    /// The map from texture coordinates to logical RGBA, before packing.
    pub fn rgba(&self) -> KernelFn<2, impl Fn([Kernel; 2]) -> [Kernel; 4] + '_> {
        KernelFn::new(move |[x, y]| self.0.each_ref().map(|plane| plane.at(&x, &y)))
    }

    /// A crop lives in drawing coordinates. Only its colour pulls from the
    /// atlas, and a miss returns the original, untransformed background.
    pub fn sprite<'a>(
        &'a self,
        back: &'a Rgba,
        uv: KernelFn<2, impl Fn([Kernel; 2]) -> [Kernel; 2] + 'a>,
        contains: impl Fn(&Kernel, &Kernel) -> Kernel + 'a,
    ) -> KernelFn<2, impl Fn([Kernel; 2]) -> Rgba + 'a> {
        let ink = back.straight_over().at(self.rgba()).at(uv);
        KernelFn::new(move |[x, y]| {
            let inside = contains(&x, &y);
            ink.apply([x, y]).select(&inside, back)
        })
    }
}

#[cfg(all(test, any(target_arch = "aarch64", target_arch = "x86_64")))]
mod tests {
    use super::*;
    use crate::{Bgra8, Rgba8};
    use pixelflow_core::Lattice;

    fn row<P: Pixel>(color: &Rgba) -> Vec<[u8; 4]> {
        Lattice::frame(5, 1)
            .bake(&color.packed_for::<P>())
            .buffer()
            .iter()
            .map(|pixel| pixel.to_bits().to_le_bytes())
            .collect()
    }

    #[test]
    fn a_stack_of_sprites_adds_one_choice_per_crop() {
        let sheet = Texture::from_rgba8(&[255, 0, 0, 128], 1, 1);
        let stack = (0..24).fold(Rgba::clear(), |back, i| {
            let uv = KernelFn::new(|_| [k(0.), k(0.)]);
            let sprite = sheet.sprite(&back, uv, |x, _| x.lt(&k((i % 4 + 1) as f32)));
            sprite.apply([Kernel::x(), Kernel::y()])
        });
        assert_eq!(stack.fold(&|_| 0, &|_, a, b| a + b + 1), 24);
        let pixels = row::<Rgba8>(&stack.over(&Rgba::rgb(0x0000ff)));
        assert!(pixels[0][0] > 253);
        assert_eq!(pixels[3], [251, 0, 3, 255]);
        assert_eq!(pixels[4], [0, 0, 255, 255]);
    }

    #[test]
    fn cropped_sprite_keeps_background_in_screen_space() {
        let texture = Texture::from_rgba8(&[255, 0, 0, 255, 255, 0, 0, 0], 2, 1);
        let back = Rgba::new(0., Kernel::x().mul(&k(0.25)), 1., 1.);
        let uv = KernelFn::new(|[x, y]: [Kernel; 2]| [x.sub(&k(1.)).mul(&k(0.5)), y]);
        let sprite = texture.sprite(&back, uv, |x, _| x.ge(&k(1.)).and(&x.lt(&k(4.))));
        let color = sprite.apply([Kernel::x(), Kernel::y()]);
        let rgba = [
            [0, 0, 255, 255],
            [255, 0, 0, 255],
            [127, 63, 127, 255],
            [0, 191, 255, 255],
            [0, 255, 255, 255],
        ];
        assert_eq!(row::<Rgba8>(&color), rgba);
        assert_eq!(row::<Bgra8>(&color), rgba.map(|[r, g, b, a]| [b, g, r, a]));
    }

    #[test]
    fn overlapping_layers_move_with_their_guard_and_round_only_once() {
        let clear = Rgba::clear();
        let red = clear.straight_over().apply([k(1.), k(0.), k(0.), k(0.5)]);
        let green = clear.straight_over().apply([k(0.), k(1.), k(0.), k(0.5)]);
        let layer = green.over(&red).select(&Kernel::x().lt(&k(2.)), &clear);
        let shifted = layer.at(Kernel::x().sub(&k(1.)), Kernel::y());
        let color = shifted.over(&Rgba::rgb(0x0000ff));
        let mix = [63, 127, 63, 255];
        let blue = [0, 0, 255, 255];
        assert_eq!(row::<Rgba8>(&color), [mix, mix, mix, blue, blue]);
    }

    #[test]
    fn rgba_bytes_packs_to_four_u8_lanes_and_round_trips_through_rgba8() {
        assert_eq!(core::mem::size_of::<Byte>(), 1);
        assert_eq!(core::mem::size_of::<RgbaBytes>(), 4);
        let px = Rgba8::new(0x12, 0x34, 0x56, 0x78);
        let bytes = RgbaBytes::from(px);
        assert_eq!(Rgba8::from(bytes), px);

        let color = Rgba::from(bytes);
        let baked = row::<Rgba8>(&color);
        assert_eq!(baked[0], [0x12, 0x34, 0x56, 0x78]);

        // The certified `channel_from_byte` kernel stays within its bound.
        let c = Lattice::eval_at(&channel_from_byte(Byte::of(128)), 0.0, 0.0);
        assert!((c - 128.0 / 255.0).abs() <= 1.0 / 510.0);
    }
}
