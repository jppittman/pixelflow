//! Sunset material. All three channels sample the same landscape fields.
//! Bake at drawable resolution so moving edges blend against full precision RGB.
use super::{DiscreteManifold, HEIGHT, Kernel, Rgba, WIDTH, k};
use pixelflow_compiler::kernel;

const CREAM: u32 = 0xfff4cf;
const GOLD: u32 = 0xffbe68;
const NIGHT: u32 = 0x0f0f2d;

fn hash(seed: u32) -> f32 {
    let n = seed.wrapping_mul(2654435761);
    (n ^ (n >> 16)).wrapping_mul(2246822519) as f32 / u32::MAX as f32
}

kernel! {
    pub fn ridge() -> f32 {
        X.sin() + 0.38 * (X * 2.7).sin() + 0.09 * (X * 6.3).sin()
    }
    pub fn mist() -> f32 {
        (1.0 - X * X - Y * Y).clamp(0.0, 1.0) * 0.52
    }
    pub fn flare() -> f32 {
        0.9341 - (X + 0.29) * (Y + 0.29)
    }
    pub fn reflection() -> f32 {
        let ripple = (Y * 2.5).sin() * 18.0 + (Y * 0.94).sin() * 12.0;
        let light = (1.0 - (X + ripple).abs() / 68.0).max(0.0)
            * (1.0 - (Y - 204.0) / 35.0).max(0.0);
        light * (0.4 + 0.02 * ripple)
    }
}

fn square(x: &Kernel) -> Kernel {
    x.mul(x)
}
fn fourth(x: &Kernel) -> Kernel {
    square(&square(x))
}
fn unit(x: &Kernel) -> Kernel {
    x.clamp(&k(0.), &k(1.))
}
fn ramp(x: &Kernel, start: f32, length: f32) -> Kernel {
    unit(&x.sub(&k(start)).mul(&k(1. / length)))
}

// The grid id and the two jitter components are shared by every channel.
fn lights(
    x: &Kernel,
    y: &Kernel,
    noise: &Kernel,
    cell: f32,
    spread: f32,
    [jitter, strength]: [f32; 2],
) -> [Kernel; 4] {
    let col = x.div(&k(cell)).floor();
    let row = y.div(&k(cell)).floor();
    let id = col.add(&row.mul(&k(WIDTH as f32 / cell)));
    let sample = |offset| noise.at(&id.add(&k(offset)), &k(0.));
    let offset = |v: &Kernel, i: &Kernel, j| {
        v.sub(&i.mul(&k(cell)))
            .sub(&k(4.))
            .sub(&sample(j).mul(&k(spread)))
            .abs()
    };
    [
        offset(x, &col, 0.),
        offset(y, &row, jitter),
        fourth(&sample(strength)),
        id,
    ]
}

pub fn background([w, h]: [u32; 2], s: f32, lettering: &Kernel) -> Rgba {
    // The lattice samples pixel centers. Multiply by a shared exact
    // inverse scale so narrow flares stay aligned across renderers.
    let axis = |v: Kernel, extent: u32, span: usize| {
        v.sub(&k(extent as f32 * 0.5))
            .mul(&k(s.recip()))
            .add(&k(span as f32 * 0.5))
    };
    let x = &axis(Kernel::x(), w, WIDTH);
    let y = &axis(Kernel::y(), h, HEIGHT);
    let noise = DiscreteManifold::new((0..2048).map(hash).collect(), 2048, 1).kernel();
    let dx = x.sub(&k(310.));
    let dy = y.sub(&k(92.));
    let r = dx.hypot(&dy);
    let edge = |d: &Kernel| unit(&d.mul(&k(s)).add(&k(0.5)));
    let band = |lo, hi| y.ge(&k(lo)).and(&y.lt(&k(hi)));
    let [a, b, size, id] = lights(x, y, &noise, 20., 12., [200., 400.]);
    let d = a.hypot(&b);
    let stars = band(20., 120.).and(&r.gt(&k(45.)));
    let bright = size.gt(&k(0.84)).and(&id.ge(&k(48.)));
    let [u, v, shine, _] = lights(x, y, &noise, 16., 8., [300., 700.]);
    let spark = u.hypot(&v);
    let ridges = [(151., 0.041, 13.), (172., 0.026, 15.), (190., 0.055, 9.)]
        .map(|(base, f, height)| ridge().at(&x.mul(&k(f)), y).mul(&k(height)).add(&k(base)));
    let side = x.sub(&k(240.)).div(&k(240.));
    let grove = (0..3).fold(k(242.), |lowest, layer| {
        let u = x.add(&k(layer as f32 * 4.));
        let tree = u.div(&k(12.)).floor();
        let height = noise
            .at(&tree.add(&k(layer as f32 * 200.)), &k(0.))
            .mul(&k(36.))
            .add(&k(8.))
            .mul(&fourth(&side));
        let a = u.sub(&tree.mul(&k(12.))).sub(&k(6.)).abs();
        let tip = k(242.).sub(&height.mul(&k(1.45)).mul(&ramp(&a, 6., -6.)));
        lowest.min(&tip)
    });
    let bank = k(218.)
        .add(&k(1.).sub(&square(&side)).mul(&k(17.)))
        .add(&ridges[2].sub(&k(190.)).mul(&k(0.6)));

    let inside = x
        .ge(&k(0.))
        .and(&x.lt(&k(WIDTH as f32)))
        .and(&band(0., HEIGHT as f32));
    let channel = |shift: u32| {
        let ink = |rgb: u32| k(((rgb >> shift) & 255) as f32 / 255.);
        let mix = |a: &Kernel, b: &Kernel, t: Kernel| a.mul(&k(1.).sub(&t)).add(&b.mul(&t));
        let tint = |a: &Kernel, c, t| mix(a, &ink(c), t);
        let dusk = tint(&ink(0x13133c), 0x665ab2, ramp(y, 10., 92.));
        let dusk = tint(&dusk, 0xff918f, ramp(y, 88., 72.));
        let dusk = tint(&dusk, GOLD, ramp(y, 150., 45.));
        let glow = tint(&dusk, 0xff856b, square(&ramp(&r, 155., -155.)));
        let halo = tint(
            &glow,
            GOLD,
            square(&ramp(&r.sub(&k(39.)).abs(), 52., -52.)).mul(&k(0.58)),
        );
        let ring = tint(
            &halo,
            CREAM,
            unit(&k(0.6).sub(&r.sub(&k(49.)).abs().mul(&k(s))).mul(&k(0.42))),
        );
        let sun = tint(&ink(CREAM), 0xffa36f, ramp(&dy, -24., 65.));
        let sky = mix(&ring, &sun, edge(&k(39.).sub(&r)));
        let dots = tint(&sky, CREAM, edge(&size.mul(&k(0.55)).add(&k(0.25)).sub(&d)));
        let halo = tint(&dots, GOLD, square(&ramp(&d, 7., -7.)).mul(&k(0.48)));
        let twinkle = tint(&halo, CREAM, edge(&flare().at(&a, &b)));
        let sky = stars.select(&bright.select(&twinkle, &dots), &sky);
        let clouds = [
            (236., 103., 58., 1.2),
            (254., 101., 22., 3.),
            (350., 120., 59., 1.4),
            (368., 118., 31., 3.8),
            (73., 135., 86., 1.5),
            (90., 133., 37., 4.),
        ]
        .into_iter()
        .fold(sky.clone(), |color, (cx, cy, rx, ry)| {
            tint(
                &color,
                CREAM,
                mist().at(&x.sub(&k(cx)).div(&k(rx)), &y.sub(&k(cy)).div(&k(ry))),
            )
        });
        let sky = band(75., 149.).select(&clouds, &sky);
        let hills =
            ridges
                .iter()
                .zip([0xb26195, 0x664992, 0x3a316d])
                .fold(sky, |color, (ridge, c)| {
                    let h = y.sub(ridge);
                    let haze = tint(&ink(c), 0xff9c9a, ramp(&h, 0., 60.).mul(&k(0.43)));
                    mix(&color, &haze, edge(&h))
                });
        let water = tint(&ink(0x72529e), NIGHT, ramp(y, 204., 42.));
        let water = tint(&water, 0xff9e86, unit(&reflection().at(&dx, y)));
        let valley = y.ge(&k(204.)).select(&water, &hills);
        let pines = tint(
            &valley,
            0x1f1945,
            unit(&y.sub(&grove.max(&k(178.))).mul(&k(s * 0.13)).add(&k(0.5))),
        );
        let shore = tint(&pines, NIGHT, edge(&y.sub(&bank)));
        let fireflies = tint(&shore, GOLD, shine.mul(&square(&ramp(&spark, 4., -4.))));
        let fireflies = tint(&fireflies, CREAM, edge(&shine.mul(&k(0.92)).sub(&spark)));
        let landscape = band(178., 240.).select(&fireflies, &shore);
        let framed = inside.select(&landscape, &ink(0x08091b));
        let text = tint(&framed, CREAM, lettering.max(&k(0.)));
        tint(&text, 0x6bfcde, lettering.neg().max(&k(0.)))
    };
    bake_rgb([w, h], [16, 8, 0].map(channel))
}

fn bake_rgb([w, h]: [u32; 2], channels: [Kernel; 3]) -> Rgba {
    // Keep the three planes in one binding alongside labels, heights and guide.
    let lattice = pixelflow_core::Lattice::new([w, h]);
    let mut planes = Vec::with_capacity(w as usize * h as usize * 3);
    // bake samples integer indices. Scene programs sample pixel centers.
    let x_center = Kernel::x().add(&k(0.5));
    let y_center = Kernel::y().add(&k(0.5));
    for channel in channels {
        planes.extend_from_slice(lattice.bake(&channel.at(&x_center, &y_center)).buffer());
    }
    let atlas = DiscreteManifold::new(planes, w as usize, 3 * h as usize).kernel();
    let plane = |index: u32| atlas.at(Kernel::x(), Kernel::y().add(&k((index * h) as f32)));
    Rgba::new(plane(0), plane(1), plane(2), 1.)
}

// Positive coverage is cream, negative coverage is mint. The glyphs are disjoint.
pub fn lettering([width, height]: [u32; 2], s: f32, menu: &Kernel) -> (Kernel, Kernel) {
    let w = width as usize;
    let left = (width as f32 - WIDTH as f32 * s) * 0.5;
    let top = (height as f32 - HEIGHT as f32 * s) * 0.5;
    let h = (14. * s).ceil() as usize + 3;
    let mut coverage = vec![0f32; w * h * 6];
    let mut text = |x: f32, band: usize, hgt: f32, msg: &str, sign: f32| {
        strokes(msg, hgt, s, |i, j, t| {
            let a = (left + x * s).round() as usize + i;
            let b = j;
            if a < w && b < h {
                let pixel = &mut coverage[(band * h + b) * w + a];
                *pixel = *pixel * (1. - t) + sign * t;
            }
        });
    };
    text(14., 0, 10., "FOLDLIGHT", 1.);
    for (x, key, label) in [
        (15., "A/D", "HOP"),
        (87., "W/S", "BEND"),
        (166., "SPACE", "FLAT"),
        (259., "R", "RESTART"),
        (345., "L", "LIGHT"),
        (418., "O", "AO"),
    ] {
        text(x, 1, 6., key, -1.);
        text(x + key.len() as f32 * 7. + 6., 1, 6., label, 1.);
    }
    for (n, msg) in [
        "01  FIRST LIGHT",
        "02  HIGH TIDE",
        "03  AFTERGLOW",
        "DAWN REACHED   R  PLAY AGAIN",
    ]
    .iter()
    .enumerate()
    {
        let label_width = (282. * s).ceil() + 2.;
        let start = ((label_width - msg.len() as f32 * 7. * s * 8. / 6.) * 0.5) as usize;
        strokes(msg, 8., s, |i, j, t| {
            let x = ((width as f32 - label_width) * 0.5).round() as isize + (start + i) as isize;
            if (0..width as isize).contains(&x) {
                let at = ((n + 2) * h + j + 1) * w + x as usize;
                coverage[at] = coverage[at].max(t);
            }
        });
    }
    let atlas = DiscreteManifold::new(coverage, w, 6 * h).kernel();
    let read = |band: &Kernel, offset: f32| {
        let row = Kernel::y().sub(&k((top + offset * s).round()));
        let inside = row.ge(&k(0.)).and(&row.lt(&k(h as f32)));
        inside.select(
            &atlas.at(&Kernel::x(), &row.add(&band.mul(&k(h as f32)))),
            &k(0.),
        )
    };
    (
        read(&k(0.), 10.).add(&read(&k(1.), 251.)),
        read(&menu.add(&k(2.)), 11.),
    )
}

// Each pair is a point on a 4 by 6 em grid. Spaces lift the pen.
fn glyph(ch: char) -> &'static str {
    match ch {
        'A' => "062046 1444",
        'B' => "06003041423303 3344453606",
        'C' => "41100105163645",
        'D' => "06002041453606",
        'E' => "40000646 0333",
        'F' => "400006 0333",
        'G' => "41301001051636454323",
        'H' => "0006 4046 0343",
        'I' => "0040 2026 0646",
        'J' => "104045361605",
        'L' => "000646",
        'N' => "06004640",
        'O' => "103041453616050110",
        'P' => "06003041423303",
        'R' => "06003041423303 2346",
        'S' => "4030100102133344453606",
        'T' => "0040 2026",
        'W' => "0016233640",
        'Y' => "002340 2326",
        '/' => "0640",
        '0' => "103041453616050110 0541",
        '1' => "112026 0646",
        '2' => "01103041420646",
        '3' => "003041423323 3344453606",
        ' ' => "",
        _ => panic!("missing Foldlight glyph {ch}"),
    }
}
fn strokes(msg: &str, height: f32, s: f32, mut plot: impl FnMut(usize, usize, f32)) {
    let unit = height * s / 6.;
    for (n, ch) in msg.chars().enumerate() {
        let point = |ab: &[u8]| ((ab[0] - b'0') as f32 * unit, (ab[1] - b'0') as f32 * unit);
        for path in glyph(ch).split_whitespace() {
            for seg in path.as_bytes().windows(4).step_by(2) {
                let (ax, ay) = point(seg);
                let (bx, by) = point(&seg[2..]);
                let (dx, dy) = (bx - ax, by - ay);
                for j in 0..(8. * unit).ceil() as usize {
                    for i in 0..(6. * unit).ceil() as usize {
                        let x = i as f32 + 0.5 - unit - ax;
                        let y = j as f32 + 0.5 - unit - ay;
                        let t = ((x * dx + y * dy) / (dx * dx + dy * dy)).clamp(0., 1.);
                        let d = (x - dx * t).hypot(y - dy * t);
                        if d < unit * 0.53 + 0.5 {
                            plot(
                                (n as f32 * 7. * unit).round() as usize + i,
                                j,
                                (0.5 + unit * 0.53 - d).min(1.),
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn baked_planes_sample_scene_centers() {
    let color = bake_rgb([3, 2], [Kernel::x(), Kernel::y(), k(0.25)]);
    let lattice = pixelflow_core::Lattice::new([3, 2]);
    color.fold(
        &|[r, g, b, _]| {
            assert_eq!(lattice.bake(r).buffer(), &[0.5, 1.5, 2.5, 0.5, 1.5, 2.5]);
            assert_eq!(lattice.bake(g).buffer(), &[0.5, 0.5, 0.5, 1.5, 1.5, 1.5]);
            assert_eq!(lattice.bake(b).buffer(), &[0.25; 6]);
        },
        &|_, _, _| panic!("expected a single RGB table"),
    );
}
