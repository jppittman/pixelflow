//! Ordered quadratic contours and pigment fields in a joint's bind coordinates.
use super::{Kernel, Rgba, k, shift, unit};
use pixelflow_graphics::vector::{Affine, Contour, Outline, Segment};

type Point = [f32; 2];
type Color = [f32; 3];
type Words<'a> = std::str::SplitWhitespace<'a>;
fn num(w: &mut Words<'_>) -> f32 {
    let value: f32 = w
        .next()
        .expect("missing number")
        .parse()
        .expect("invalid number");
    assert!(value.is_finite(), "nonfinite coordinate");
    value
}
fn point(w: &mut Words<'_>) -> Point {
    [num(w), num(w)]
}
fn rgb(w: &mut Words<'_>) -> Color {
    let s = w.next().expect("missing color");
    assert_eq!(s.len(), 6);
    std::array::from_fn(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).expect("bad RGB") as f32)
}
enum Brush {
    Solid(Color),
    Linear(Point, Point),
    Radial(Point, f32),
}
pub(super) struct Paint {
    instance: Option<(String, Affine)>,
    bounds: [f32; 4],
    opacity: f32,
    brush: Brush,
    stops: Vec<(f32, Color)>,
    path: Outline,
}
impl Paint {
    fn read(w: &mut Words<'_>) -> Self {
        let opacity = num(w);
        assert!((0.0..=1.0).contains(&opacity), "opacity out of range");
        let bounds = std::array::from_fn(|_| num(w));
        let brush = match w.next().unwrap() {
            "solid" => Brush::Solid(rgb(w)),
            "linearGradient" => Brush::Linear(point(w), point(w)),
            "radialGradient" => Brush::Radial(point(w), num(w)),
            x => panic!("unhandled brush {x}"),
        };
        let stops = match brush {
            Brush::Solid(_) => Vec::new(),
            _ => {
                let count = w.next().unwrap().parse::<usize>().unwrap();
                let stops: Vec<_> = (0..count).map(|_| (num(w), rgb(w))).collect();
                assert!(stops.len() >= 2 && stops.windows(2).all(|s| s[0].0 < s[1].0));
                stops
            }
        };
        Self {
            instance: None,
            bounds,
            opacity,
            brush,
            stops,
            path: Outline::default(),
        }
    }
}
fn close(paints: &mut [Paint], segments: &mut Vec<Segment>) {
    if segments.is_empty() {
        return;
    }
    let from = segments.last().unwrap().to();
    let to = segments[0].from();
    if from != to {
        segments.push(Segment::Line { from, to });
    }
    paints
        .last_mut()
        .unwrap()
        .path
        .contours
        .push(Contour::new(std::mem::take(segments)).expect("discontinuous path"));
}
pub(super) fn read(source: &str) -> Vec<Paint> {
    let mut lines = source.lines();
    assert!(matches!(
        lines.next(),
        Some("canvas 1254 1254" | "canvas 280 320")
    ));
    let mut paints = Vec::new();
    let mut segments = Vec::new();
    let mut cursor = None;
    for line in lines {
        let mut w = line.split_whitespace();
        let op = w.next().unwrap();
        if matches!(op, "paint" | "M" | "Z" | "place") {
            close(&mut paints, &mut segments);
        }
        match op {
            "place" => {
                let id = w.next().expect("missing motif id").to_owned();
                let [a, b, c, d, x, y] = std::array::from_fn(|_| num(&mut w));
                let det = a * d - b * c;
                assert!(det.is_finite() && det != 0., "singular placement {id}");
                // SVG supplies the forward map in column order. Pull the
                // sample back into the drawing for both pigment and coverage.
                let inverse = Affine([d, -c, -b, a, c * y - d * x, b * x - a * y].map(|n| n / det));
                let ink = paints.last_mut().expect("placement without a paint");
                assert!(ink.instance.is_none(), "duplicate placement");
                ink.instance = Some((id, inverse));
                cursor = None;
            }
            "paint" => {
                paints.push(Paint::read(&mut w));
                cursor = None;
            }
            "M" => cursor = Some(point(&mut w)),
            "Z" => cursor = None,
            "L" | "Q" => {
                let from = cursor.expect("missing move");
                let control = (op == "Q").then(|| point(&mut w));
                let to = point(&mut w);
                segments.push(match control {
                    Some(control) => Segment::Quad { from, control, to },
                    None => Segment::Line { from, to },
                });
                cursor = Some(to);
            }
            _ => panic!("unknown path op {op}"),
        }
        assert!(w.next().is_none(), "unparsed field {line}");
    }
    close(&mut paints, &mut segments);
    assert!(!paints.is_empty() && paints.iter().all(|p| !p.path.is_empty()));
    paints
}
fn color_field(rgb: Color) -> Rgba {
    Rgba::from(rgb.map(|channel| channel as u8))
}
impl Paint {
    fn material(&self, [x, y]: [&Kernel; 2]) -> Rgba {
        if let Brush::Solid(c) = self.brush {
            return color_field(c);
        }
        let [left, top, w, h] = self.bounds;
        let u = shift(x, left).div(&k(w));
        let v = shift(y, top).div(&k(h));
        let t = match self.brush {
            Brush::Solid(_) => unreachable!(),
            Brush::Linear([a, b], [c, d]) => shift(&u, a)
                .mul(&k(c - a))
                .add(&shift(&v, b).mul(&k(d - b)))
                .div(&k((c - a).powi(2) + (d - b).powi(2))),
            Brush::Radial([a, b], radius) => shift(&u, a).hypot(&shift(&v, b)).div(&k(radius)),
        };
        self.stops
            .windows(2)
            .fold(color_field(self.stops[0].1), |back, pair| {
                let (lo, _) = pair[0];
                let (hi, c) = pair[1];
                color_field(c).mix(unit(shift(&t, lo).div(&k(hi - lo))), &back)
            })
    }
}

pub(super) fn painting(paints: &[Paint], z: f32, origin: [f32; 2], back: Rgba) -> Rgba {
    let placement = Affine([z, 0., 0., z, -origin[0] * z, -origin[1] * z]);
    let source =
        core::array::from_fn(|i| [Kernel::x(), Kernel::y()][i].div(&k(z)).add(&k(origin[i])));
    let mut motifs = std::collections::HashMap::new();
    paints.iter().fold(back, |back, paint| {
        if let Some((id, Affine([a, b, c, d, x, y]))) = &paint.instance {
            let (path, mask) = motifs
                .entry(id)
                .or_insert_with(|| (&paint.path, footprint(&paint.path)));
            assert_eq!(*path, &paint.path, "conflicting definitions of {id}");
            let axis = |m, n, t| source[0].mul(&k(m)).add(&source[1].mul(&k(n))).add(&k(t));
            let (u, v) = (axis(*a, *b, *x), axis(*c, *d, *y));
            let color = paint.material([&Kernel::x(), &Kernel::y()]).at(&u, &v);
            return color.mix(mask.at([&u, &v]).mul(&k(paint.opacity)), &back);
        }
        let mask = plain(&paint.path.transformed(placement));
        paint
            .material(source.each_ref())
            .mix(mask.mul(&k(paint.opacity)), &back)
    })
}
fn plain(path: &Outline) -> Kernel {
    pixelflow_graphics::vector::loop_blinn::glyph(path).kernel()
}
fn footprint(path: &Outline) -> Kernel {
    pixelflow_graphics::vector::coverage_at(path, [&Kernel::x(), &Kernel::y()])
}
