//! Experimental coverage under a change of coordinates. Keep the original
//! controls because an edge parallel to the local x-axis can contribute
//! after rotation, and either axis can gain an interior extremum.
use super::{Rise, RisingArc, SignedArea, constant as k, coverage, row_at};
use crate::vector::outline::{Outline, Segment};
use pixelflow_core::{DiscreteManifold, Kernel, Monoid};

/// Filter an outline through the pixel footprint derived from the two
/// local coordinates. Supply coordinates at pixel centers, before filtering.
/// For nonsingular affine maps this uses the full transformed square.
/// Smooth nonlinear maps use their tangent at each sample. The caller must
/// provide a differentiable, locally invertible map over the drawing.
#[must_use]
pub fn coverage_at(outline: &Outline, [u, v]: [&Kernel; 2]) -> Kernel {
    let Some([left, top, right, bottom]) = outline.bounds() else {
        return k(0.);
    };
    let mut rows = Vec::new();
    for segment in outline.segments() {
        let p = segment.from();
        let q = segment.to();
        if p == q {
            continue;
        }
        let (step, bend) = match segment {
            Segment::Line { .. } => ([(q[0] - p[0]) * 0.5, (q[1] - p[1]) * 0.5], [0., 0.]),
            Segment::Quad { control, .. } => {
                let step = [control[0] - p[0], control[1] - p[1]];
                (
                    step,
                    [q[0] - control[0] - step[0], q[1] - control[1] - step[1]],
                )
            }
        };
        // Only the starting point translates. In particular the extrema
        // of an affine image depend on the linear part alone.
        rows.extend([p[0], p[1], step[0], step[1], bend[0], bend[1]]);
    }
    if rows.is_empty() {
        return k(0.);
    }
    let count = rows.len() / 6;
    let table = DiscreteManifold::new(rows, 6, count).kernel();
    let [a, b, c, d] = [u.dx(), u.dy(), v.dx(), v.dy()];
    let reaches = |p: &Kernel, lo, hi, dx: &Kernel, dy: &Kernel| {
        let radius = dx.abs().add(&dy.abs()).mul(&k(0.5));
        p.ge(&k(lo).sub(&radius)).and(&p.le(&k(hi).add(&radius)))
    };
    let inside = reaches(u, left, right, &a, &b).and(&reaches(v, top, bottom, &c, &d));
    // J maps screen offsets to local offsets. Apply its inverse to the
    // controls relative to the sample, putting the pixel at (0,0).
    let det = a.mul(&d).sub(&b.mul(&c));
    let inv = k(1.).div(&det);
    let area = Kernel::over(
        Monoid::SUM,
        0..u32::try_from(count).expect("too many segments"),
        |i| {
            let row = row_at(&table, i);
            let project = |x: Kernel, y: Kernel| {
                [
                    d.mul(&x).sub(&b.mul(&y)).mul(&inv),
                    a.mul(&y).sub(&c.mul(&x)).mul(&inv),
                ]
            };
            let [x0, y0] = project(row(0).sub(u), row(1).sub(v));
            let [x1, y1] = project(row(2), row(3));
            let [x2, y2] = project(row(4), row(5));
            let x = Axis::new(x0, x1, x2);
            let y = Axis::new(y0, y1, y2);
            let tx = x.turn();
            let ty = y.turn();
            let first = tx.min(&ty);
            let last = tx.max(&ty);
            let piece = |s: &Kernel, t: &Kernel| {
                let [ax, bx, cx] = x.section(s, t);
                let [ay, by, cy] = y.section(s, t);
                let backwards = cx.lt(&ax);
                let direction = cy.lt(&ay).select(-1., 1.);
                let reflect = backwards.select(direction.neg(), &direction);
                let start = backwards.select(&cy, &ay).mul(&reflect);
                let end = backwards.select(&ay, &cy).mul(&reflect);
                let middle = by.mul(&reflect);
                let arc = RisingArc {
                    x0: ax.min(&cx),
                    y0: start.clone(),
                    x: Rise::certified([bx.sub(&ax.min(&cx)), ax.max(&cx).sub(&bx)]),
                    y: Rise::certified([middle.sub(&start), end.sub(&middle)]),
                };
                let visible = start
                    .lt(&k(0.5))
                    .and(&end.gt(&k(-0.5)))
                    .and(&end.gt(&start));
                visible.select(direction.mul(&arc.pixel_area([k(0.), k(0.)])), 0.)
            };
            let first_piece = piece(&k(0.), &first);
            let middle = last.gt(&first).select(piece(&first, &last), 0.);
            let tail = last.lt(&k(1.)).select(piece(&last, &k(1.)), 0.);
            first_piece.add(&middle).add(&tail)
        },
    );
    inside.select(coverage(&SignedArea(area)), 0.)
}

/// One projected component p + 2·step·t + bend·t².
struct Axis {
    p: Kernel,
    step: Kernel,
    bend: Kernel,
}
impl Axis {
    fn new(p: Kernel, step: Kernel, bend: Kernel) -> Self {
        Self { p, step, bend }
    }
    fn turn(&self) -> Kernel {
        let turns = self.step.mul(&self.step.add(&self.bend)).lt(&k(0.));
        let denom = turns.select(&self.bend, 1.);
        turns.select(self.step.neg().div(&denom), 1.)
    }
    fn at(&self, t: &Kernel) -> Kernel {
        self.p
            .add(&t.mul(&self.step.add(&self.step).add(&t.mul(&self.bend))))
    }
    fn section(&self, s: &Kernel, t: &Kernel) -> [Kernel; 3] {
        let p = self.at(s);
        let control = p.add(&t.sub(s).mul(&self.step.add(&self.bend.mul(s))));
        [p, control, self.at(t)]
    }
}
