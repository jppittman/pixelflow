//! Dynamic packed scenes. Each uses a single changing time input. The final
//! two cases are validation only. None use a shader evaluation fixture.
use pixelflow_compiler::kernel;
use pixelflow_core::{Kernel, Uniform};
use pixelflow_graphics::colors::Rgba;

pub(super) const CASES: &[&str] = &[
    "large/lanterns",
    "large/brass_mesh",
    "large/glass_beads",
    "large/rain_pool",
    "large/neon_traces",
    "large/cloth",
    "large/solar_dial",
    "large/foil",
    "large/echo_chamber",
    "large/etched_tiles",
];

// Distinct local shapes. X and Y are offsets from the moving emitter.
// The host builds different reduction bodies, never a switch on a pixel.
fn profile(which: usize) -> Kernel {
    match which {
        0 => kernel!(|| 1.0 / (1.0 + 0.12 * X * X + 0.3 * Y * Y)),
        1 => kernel!(|| (1.0 - (X.abs() + Y.abs() - 3.5).abs()).max(0.0)),
        2 => kernel!(|| (1.0 - 0.042 * (X * X + Y * Y)).max(0.0).sqrt()),
        3 => kernel!(|| {
            let r = X.hypot(Y);
            (0.5 + 0.5 * (r * 1.7).cos()) / (1.0 + 0.02 * r * r)
        }),
        4 => kernel!(|| {
            let h = (X * 0.2).sin() * 2.0 - Y;
            1.0 / (1.0 + h * h + X * X * 0.015)
        }),
        5 => kernel!(|| {
            let d = X.abs().min(Y.abs());
            (1.0 - d).max(0.0) * (1.0 - X.abs().max(Y.abs()) * 0.085).max(0.0)
        }),
        6 => kernel!(|| {
            let d = (X.abs() - 0.15 * Y.abs()).abs();
            1.0 / (1.0 + d * 3.0 + 0.07 * Y * Y)
        }),
        7 => kernel!(|| {
            let v = X * 0.3 + Y * 0.6;
            let s = 0.5 + 0.5 * (v + Y.sin()).cos();
            s * s / (1.0 + X.abs().max(Y.abs()) * 0.25)
        }),
        8 => kernel!(|| {
            let r = X.hypot(Y);
            (1.0 - (r - 4.0).abs()).max(0.0) + 0.5 / (1.0 + r)
        }),
        9 => kernel!(|| {
            let d = (X + Y).abs().max((Y - X).abs() * 0.6);
            (1.0 - (d - 5.0).abs() * 2.0).max(0.0)
        }),
        _ => panic!("unknown packed training scene {which}"),
    }
}

pub(super) fn scene(which: usize) -> (Rgba, Uniform) {
    let shape = profile(which);
    let k = Kernel::constant;
    let t = Uniform::new(0.0);
    let u = t.kernel();
    let x = Kernel::x().sub(&k(32.0));
    let y = Kernel::y().sub(&k(16.0));
    let f = which as f32;
    let speed = u.mul(&k(1.2 + f * 0.15));
    let a = x.mul(&k(0.16)).add(&speed).sin();
    let b = y.mul(&k(0.33)).sub(&speed).cos();
    let (s, v) = match which % 3 {
        0 => (x.add(&b), y.add(&a)),
        1 => (x.add(&y.mul(&k(0.35))), y.sub(&a.mul(&k(2.5)))),
        _ => (x.sub(&a.mul(&b)), y.add(&b.mul(&a.add(&speed)))),
    };

    // One cheap index expression competes with two much more expensive
    // projections. The two moving layers share a phase but have different
    // bounds. One layer also has a reader at a reflected coordinate.
    let stripe = Kernel::min_over(9 + which as u32, |i| {
        let center = i.mul(&k(4.0)).sub(&k(18.0));
        let d = if which.is_multiple_of(2) {
            s.sub(&center)
        } else {
            v.sub(&center)
        };
        d.abs()
    });
    let contour = k(1.0).div(&stripe.mul(&stripe).add(&k(1.0)));
    let layer = |n: u32, scale: f32| {
        let body = |i: &Kernel| {
            let theta = i.mul(&k(2.399_963)).add(&speed);
            let r = i.add(&k(0.5)).sqrt().mul(&k(scale));
            let wobble = theta.mul(&k(1.6 + 0.1 * f)).sin();
            let radial = r.add(&wobble);
            let cx = theta.cos().mul(&radial).mul(&k(1.65));
            let cy = theta.sin().mul(&radial);
            let dx = s.sub(&cx);
            let dy = v.sub(&cy);
            let c = theta.mul(&k(0.4)).cos();
            let h = theta.mul(&k(0.4)).sin();
            let p = dx.mul(&c).add(&dy.mul(&h));
            let q = dy.mul(&c).sub(&dx.mul(&h));
            let mask = shape.at(&p, &q);
            mask.mul(&wobble.mul(&k(0.24)).add(&k(0.72)))
        };
        if which.is_multiple_of(2) {
            Kernel::max_over(n, body)
        } else {
            let sum = Kernel::sum_over(n, body);
            sum.div(&sum.add(&k(1.0)))
        }
    };
    let front = layer(13 + which as u32, 3.5).by_ref();
    let rear = layer(23 + 2 * which as u32, 2.2);
    let reflection = front.at(Kernel::x().add(&a.mul(&k(1.5))), k(32.0).sub(&Kernel::y()));
    let gate = match which % 4 {
        0 => u.lt(&k(0.375)),
        1 => y.lt(&a.mul(&k(4.0))),
        2 => contour.lt(&k(0.45)),
        _ => u.lt(&k(0.125)).select(k(1.0), a.clone()).lt(&b),
    };
    let sheen = gate.select(rear, reflection);
    let light = front.mul(&k(0.6)).add(&sheen.mul(&k(0.4)));

    // Layered interference. Each octave reads the previous band and the
    // same illumination field. Preserve the common edges across channels.
    let mut texture = a.mul(&b);
    for octave in 0..(4 + which % 3) {
        let band = k(0.18 * (1 + octave) as f32);
        let phase = texture.add(&light).add(&speed);
        let lx = s.mul(&band).add(&phase).sin();
        let ly = v.mul(&band).sub(&phase).cos();
        texture = lx.mul(&ly).mul(&k(0.65)).add(&texture.mul(&k(0.35)));
    }
    let grain = texture.mul(&k(0.5)).add(&k(0.5));
    let rim = contour.mul(&grain);
    let red = light.mul(&k(0.7)).add(&rim.mul(&k(0.3)));
    let green = sheen.mul(&k(0.55)).add(&grain.mul(&k(0.45)));
    let blue = front
        .mul(&k(0.45))
        .add(&red.mul(&k(0.25)))
        .add(&contour.mul(&k(0.3)));
    (Rgba::new(red, green, blue, 1.0), t)
}
