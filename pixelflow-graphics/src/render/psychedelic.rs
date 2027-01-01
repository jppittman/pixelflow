//! Shared demo field for the renderer and compiler benchmarks.
use pixelflow_core::{Kernel, Uniform};

fn k(v: f32) -> Kernel {
    Kernel::constant(v)
}

/// One colour channel over a `[width, height]` viewport. The `y` weight is
/// the only thing that separates the three; everything else is shared, so the
/// e-graph sees it once.
fn channel_expr([width, height]: [&Kernel; 2], y_weight: f32, time: Uniform) -> Kernel {
    let scale = k(2.0).div(height);
    let x = Kernel::x().sub(&width.mul(&k(0.5))).mul(&scale);
    let y = height.mul(&k(0.5)).sub(&Kernel::y()).mul(&scale);
    let time = time.kernel();

    let r_sq = x.mul(&x).add(&y.mul(&y));
    let radial = r_sq.sub(&k(0.7)).abs();

    let swirl_scale = k(1.0).sub(&radial).mul(&k(5.0));
    let vx = x.mul(&swirl_scale);
    let vy = y.mul(&swirl_scale);

    let phase = time.mul(&k(0.5));
    let sin_w03 = time.mul(&k(0.3)).sin();
    let sin_w20 = time.mul(&k(2.0)).sin();

    let vxp = vx.add(&phase);
    let swirl = vxp
        .sin()
        .add(&k(1.0))
        .mul(&vxp.sub(&vy.add(&phase.mul(&k(0.7)))).abs())
        .mul(&k(0.2))
        .add(&k(0.001));

    let pulse = k(1.0).add(&sin_w20.mul(&k(0.1)));
    let radial_factor = radial.mul(&k(-4.0)).mul(&pulse).exp();

    let raw = y
        .mul(&k(y_weight))
        .add(&sin_w03.mul(&k(0.2)))
        .exp()
        .mul(&radial_factor)
        .div(&swirl);
    raw.div(&raw.abs().add(&k(1.0))).add(&k(1.0)).mul(&k(0.5))
}

/// RGBA channels at pixel coordinates with a shared clock.
#[must_use]
pub fn channels(width: u32, height: u32, time: Uniform) -> [Kernel; 4] {
    let (w, h) = (k(width as f32), k(height as f32));
    [
        channel_expr([&w, &h], 1.0, time),
        channel_expr([&w, &h], -1.0, time),
        channel_expr([&w, &h], -2.0, time),
        k(1.0),
    ]
}

/// RGBA channels parameterized by runtime `[width, height]` viewport uniforms
/// so window resizes reschedule without recompiling.
#[must_use]
pub fn channels_for_viewport(extent: [Uniform; 2], time: Uniform) -> [Kernel; 4] {
    let [w, h] = extent.map(Uniform::kernel);
    [
        channel_expr([&w, &h], 1.0, time),
        channel_expr([&w, &h], -1.0, time),
        channel_expr([&w, &h], -2.0, time),
        k(1.0),
    ]
}
