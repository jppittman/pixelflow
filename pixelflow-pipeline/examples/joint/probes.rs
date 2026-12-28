//! Extra native training cases. Repeated predicates control distinct producers.
//! The holdback uses a different predicate and arithmetic.
use pixelflow_compiler::kernel;

kernel! {
    pub fn reed() -> f32 {
        let inside = X < Y;
        let a = if inside { X.sin() } else { (X + Y).cos() };
        let b = if inside { Y.cos() } else { (Y - X).sin() };
        a * b
    }

    pub fn echoes() -> f32 {
        let u = X * 0.09;
        let v = Y * 0.17;
        let low = (u + v).sin() < 0.25;
        let a = if low { (u * v).cos() } else { u.sin() };
        let b = if low { (u - v).sin() } else { v.cos() };
        let c = if low { u.hypot(v) } else { (u * v).sin() };
        a * b + c
    }

    pub fn aperture() -> f32 {
        let u = X - 37.0;
        let v = Y - 26.0;
        let r = u.hypot(v);
        let a = if r < 19.0 { r.cos() } else { u.sin() };
        let b = if r < 19.0 { (u * v).sin() } else { v.cos() };
        a * a + b * b
    }

    pub fn trellis() -> f32 {
        let u = X * 0.3;
        let v = Y * 0.1;
        let k = u.cos() < v.sin();
        let s = if k { (u + v).sin() } else { (u * v).cos() };
        let t = if k { (u - v).cos() } else { (u * v).sin() };
        let h = if k { u.sin() } else { v.cos() };
        let j = if k { (u * 2.0).sin() } else { (v * 3.0).cos() };
        s * h + t * j
    }

    pub fn bands() -> f32 {
        let angle = (Y + 0.5).atan2(X + 0.5);
        let side = X + Y < 67.0;
        let a = if side { (angle * 5.0).cos() } else { X.cos() };
        let b = if side { (angle * 3.0).sin() } else { Y.sin() };
        a.hypot(b)
    }

    pub fn sheet() -> f32 {
        let t = X * 0.025;
        let z = Y * 0.04;
        let top = t * t < z;
        let a = if top { (t * z).sin() } else { t.cos() };
        let b = if top { (t + z).cos() } else { z.sin() };
        (a + b) / (1.0 + a * a)
    }
}
