//! Rigid 2D frames for composing coordinate fields.
use pixelflow_core::{Kernel, KernelFn};

/// Pull a sample back by an angle in radians about the origin.
#[must_use]
pub fn rotate(x: &Kernel, y: &Kernel, angle: Kernel) -> [Kernel; 2] {
    let a = angle.cos();
    let b = angle.sin();
    [x.mul(&a).add(&y.mul(&b)), y.mul(&a).sub(&x.mul(&b))]
}

/// A rigid map from a shared rest drawing into the sampling plane.
/// Forward composition places pivots and sockets once per pose when
/// their inputs are uniform. Only the inverse map depends on the sample.
pub struct Space<'a> {
    sample: [&'a Kernel; 2],
    origin: [Kernel; 2],
    pivot: [f32; 2],
    angle: Kernel,
}

impl<'a> Space<'a> {
    /// Place the rest pivot at the given origin with a rotation in radians.
    #[must_use]
    pub fn root(
        sample: [&'a Kernel; 2],
        origin: [Kernel; 2],
        pivot: [f32; 2],
        angle: Kernel,
    ) -> Self {
        Self {
            sample,
            origin,
            pivot,
            angle,
        }
    }

    /// Map a fixed point of the drawing into the sampling plane.
    #[must_use]
    pub fn point(&self, [x, y]: [f32; 2]) -> [Kernel; 2] {
        let [u, v] = rotate(
            &Kernel::constant(x - self.pivot[0]),
            &Kernel::constant(y - self.pivot[1]),
            self.angle.neg(),
        );
        [self.origin[0].add(&u), self.origin[1].add(&v)]
    }

    /// Add a relative rotation around a pivot in the original drawing.
    #[must_use]
    pub fn joint(&self, pivot: [f32; 2], angle: Kernel) -> Self {
        Self {
            sample: self.sample,
            origin: self.point(pivot),
            pivot,
            angle: self.angle.add(&angle),
        }
    }

    /// Map sampling-plane coordinates into the rest drawing.
    pub fn inverse(&self) -> KernelFn<2, impl Fn([Kernel; 2]) -> [Kernel; 2] + '_> {
        KernelFn::new(move |[x, y]: [Kernel; 2]| {
            let [u, v] = rotate(
                &x.sub(&self.origin[0]),
                &y.sub(&self.origin[1]),
                self.angle.clone(),
            );
            [
                u.add(&Kernel::constant(self.pivot[0])),
                v.add(&Kernel::constant(self.pivot[1])),
            ]
        })
    }

    /// Pull a local drawing through the joint at the current sample.
    pub fn sample<T>(&self, drawing: KernelFn<2, impl Fn([Kernel; 2]) -> T>) -> T {
        drawing
            .at(self.inverse())
            .apply(self.sample.map(Clone::clone))
    }

    /// Recover drawing coordinates under the current sample.
    #[must_use]
    pub fn local(&self) -> [Kernel; 2] {
        self.inverse().apply(self.sample.map(Clone::clone))
    }

    /// Accumulated orientation in radians.
    #[must_use]
    pub fn angle(&self) -> &Kernel {
        &self.angle
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_core::Lattice;
    #[test]
    fn attachment_follows_both_joints_and_samples_round_trip() {
        let [x, y] = [Kernel::x(), Kernel::y()];
        let parent = Space {
            sample: [&x, &y],
            origin: [Kernel::constant(40.), Kernel::constant(70.)],
            pivot: [0., 0.],
            angle: Kernel::constant(0.),
        };
        let turn = Kernel::constant(std::f32::consts::FRAC_PI_2);
        let shoulder = parent.joint([10., 10.], turn.clone());
        let elbow = shoulder.joint([20., 10.], turn);
        let [px, py] = elbow
            .point([25., 10.])
            .map(|f| Lattice::eval_at(&f, 0., 0.));
        assert!((px - 45.).abs() < 0.001 && (py - 90.).abs() < 0.001);
        let [u, v] = elbow.local().map(|f| Lattice::eval_at(&f, px, py));
        assert!((u - 25.).abs() < 0.001 && (v - 10.).abs() < 0.001);
    }
}
