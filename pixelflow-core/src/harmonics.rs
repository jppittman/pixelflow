//! Real spherical harmonics shared by lighting and harmonic feature maps.
//! Positive x,y,z convention, ordered by l*l + l + m.
use crate::Kernel;
/// Cartesian real SH polynomial factors through degree three.
pub const SH_NORM: [[f32; 7]; 4] = [
    // l=0
    [0.282_094_8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    // l=1
    [0.488_602_5, 0.488_602_5, 0.0, 0.0, 0.0, 0.0, 0.0],
    // l=2
    [0.315_391_57, 1.092_548_4, 0.546_274_2, 0.0, 0.0, 0.0, 0.0],
    // l=3
    [
        0.373_176_33,
        0.457_045_8,
        1.445_305_8,
        0.590_043_6,
        0.0,
        0.0,
        0.0,
    ],
];

/// Spherical harmonic coefficient vector for the band with `NUM_COEFFS` =
/// (L+1) squared coefficients: the compressed representation that makes
/// irradiance O(n).
#[derive(Clone, Debug)]
pub struct ShCoeffs<const NUM_COEFFS: usize> {
    /// Coefficients indexed as `[l*l + l + m]` for l in [0, L], m in [-l, l].
    pub coeffs: [f32; NUM_COEFFS],
}

impl<const NUM_COEFFS: usize> ShCoeffs<NUM_COEFFS> {
    /// Create zero coefficients.
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            coeffs: [0.0; NUM_COEFFS],
        }
    }

    /// Coefficient index for `(l, m)`.
    #[inline(always)]
    #[must_use]
    pub const fn index(l: usize, m: i32) -> usize {
        assert!(
            (m.unsigned_abs() as usize) <= l,
            "SH order outside its band"
        );
        let index = (l * l + l)
            .checked_add_signed(m as isize)
            .expect("SH index overflow");
        assert!(index < NUM_COEFFS, "SH band outside coefficient vector");
        index
    }

    /// Dot product with another SH vector -- the integral over the sphere.
    #[inline(always)]
    #[must_use]
    pub fn dot(&self, other: &Self) -> f32 {
        let mut sum = 0.0;
        for i in 0..NUM_COEFFS {
            sum += self.coeffs[i] * other.coeffs[i];
        }
        sum
    }
}

/// Second-order SH coefficients (9 coefficients, diffuse lighting).
pub type Sh2 = ShCoeffs<9>;

/// Projects coordinates into spherical harmonic feature space.
///
/// This manifold transforms (x, y, z) directions into SH coefficient vectors,
/// serving as the feature map φ for harmonic attention.
pub struct ShFeatureMap<const NUM_COEFFS: usize>;

impl ShFeatureMap<9> {
    /// The SH feature map at a direction, as nine kernels.
    ///
    /// The direction is normalized inside the kernel, so a caller may hand in
    /// the coordinate kernels (`Kernel::x()` and friends) or any computed
    /// direction. The nine share one normalization -- hash-consing folds the
    /// repeated subexpression before the backend ever sees it.
    #[must_use]
    pub fn project(x: &Kernel, y: &Kernel, z: &Kernel) -> [Kernel; 9] {
        let inv_r = x.mul(x).add(&y.mul(y)).add(&z.mul(z)).rsqrt();
        let nx = x.mul(&inv_r);
        let ny = y.mul(&inv_r);
        let nz = z.mul(&inv_r);

        Self::unit([nx, ny, nz])
    }

    /// Evaluate without renormalizing an already unit-length direction.
    #[must_use]
    pub fn unit([nx, ny, nz]: [Kernel; 3]) -> [Kernel; 9] {
        let k = Kernel::constant;
        [
            // l=0
            k(SH_NORM[0][0]),
            // l=1
            k(SH_NORM[1][1]).mul(&ny),
            k(SH_NORM[1][0]).mul(&nz),
            k(SH_NORM[1][1]).mul(&nx),
            // l=2
            k(SH_NORM[2][1]).mul(&nx).mul(&ny),
            k(SH_NORM[2][1]).mul(&ny).mul(&nz),
            k(SH_NORM[2][0]).mul(&k(3.0).mul(&nz).mul(&nz).sub(&k(1.0))),
            k(SH_NORM[2][1]).mul(&nx).mul(&nz),
            k(SH_NORM[2][2]).mul(&nx.mul(&nx).sub(&ny.mul(&ny))),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_orders_are_contiguous() {
        let indices: alloc::vec::Vec<_> = (0..=2)
            .flat_map(|l: i32| (-l..=l).map(move |m| Sh2::index(l as usize, m)))
            .collect();
        assert_eq!(indices, [0, 1, 2, 3, 4, 5, 6, 7, 8]);
    }
}
