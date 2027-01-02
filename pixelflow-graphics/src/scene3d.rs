//! # Color composition for 2-D and 3-D scenes
//!
//! A material returns an [`Rgba`]. Use [`Rgba::mix`] for fractional coverage
//! and [`Rgba::select`] for a region where one entire color wins. A blend
//! reads each input in channels. A choice reaching the packer directly
//! selects between whole words. A ray [`Hit`] and
//! an [SDF surface](crate::sdf::Surface) use the same color algebra.
//!
//! ## Analytic 3-D geometry
//!
//! Every geometry here is **analytic**: a ray's `t` is a closed form — the
//! sphere's quadratic, the plane's division — so a scene is one expression,
//! not a loop. There is no ray march and nothing is unrolled; if a scene ever
//! needs one, it is `n` steps in an ordinary Rust `for` at construction time,
//! and still a DAG when it gets here.
//!
//! The three layers the old jet tier named are still here, but they are
//! functions rather than types:
//!
//! 1. **Ray** — [`Ray::through_screen`] turns the pixel coordinate into a unit
//!    direction. The observer is fixed at the origin (AGENTS.md's Fixed
//!    Observer), so a ray *is* its direction and a reflected ray is another
//!    direction from the same origin: the world seen in a mirror is the world
//!    seen along `R`, which is what the jet tier computed too.
//! 2. **Geometry** — [`Sphere::hit`] / [`Plane::hit`] solve for `t` and return
//!    a [`Hit`]: where the ray meets the surface, the outward normal there,
//!    and the mask saying whether it did at all.
//! 3. **Material** — [`checker`], [`sky`], [`Rgba::opaque_gray`]: four channel
//!    kernels in `[0, 1]`, which is all a colour ever is. [`Hit::select`]
//!    chooses material or background as ONE node over the whole colour, and
//!    nesting those choices is occlusion, exactly as before.
//!
//! ## Antialiasing is the calculus, not a heuristic
//!
//! A pixel's footprint on a surface is `∂P/∂X` and `∂P/∂Y`, and
//! [`Kernel::dx`]/[`Kernel::dy`] differentiate the whole expression
//! symbolically — through the screen mapping, the intersection, and the
//! reflection — so [`Hit::footprint`] is exact wherever the surface is
//! differentiable. The jet tier could not do that through a reflection (dual
//! numbers there were not trusted) and multiplied the normal's derivatives by
//! a hand-tuned `2/|cos θ|` instead; nothing here needs that, and the `dz`
//! term it carried drops out because a screen has two axes.
//!
//! ## Sharing
//!
//! `Kernel` has no let-binding: every combinator splices its operands, so
//! naming a subexpression twice writes it twice. Where that matters — a
//! material sampled at a hit point that is itself a large expression — the
//! piece is built over the coordinate slots and precomposed once with
//! [`Kernel::at`], which splices each argument exactly once and rewires every
//! use of it. What survives to the compiler as four *separate* channels is
//! shared back by the e-graph, which hash-conses the four copies of the
//! geometry into one — the four leaves of one [`Rgba`], never four copies of a
//! choice, which is the distinction the tree exists to keep.

pub use crate::colors::Rgba;
use crate::coord::Map;
use crate::unit::Unit;
use pixelflow_core::Kernel;

#[expect(
    clippy::too_many_arguments,
    reason = "kernel! lowers each parameter to one scalar field of the program"
)]
mod fields {
    use pixelflow_compiler::kernel;

    kernel! {
        /// A 2-D pinhole projection `(dx / dz, dy / dz)` onto `z = 1`.
        pub struct Pin2 {
            pub u: f32,
            pub v: f32,
        }

        /// A 3-D vector `(x, y, z)` returned by analytic ray/normal kernels.
        pub struct Vec3 {
            pub x: f32,
            pub y: f32,
            pub z: f32,
        }

        /// Project ray `(dx, dy, dz)` onto the canonical `z = 1` plane,
        /// guarding `dz` away from zero while preserving its sign.
        pub fn pinhole_proj(
            dx: impl Fn(f32, f32) -> f32,
            dy: impl Fn(f32, f32) -> f32,
            dz: impl Fn(f32, f32) -> f32,
        ) -> Pin2 {
            let z = dz(X, Y);
            let safe_z = if z >= 0.0 { z.max(1e-6) } else { z.min(-1e-6) };
            Pin2 {
                u: dx(X, Y) / safe_z,
                v: dy(X, Y) / safe_z,
            }
        }

        /// Snell's law refraction with total-internal-reflection fallback to
        /// Householder reflection so the output is always a finite unit ray.
        pub fn refract_ray(
            dx: impl Fn(f32, f32) -> f32,
            dy: impl Fn(f32, f32) -> f32,
            dz: impl Fn(f32, f32) -> f32,
            nx: impl Fn(f32, f32) -> f32,
            ny: impl Fn(f32, f32) -> f32,
            nz: impl Fn(f32, f32) -> f32,
            eta: impl Fn(f32, f32) -> f32,
        ) -> Vec3 {
            let rx = dx(X, Y);
            let ry = dy(X, Y);
            let rz = dz(X, Y);
            let ux = nx(X, Y);
            let uy = ny(X, Y);
            let uz = nz(X, Y);
            let e = eta(X, Y);

            let d_dot_n = rx * ux + ry * uy + rz * uz;
            let k = 1.0 - e * e * (1.0 - d_dot_n * d_dot_n);
            let tir = k < 0.0;

            let cos_t = k.max(0.0).sqrt();
            let oriented = if d_dot_n <= 0.0 { cos_t } else { -cos_t };
            let refract_n = e * d_dot_n + oriented;
            let reflect_n = 2.0 * d_dot_n;

            Vec3 {
                x: if tir { rx - reflect_n * ux } else { e * rx - refract_n * ux },
                y: if tir { ry - reflect_n * uy } else { e * ry - refract_n * uy },
                z: if tir { rz - reflect_n * uz } else { e * rz - refract_n * uz },
            }
        }

        /// Physical perturbed unit normal `normalize(-∂h/∂x_world, 1, -∂h/∂z_world)`
        /// via the exact 2×2 inverse Jacobian from screen `(X, Y)` to floor `(fx, fz)`.
        pub fn height_normal_vec3(
            hx: impl Fn(f32, f32) -> f32,
            hy: impl Fn(f32, f32) -> f32,
            dfx_dx: impl Fn(f32, f32) -> f32,
            dfx_dy: impl Fn(f32, f32) -> f32,
            dfz_dx: impl Fn(f32, f32) -> f32,
            dfz_dy: impl Fn(f32, f32) -> f32,
        ) -> Vec3 {
            let dhx = hx(X, Y);
            let dhy = hy(X, Y);
            let a = dfx_dx(X, Y);
            let b = dfz_dx(X, Y);
            let c = dfx_dy(X, Y);
            let d = dfz_dy(X, Y);
            let det = a * d - b * c;
            let active = (det.abs() > 1e-12) & ((dhx != 0.0) | (dhy != 0.0));
            let safe_det = if active { det } else { 1.0 };
            let dh_dx = (d * dhx - b * dhy) / safe_det;
            let dh_dz = (a * dhy - c * dhx) / safe_det;
            let len = (dh_dx * dh_dx + 1.0 + dh_dz * dh_dz).sqrt();
            Vec3 {
                x: if active { -dh_dx / len } else { 0.0 },
                y: if active { 1.0 / len } else { 1.0 },
                z: if active { -dh_dz / len } else { 0.0 },
            }
        }
    }
}

/// Past this the intersection is numerically meaningless (a ray parallel to
/// the plane gives `t = ±inf`), so it counts as a miss — the jet tier's
/// `t_max`, kept.
const MAX_T: f32 = 1.0e6;

/// Added under the sphere's discriminant so a grazing ray still has a hit
/// point to differentiate: the jet tier's epsilon, kept, because it is what
/// the silhouette's shape has always been.
const GRAZING_EPSILON: f32 = 1.0e-4;

/// Guards the division by a pixel footprint of zero — a surface seen exactly
/// edge-on, or a constant one.
const MIN_FOOTPRINT: f32 = 1.0e-3;

fn k(v: f32) -> Kernel {
    Kernel::constant(v)
}

/// `a · b`.
pub(crate) fn dot(a: &[Kernel; 3], b: &[Kernel; 3]) -> Kernel {
    a[0].mul(&b[0]).add(&a[1].mul(&b[1])).add(&a[2].mul(&b[2]))
}

/// `v · s`, componentwise.
fn scale(v: &[Kernel; 3], s: &Kernel) -> [Kernel; 3] {
    [v[0].mul(s), v[1].mul(s), v[2].mul(s)]
}

/// A ray from the fixed observer at the origin: a direction, as three kernels
/// of the screen coordinate (and of `W`, when the scene animates).
///
/// A reflected ray is another direction from that same origin, which makes a
/// mirror show the world along `R` — an environment reflection. That is the
/// denotation the jet tier had, and moving the origin to the hit point would
/// be a different (and more expensive) scene, not a bug fix here.
#[derive(Clone)]
pub struct Ray {
    dir: [Kernel; 3],
}

impl Ray {
    /// The pinhole camera's rays over a `width × height` pixel frame: the
    /// screen is `[-aspect, aspect] × [-1, 1]` at unit focal length, y up.
    ///
    /// This is the whole camera. Everything downstream is a function of the
    /// direction, so the frame's size is spent here and nowhere else.
    #[must_use]
    pub fn through_screen(width: f32, height: f32) -> Self {
        let scale = 2.0 / height;
        let sx = Kernel::x().sub(&k(width * 0.5)).mul(&k(scale));
        let sy = k(height * 0.5).sub(&Kernel::y()).mul(&k(scale));
        let sz = k(1.0);
        let len = sx.mul(&sx).add(&sy.mul(&sy)).add(&sz.mul(&sz)).sqrt();
        Self {
            dir: [sx.div(&len), sy.div(&len), sz.div(&len)],
        }
    }

    /// A ray in an arbitrary direction — normalized here, so callers hand over
    /// the direction they mean rather than remembering to scale it.
    #[must_use]
    pub fn towards(dir: [Kernel; 3]) -> Self {
        let len = dot(&dir, &dir).sqrt();
        Self {
            dir: [dir[0].div(&len), dir[1].div(&len), dir[2].div(&len)],
        }
    }

    /// The unit direction.
    #[must_use]
    pub fn direction(&self) -> &[Kernel; 3] {
        &self.dir
    }

    /// The Householder reflection `R = D − 2(D·N)N` about a unit normal.
    #[must_use]
    pub fn reflected(&self, normal: &[Kernel; 3]) -> Self {
        let two_d_dot_n = dot(&self.dir, normal).mul(&k(2.0));
        let scaled = scale(normal, &two_d_dot_n);
        Self {
            dir: core::array::from_fn(|i| self.dir[i].sub(&scaled[i])),
        }
    }

    /// Snell's law refraction for relative index `eta = n₁ / n₂` about a unit
    /// normal. Where total internal reflection occurs (`k = 1 − η²(1 − cos²θ) < 0`),
    /// selects [`Self::reflected`] so the result is always a finite unit ray.
    #[must_use]
    pub fn refracted(&self, normal: &[Kernel; 3], eta: impl Into<Kernel>) -> Self {
        let v = fields::refract_ray(
            self.dir[0].clone(),
            self.dir[1].clone(),
            self.dir[2].clone(),
            normal[0].clone(),
            normal[1].clone(),
            normal[2].clone(),
            eta.into(),
        );
        Self {
            dir: [
                v.project(fields::Vec3::X),
                v.project(fields::Vec3::Y),
                v.project(fields::Vec3::Z),
            ],
        }
    }

    /// Project this ray onto the canonical `z = 1` pinhole image plane
    /// `(dx / dz, dy / dz)`, guarding `dz` away from zero.
    #[must_use]
    pub fn pinhole(&self) -> Map {
        let p = fields::pinhole_proj(
            self.dir[0].clone(),
            self.dir[1].clone(),
            self.dir[2].clone(),
        );
        Map::new(p.project(fields::Pin2::U), p.project(fields::Pin2::V))
    }

    /// Exact inverse of [`Ray::through_screen`]: projects this ray back into
    /// `width × height` pixel coordinates (`sx = w/2 + (h/2)(dx/dz)`,
    /// `sy = h/2 − (h/2)(dy/dz)`).
    ///
    /// # Panics
    /// Panics if `width` or `height` is not finite and positive.
    #[must_use]
    pub fn pinhole_to_screen(&self, width: f32, height: f32) -> Map {
        assert!(
            width.is_finite() && width > 0.0 && height.is_finite() && height > 0.0,
            "Ray::pinhole_to_screen expects finite positive dimensions, got ({width}, {height})"
        );
        let p = self.pinhole();
        let half_w = k(width * 0.5);
        let half_h = k(height * 0.5);
        Map::new(
            half_w.add(&p.u().mul(&half_h)),
            half_h.sub(&p.v().mul(&half_h)),
        )
    }
}

/// Where a ray meets a surface: the mask that says it did, the hit point, and
/// the outward unit normal there.
///
/// The mask is the geometry's own predicate — a sphere's discriminant, a
/// plane's finite positive `t` — and never a test on `t` alone: `t` is `NaN`
/// for a miss under a square root, and `NaN > 0` is *true* on x86 (AGENTS.md's
/// unordered `Gt`), so a mask read off it would light up the whole frame on
/// one target and nothing on the other.
#[derive(Clone)]
pub struct Hit {
    mask: Kernel,
    point: [Kernel; 3],
    normal: [Kernel; 3],
}

impl Hit {
    /// True where the ray meets the surface.
    #[must_use]
    pub fn mask(&self) -> &Kernel {
        &self.mask
    }

    /// The hit point `P = D·t`.
    #[must_use]
    pub fn point(&self) -> &[Kernel; 3] {
        &self.point
    }

    /// The outward unit normal at the hit point.
    #[must_use]
    pub fn normal(&self) -> &[Kernel; 3] {
        &self.normal
    }

    /// How far the hit point moves for a one-pixel step — the width a
    /// material should filter its edges over.
    ///
    /// `max_i ‖(∂P_i/∂X, ∂P_i/∂Y)‖`, differentiated symbolically through
    /// everything between the pixel and the surface. A component that does not
    /// move (a floor's height) contributes zero and drops out of the maximum.
    #[must_use]
    pub fn footprint(&self) -> Kernel {
        let axis = |p: &Kernel| p.dx().hypot(&p.dy());
        axis(&self.point[0])
            .max(&axis(&self.point[1]))
            .max(&axis(&self.point[2]))
    }

    /// `material` where this hit happened, `background` where it did not —
    /// **one** choice over the whole colour, so a material's geometry is
    /// exclusive to its arm and the emitter can skip it where the mask says
    /// nothing in the batch needs it. Nesting these is occlusion.
    #[must_use]
    pub fn select(&self, material: &Rgba, background: &Rgba) -> Rgba {
        material.select(&self.mask, background)
    }
}

/// A sphere. Its centre and radius are kernels, so a scene that moves is the
/// same compiled program on a later `W` rather than a recompile.
pub struct Sphere {
    center: [Kernel; 3],
    radius: Kernel,
}

impl Sphere {
    /// A sphere at `center` with radius `radius`.
    #[must_use]
    pub fn new(center: [Kernel; 3], radius: Kernel) -> Self {
        Self { center, radius }
    }

    /// Soft shadow cast on the ray origin by a sphere in receiver coordinates.
    /// The central ray uses the analytic distance of closest approach. Approximate
    /// the emitter's disk by smoothing the silhouette over its projected radius
    /// at the blocker. Spread is the tangent of the angular radius.
    #[must_use]
    pub fn shadow(&self, ray: &Ray, spread: f32, footprint: f32) -> Kernel {
        assert!(spread.is_finite() && spread >= 0.);
        assert!(footprint.is_finite() && footprint > 0.);
        let along = dot(ray.direction(), &self.center);
        let miss = dot(&self.center, &self.center)
            .sub(&along.mul(&along))
            .max(&k(0.))
            .sqrt();
        let blur = along.max(&k(0.)).mul(&k(spread)).add(&k(footprint));
        let d = self.radius.sub(&miss).div(&blur);
        let coverage = pixelflow_compiler::kernel!(|| {
            let t = (0.5 + 0.5 * X).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        })
        .at([&d, &along]);
        along.gt(&k(0.)).select(&coverage, k(0.))
    }

    /// The near intersection of `ray` with this sphere.
    ///
    /// `|tD − C|² = r²` solved for the smaller root: `t = D·C − √((D·C)² −
    /// (|C|² − r²))`, with the observer at the origin. The mask is the
    /// discriminant's sign — the silhouette *is* `disc > 0` — and the root is
    /// taken of a clamped discriminant so the miss branch carries a number
    /// rather than a `NaN` into the blend.
    #[must_use]
    pub fn hit(&self, ray: &Ray) -> Hit {
        let d = ray.direction();
        let d_dot_c = dot(d, &self.center);
        let r_sq = self.radius.mul(&self.radius);
        let disc = d_dot_c
            .mul(&d_dot_c)
            .sub(&dot(&self.center, &self.center).sub(&r_sq))
            .add(&k(GRAZING_EPSILON));
        let t = d_dot_c.sub(&disc.max(&k(0.0)).sqrt());
        let point = scale(d, &t);
        Hit {
            mask: disc.gt(&k(0.0)).and(&t.gt(&k(0.0))).and(&t.lt(&k(MAX_T))),
            normal: core::array::from_fn(|i| point[i].sub(&self.center[i]).div(&self.radius)),
            point,
        }
    }
}

#[derive(Clone, Copy)]
enum PlaneAxis {
    /// Horizontal plane `y = offset`, outward normal `(0, 1, 0)`.
    Height,
    /// Front-facing plane `z = offset`, outward normal `(0, 0, -1)`.
    Depth,
}

/// An axis-aligned analytic plane: horizontal `y = height` ([`Plane::at_height`])
/// or front-facing `z = depth` ([`Plane::at_depth`]).
pub struct Plane {
    axis: PlaneAxis,
    offset: Kernel,
}

impl Plane {
    /// The horizontal plane `y = height` with outward normal `(0, 1, 0)`.
    #[must_use]
    pub fn at_height(height: Kernel) -> Self {
        Self {
            axis: PlaneAxis::Height,
            offset: height,
        }
    }

    /// The front-facing plane `z = z` with outward normal `(0, 0, -1)`.
    #[must_use]
    pub fn at_depth(z: Kernel) -> Self {
        Self {
            axis: PlaneAxis::Depth,
            offset: z,
        }
    }

    /// Where `ray` crosses this plane (`t = height / D.y` or `t = depth / D.z`).
    ///
    /// A ray parallel to the plane gives `±inf`, which the finite-`t` half of
    /// the mask rejects; one pointing away gives a negative `t`.
    #[must_use]
    pub fn hit(&self, ray: &Ray) -> Hit {
        let d = ray.direction();
        let (denom, normal) = match self.axis {
            PlaneAxis::Height => (&d[1], [k(0.0), k(1.0), k(0.0)]),
            PlaneAxis::Depth => (&d[2], [k(0.0), k(0.0), k(-1.0)]),
        };
        let t = self.offset.div(denom);
        Hit {
            mask: t.gt(&k(0.0)).and(&t.lt(&k(MAX_T))),
            point: scale(d, &t),
            normal,
        }
    }
}

/// Schlick Fresnel reflectance `f0 + (1 − f0)(1 − max(−D·N, 0))⁵` as a closed [`Unit`].
///
/// # Panics
/// Panics if `f0` is not finite or outside `[0, 1]`.
#[must_use]
pub fn fresnel(f0: f32, ray: &Ray, normal: &[Kernel; 3]) -> Unit {
    assert!(
        f0.is_finite() && (0.0..=1.0).contains(&f0),
        "fresnel expects finite f0 in [0, 1], got {f0}"
    );
    let cos_theta = Unit::clamp(dot(ray.direction(), normal).neg());
    let one_minus = cos_theta.invert();
    let om2 = one_minus.mul(&one_minus);
    let om5 = om2.mul(&om2).mul(&one_minus);
    Unit::one().mix(&om5, &Unit::constant(f0))
}

/// Physical perturbed unit normal `normalize(−∂h/∂x_world, 1, −∂h/∂z_world)`
/// for a scalar heightfield `height` sampled on a horizontal [`Plane::at_height`]
/// [`Hit`].
///
/// Uses the exact 2×2 inverse Jacobian from screen coordinates `(X, Y)` to the
/// floor plane `(hit.point()[0], hit.point()[2])` via symbolic derivatives. When
/// `height` is constant, `∂h/∂x = ∂h/∂z = 0` and this returns exact `[0, 1, 0]`.
#[must_use]
pub fn height_normal(height: &Kernel, hit: &Hit) -> [Kernel; 3] {
    let fx = &hit.point()[0];
    let fz = &hit.point()[2];
    let v =
        fields::height_normal_vec3(height.dx(), height.dy(), fx.dx(), fx.dy(), fz.dx(), fz.dy());
    [
        v.project(fields::Vec3::X),
        v.project(fields::Vec3::Y),
        v.project(fields::Vec3::Z),
    ]
}

/// The sky: a blue gradient in the ray's elevation. A background, so it has no
/// hit point and no footprint.
#[must_use]
pub fn sky(ray: &Ray) -> Rgba {
    let t = ray.direction()[1]
        .mul(&k(0.5))
        .add(&k(0.5))
        .clamp(&k(0.0), &k(1.0));
    Rgba::new(
        k(0.7).sub(&t.mul(&k(0.5))),
        k(0.85).sub(&t.mul(&k(0.45))),
        k(1.0).sub(&t.mul(&k(0.2))),
        k(1.0),
    )
}

/// The warm half of the checker.
const CHECKER_LIGHT: [f32; 3] = [0.95, 0.9, 0.8];
/// The cool half.
const CHECKER_DARK: [f32; 3] = [0.2, 0.25, 0.3];

/// A unit checkerboard in the `x`/`z` plane, its edges filtered over
/// `footprint` — normally [`Hit::footprint`], which is one pixel wide.
///
/// The two *geometric* facts about where the hit lands — which square it is
/// in, and how far it is from the nearest edge — are functions of the hit's
/// `x` and `z` alone, so they are built over the two coordinate slots and
/// substituted there. The footprint is not a coordinate of the material: it is
/// a screen-space quantity the caller already has, and it enters where it is
/// used rather than as a third axis nothing varies along. (It was one, and it
/// was the last reader of `Z` outside a shader's clock.)
///
/// **What that costs, measured rather than assumed.** Substituting here — into
/// `light` and `to_edge`, before each is read by all three colour channels —
/// puts the hit point in the arena **twelve** times where the four-slot form
/// put it four: 2,404 nodes per channel against 1,201, and 7,213 for the
/// colour against 4,618. It is not a value bug (saturation absorbs it; the
/// `chrome` byte-identity table in the L1 CL is the evidence) but it doubles
/// the *input* to saturation for every scene calling this, and budgets here
/// are hard — `safety_ceiling` panics the build rather than truncating.
///
/// The four-slot form substituted once, last, over the finished blend, because
/// a four-coordinate `at` could carry the footprint through untouched as a
/// third slot. With two axes there is no way to say "substitute `x` and `z`,
/// leave `footprint` alone" in one operation: substitution rewrites every
/// `Var(0)`/`Var(1)`, and the footprint arrives already in the caller's space.
/// Expressing it would need `pixelflow-ir`'s placeholder machinery, which is
/// private to that crate and is not worth widening for this. So the cost is
/// recorded here rather than removed.
#[must_use]
pub fn checker(x: &Kernel, z: &Kernel, footprint: &Kernel) -> Rgba {
    let (cx, cz) = (Kernel::x(), Kernel::y());

    let cell_x = cx.floor();
    let cell_z = cz.floor();
    let half = cell_x.add(&cell_z).mul(&k(0.5));
    let light = half.sub(&half.floor()).abs().lt(&k(0.25));

    // How much of the pixel's footprint lands in the cell its centre is in:
    // a box filter of width `f` centred `d` from the nearest edge covers
    // `½ + d/f` of this cell, up to all of it. The two limits are the reason
    // for the `½`: a footprint much smaller than a cell gives 1 (a hard
    // edge), and one much larger gives ½ — the average of the two colours,
    // which is what a checkerboard washes out to when you cannot resolve it.
    // Without the `½` the same expression sends a pixel *on* an edge to the
    // neighbour's colour outright, so cells swap across every boundary and a
    // surface seen at a grazing angle flickers between whole cells.
    let edge = |f: &Kernel| k(0.5).sub(&f.sub(&k(0.5)).abs());
    let to_edge = edge(&cx.sub(&cell_x)).min(&edge(&cz.sub(&cell_z)));

    // Both facts, sampled at the hit point. Everything below is in the
    // caller's space already, so nothing else is substituted.
    let light = light.at([x, z]);
    let to_edge = to_edge.at([x, z]);
    let coverage = k(0.5).add(&to_edge.div(&footprint.add(&k(MIN_FOOTPRINT))).min(&k(0.5)));

    let blend = |c: usize| {
        let here = light.select(k(CHECKER_LIGHT[c]), k(CHECKER_DARK[c]));
        let over = light.select(k(CHECKER_DARK[c]), k(CHECKER_LIGHT[c]));
        here.mul(&coverage).add(&over.mul(&k(1.0).sub(&coverage)))
    };
    Rgba::new(blend(0), blend(1), blend(2), k(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_core::Lattice;

    /// The four channels of a colour that has no choice in it. `fold` is the
    /// only way into the tree, and a leaf's fold is exactly its channels.
    fn leaf_channels(color: &Rgba) -> [Kernel; 4] {
        color.fold(&|channels| channels.clone(), &|_, _, _| {
            panic!("this colour is a choice, not a leaf")
        })
    }

    /// Tabulate a kernel over a `w × h` integer grid. A mask has to be read
    /// through a `select` — it is a bit pattern, not a number.
    fn bake(kernel: &Kernel, w: usize, h: usize) -> Vec<f32> {
        Lattice::frame(w, h).bake(kernel).buffer().to_vec()
    }

    #[test]
    fn fractional_coverage_interpolates_selected_colors_and_alpha() {
        let mask = Kernel::x().lt(&k(1.));
        let front = Rgba::new(1., 0., 0., 0.5).select(&mask, &Rgba::rgb(0x00ff00));
        let back = Rgba::rgb(0x0000ff);
        let mixed = front.mix(0.25, &back);
        assert_eq!(mixed.fold(&|_| 1, &|_, a, b| a + b), 1);
        let field = crate::render::packed::packed_kernel(&mixed, [0, 8, 16, 24]);
        let pixels = pixelflow_core::Lattice::frame(2, 1).bake(&field).unwrap();
        assert_eq!(pixels[0], 0xdfbf003f);
        assert_eq!(pixels[1], 0xffbf3f00);
    }

    /// The camera's rays are unit length.
    ///
    /// To 1e-3, not to the last bit: the optimizer is free to answer `x/√y`
    /// with `x·rsqrt(y)`, and `rsqrt` is a ~12-bit estimate (AGENTS.md's
    /// "precision is on the table"). What is *not* on the table is the range,
    /// and a direction that is not unit length would put the sphere's `t` on a
    /// different scale entirely.
    #[test]
    fn shadow_softens_at_tangency_and_rejects_blockers_behind_the_receiver() {
        let ray = Ray::towards([k(0.), k(0.), k(1.)]);
        for (x, z, want) in [(0., 10., 1.), (2., 10., 0.5), (4., 10., 0.), (0., -10., 0.)] {
            let shadow = Sphere::new([k(x), k(0.), k(z)], k(2.)).shadow(&ray, 0.1, 0.25);
            let actual = pixelflow_core::Lattice::eval_at(&shadow, 0., 0.);
            assert!((actual - want).abs() < 0.001, "shadow at {x},{z}: {actual}");
        }
    }

    #[test]
    fn screen_rays_are_unit_length() {
        let ray = Ray::through_screen(64.0, 32.0);
        let len = dot(ray.direction(), ray.direction()).sqrt();
        for (i, v) in bake(&len, 64, 32).iter().enumerate() {
            assert!((v - 1.0).abs() < 1e-3, "sample {i} has |D| = {v}");
        }
    }

    /// The near root is the near surface, and a sphere behind the observer is
    /// a miss — the mask is the discriminant's sign, so it does not depend on
    /// how a target orders a `NaN` comparison.
    #[test]
    fn a_sphere_is_hit_where_its_discriminant_is_positive() {
        let forward = Ray::towards([k(0.0), k(0.0), k(1.0)]);
        let hit = Sphere::new([k(0.0), k(0.0), k(4.0)], k(1.0)).hit(&forward);
        let z = hit.mask().select(&hit.point()[2], k(-1.0));
        let z = bake(&z, 1, 1)[0];
        assert!(
            (2.99..3.01).contains(&z),
            "the near hit of a unit sphere at z = 4 is z = 3, got {z}"
        );

        let behind = Sphere::new([k(0.0), k(0.0), k(-4.0)], k(1.0)).hit(&forward);
        assert_eq!(bake(&behind.mask().select(k(1.0), k(0.0)), 1, 1)[0], 0.0);

        // Off-axis by more than the sphere subtends: also a miss.
        let away = Ray::towards([k(1.0), k(0.0), k(1.0)]);
        let side = Sphere::new([k(0.0), k(0.0), k(4.0)], k(1.0)).hit(&away);
        assert_eq!(bake(&side.mask().select(k(1.0), k(0.0)), 1, 1)[0], 0.0);
    }

    /// A mirror facing the observer sends the ray straight back.
    #[test]
    fn reflection_is_the_householder_form() {
        let ray = Ray::towards([k(0.0), k(0.0), k(1.0)]);
        let back = ray.reflected(&[k(0.0), k(0.0), k(-1.0)]);
        let z = bake(&back.direction()[2], 1, 1)[0];
        assert!((z + 1.0).abs() < 1e-6, "got {z}");
    }

    /// A reflection off a *sphere* is still a reflection: the reflected ray
    /// is unit length wherever the sphere is hit.
    ///
    /// This is the property the jet tier lost. Its normal came from the
    /// tangent frame's cross product and was scaled by
    /// `n_len_sq.sqrt().rsqrt()` — which is `|n|^-½`, not `|n|^-1` — so its
    /// "unit normal" had length `√|n|` and `D − 2(D·N)N` was a reflection
    /// only where the screen-to-surface map happened to have unit area
    /// scale. That is very likely why the reflected ray's derivatives needed
    /// a hand-tuned curvature factor to look right.
    #[test]
    fn a_reflection_off_a_sphere_is_a_unit_ray() {
        let ray = Ray::through_screen(64.0, 64.0);
        let hit = Sphere::new([k(0.0), k(0.0), k(4.0)], k(1.0)).hit(&ray);
        let mirrored = ray.reflected(hit.normal());
        let len_sq = dot(mirrored.direction(), mirrored.direction());
        // Off the sphere the normal is meaningless, so ask only where it is
        // not: a miss reports 1 so the sweep below is uniform.
        let guarded = hit.mask().select(&len_sq, k(1.0));
        // The bound is loose (2.5%) and the reason is the silhouette: `t = b
        // − √(b² − c)` loses its leading digits where `b ≈ √(b² − c)`, which
        // is exactly the grazing rim, and the hit point's error carries into
        // the normal. Away from the rim it is the `rsqrt` estimates' ~1e-3.
        // What it forbids is the other kind of error — a normal of length
        // `√|n|`, which is off by whole factors and would fail this
        // everywhere at once.
        let worst = bake(&guarded, 64, 64)
            .into_iter()
            .fold(0.0f32, |w, v| w.max((v - 1.0).abs()));
        assert!(worst < 2.5e-2, "the reflected ray has |R|² off by {worst}");
    }

    /// The checker's two limits, which are what its filter *is*: resolved
    /// finer than a cell it is the cell's own colour, and coarser than one it
    /// is the average of the two — never the neighbour's colour, which is
    /// what a coverage without the `½` gives and what made a distant floor
    /// flicker between whole cells.
    #[test]
    fn a_checker_finer_than_its_footprint_washes_out_to_grey() {
        let cell_centre = |footprint: f32| {
            let rgba = checker(&Kernel::x(), &Kernel::y(), &k(footprint));
            let at = |c: &Kernel| Lattice::eval_at(c, 0.5, 0.5);
            let channels = leaf_channels(&rgba);
            [at(&channels[0]), at(&channels[1]), at(&channels[2])]
        };

        let sharp = cell_centre(1e-4);
        assert_eq!(
            sharp, CHECKER_LIGHT,
            "a cell far larger than the footprint is its own colour"
        );

        let washed = cell_centre(1e4);
        for c in 0..3 {
            let mean = 0.5 * (CHECKER_LIGHT[c] + CHECKER_DARK[c]);
            assert!(
                (washed[c] - mean).abs() < 1e-3,
                "channel {c} washes out to {mean}, got {}",
                washed[c]
            );
        }
    }

    /// The floor's screen footprint is what a material filters over: a
    /// pixel's worth of the surface, growing as the surface recedes. (The jet
    /// tier's footprint was in units of the *normalized* screen — half the
    /// frame height — which is why its distant floor showed whole flipped
    /// cells where its near floor was smeared over a hundred pixels.)
    #[test]
    fn the_floor_footprint_is_one_pixel_wide() {
        let ray = Ray::through_screen(64.0, 64.0);
        let floor = Plane::at_height(k(-1.0)).hit(&ray);
        let foot = bake(&floor.mask().select(floor.footprint(), k(0.0)), 64, 64);
        // Row 63 is the bottom of the frame (close), row 34 is just below the
        // horizon (far).
        let near = foot[63 * 64 + 32];
        let far = foot[34 * 64 + 32];
        assert!(
            near > 0.0 && near < 0.2,
            "a near floor pixel covers a fraction of a cell, got {near}"
        );
        assert!(
            far > near,
            "a distant floor pixel covers more, got {far} against {near}"
        );
    }

    #[test]
    fn pinhole_to_screen_inverts_through_screen_on_non_power_of_two_grid() {
        let (w, h) = (19usize, 11usize);
        let ray = Ray::through_screen(w as f32, h as f32);
        let back = ray.pinhole_to_screen(w as f32, h as f32);
        let xs = bake(back.u(), w, h);
        let ys = bake(back.v(), w, h);
        for row in 0..h {
            for col in 0..w {
                let idx = row * w + col;
                assert!(
                    (xs[idx] - col as f32).abs() < 5e-3,
                    "u({col},{row}) = {}, want {col}",
                    xs[idx]
                );
                assert!(
                    (ys[idx] - row as f32).abs() < 5e-3,
                    "v({col},{row}) = {}, want {row}",
                    ys[idx]
                );
            }
        }
    }

    #[test]
    fn refracted_ray_matches_snell_oracle_and_handles_tir() {
        // Normal pointing up along +Y; ray coming down at angle theta_i from -Y.
        let n = [k(0.0), k(1.0), k(0.0)];

        // eta == 1.0 returns the ray identically.
        let ray = Ray::towards([k(0.6), k(-0.8), k(0.0)]);
        let unchanged = ray.refracted(&n, 1.0);
        for i in 0..3 {
            let a = Lattice::eval_at(&ray.direction()[i], 0.0, 0.0);
            let b = Lattice::eval_at(&unchanged.direction()[i], 0.0, 0.0);
            assert!((a - b).abs() < 1e-5, "eta=1 component {i}: {b} vs {a}");
        }

        // Air -> water (eta = 1 / 1.333) matches scalar f64 Snell's law oracle.
        let eta = 1.0_f64 / 1.333_f64;
        let dx = 0.6_f64;
        let dy = -0.8_f64;
        let d_dot_n = dy; // N = (0, 1, 0)
        let k_val = 1.0 - eta * eta * (1.0 - d_dot_n * d_dot_n);
        let want_x = (eta * dx) as f32;
        let want_y = (eta * dy - (eta * d_dot_n + k_val.sqrt())) as f32;
        let refr = ray.refracted(&n, eta as f32);
        let got_x = Lattice::eval_at(&refr.direction()[0], 0.0, 0.0);
        let got_y = Lattice::eval_at(&refr.direction()[1], 0.0, 0.0);
        let got_z = Lattice::eval_at(&refr.direction()[2], 0.0, 0.0);
        assert!((got_x - want_x).abs() < 2e-3, "Tx = {got_x}, want {want_x}");
        assert!((got_y - want_y).abs() < 2e-3, "Ty = {got_y}, want {want_y}");
        assert!(got_z.abs() < 1e-4, "Tz = {got_z}");
        assert!((got_x * got_x + got_y * got_y + got_z * got_z - 1.0).abs() < 1e-3);

        // Total internal reflection (glass -> air, eta = 1.5, sin θ_i = 0.9 -> eta*sin = 1.35 > 1).
        let grazing = Ray::towards([k(0.9), k(-(1.0_f32 - 0.81).sqrt()), k(0.0)]);
        let tir = grazing.refracted(&n, 1.5);
        let refl = grazing.reflected(&n);
        let mut len_sq = 0.0_f32;
        for i in 0..3 {
            let t = Lattice::eval_at(&tir.direction()[i], 0.0, 0.0);
            let r = Lattice::eval_at(&refl.direction()[i], 0.0, 0.0);
            assert!((t - r).abs() < 2e-3, "TIR component {i}: {t} vs refl {r}");
            len_sq += t * t;
        }
        assert!((len_sq - 1.0).abs() < 1e-3, "TIR ray |R|² = {len_sq}");
    }

    #[test]
    fn fresnel_matches_schlick_oracle_from_normal_to_grazing() {
        let n = [k(0.0), k(1.0), k(0.0)];
        let f0 = 0.04_f64;

        // Normal incidence: D = (0, -1, 0) -> exactly f0.
        let normal_ray = Ray::towards([k(0.0), k(-1.0), k(0.0)]);
        let r_normal = Lattice::eval_at(fresnel(f0 as f32, &normal_ray, &n).kernel(), 0.0, 0.0);
        assert!(
            (r_normal - f0 as f32).abs() < 1e-6,
            "normal fresnel = {r_normal}, want {f0}"
        );

        // Grazing incidence: D = (1, 0, 0) -> exactly 1.0.
        let grazing_ray = Ray::towards([k(1.0), k(0.0), k(0.0)]);
        let r_grazing = Lattice::eval_at(fresnel(f0 as f32, &grazing_ray, &n).kernel(), 0.0, 0.0);
        assert!(
            (r_grazing - 1.0).abs() < 1e-6,
            "grazing fresnel = {r_grazing}, want 1.0"
        );

        // Intermediate angles match f64 Schlick oracle.
        for cos_i in [0.1_f64, 0.25, 0.5, 0.8] {
            let sin_i = (1.0 - cos_i * cos_i).sqrt();
            let ray = Ray::towards([k(sin_i as f32), k(-cos_i as f32), k(0.0)]);
            let got = Lattice::eval_at(fresnel(f0 as f32, &ray, &n).kernel(), 0.0, 0.0);
            let want = (f0 + (1.0 - f0) * (1.0 - cos_i).powi(5)) as f32;
            assert!(
                (got - want).abs() < 2e-3,
                "fresnel(cos={cos_i}) = {got}, want {want}"
            );
        }
    }

    #[test]
    fn plane_at_depth_matches_z_over_dz_oracle() {
        let ray = Ray::through_screen(19.0, 11.0);
        let depth = 5.0_f32;
        let hit = Plane::at_depth(k(depth)).hit(&ray);

        let mask = bake(&hit.mask().select(k(1.0), k(0.0)), 19, 11);
        let px = bake(&hit.point()[0], 19, 11);
        let py = bake(&hit.point()[1], 19, 11);
        let pz = bake(&hit.point()[2], 19, 11);
        let dx = bake(&ray.direction()[0], 19, 11);
        let dy = bake(&ray.direction()[1], 19, 11);
        let dz = bake(&ray.direction()[2], 19, 11);

        for i in 0..mask.len() {
            assert_eq!(mask[i], 1.0, "forward screen ray should hit z={depth}");
            let t = depth / dz[i];
            assert!((px[i] - dx[i] * t).abs() < 1e-2);
            assert!((py[i] - dy[i] * t).abs() < 1e-2);
            assert!((pz[i] - depth).abs() < 1e-2);
        }
        assert_eq!(Lattice::eval_at(&hit.normal()[0], 0.0, 0.0), 0.0);
        assert_eq!(Lattice::eval_at(&hit.normal()[1], 0.0, 0.0), 0.0);
        assert_eq!(Lattice::eval_at(&hit.normal()[2], 0.0, 0.0), -1.0);

        // Plane behind observer (z = -5) is a miss for forward screen rays.
        let behind = Plane::at_depth(k(-5.0)).hit(&ray);
        assert_eq!(
            Lattice::eval_at(&behind.mask().select(k(1.0), k(0.0)), 9.0, 5.0),
            0.0
        );
    }

    #[test]
    fn height_normal_returns_up_for_constant_and_exact_tilted_normal() {
        let ray = Ray::through_screen(64.0, 64.0);
        let floor = Plane::at_height(k(-1.0)).hit(&ray);

        // Constant height -> exact [0, 1, 0] on floor pixels (row 48 is well below horizon y=32).
        let flat = height_normal(&k(3.5), &floor);
        let nx = Lattice::eval_at(&flat[0], 20.0, 48.0);
        let ny = Lattice::eval_at(&flat[1], 20.0, 48.0);
        let nz = Lattice::eval_at(&flat[2], 20.0, 48.0);
        assert_eq!([nx, ny, nz], [0.0, 1.0, 0.0]);

        // Tilted plane height h = a * fx + b * fz -> exact normalize(-a, 1, -b).
        let (a, b) = (0.35_f32, -0.6_f32);
        let tilted_h = floor.point()[0]
            .mul(&k(a))
            .add(&floor.point()[2].mul(&k(b)));
        let n = height_normal(&tilted_h, &floor);
        let inv_len = 1.0 / (a * a + 1.0 + b * b).sqrt();
        let want = [-a * inv_len, inv_len, -b * inv_len];

        for (px, py) in [(16.0_f32, 44.0), (32.0, 56.0), (50.0, 40.0)] {
            let got = [
                Lattice::eval_at(&n[0], px, py),
                Lattice::eval_at(&n[1], px, py),
                Lattice::eval_at(&n[2], px, py),
            ];
            for c in 0..3 {
                assert!(
                    (got[c] - want[c]).abs() < 2e-3,
                    "height_normal[{c}] at ({px},{py}) = {}, want {}",
                    got[c],
                    want[c]
                );
            }
        }
    }
}
