//! Distances are measured in game units. Only coverage depends on the drawable.
use super::game::{self, COUNT, FIRST, GAP, HEIGHT, ROOMS};
use pixelflow_compiler::kernel;
use pixelflow_core::{DiscreteManifold, Kernel};
use pixelflow_graphics::lighting::{CutoutLight, DiffuseSh, Normal, contact_visibility, diffuse};
use pixelflow_graphics::scene3d::{Ray, Rgba};
use pixelflow_graphics::sdf::{
    Field, Point, Shape, Surface, capsule, circle, diamond, ellipse, petal, rectangle,
};

#[path = "sky.rs"]
mod sky;

kernel! {
    const TRACE_HIDDEN: f32 = -1.0;

    pub fn world_axis(n: f32, size: f32, scale: f32) -> f32 {
        (X + (0.5 - n * 0.5)) / scale + size * 0.5
    }
    pub fn ramp(offset: f32, slope: f32) -> f32 {
        ((X + offset) * slope).clamp(0.0, 1.0)
    }
    // Each guide blend gets half a normalized 8-bit channel step.
    pub(super) fn guide_ramp(offset: { n in Count | n <= 1 })() -> Real
    where abs_error <= 1 / 510 {
        (X.clamp(TRACE_HIDDEN, 1.0) + offset as Real).clamp(0.0, 1.0)
    }
    pub fn rim_light() -> f32 {
        ((X + 1.85) * 0.85).clamp(0.0, 1.0) * (Y * 1.7).clamp(0.0, 1.0)
    }

    pub fn index_of(first: f32, spacing: f32, last: f32) -> f32 {
        ((X - first) / spacing).round().clamp(0.0, last)
    }
}

fn k(v: f32) -> Kernel {
    Kernel::constant(v)
}

// The moon is on a painted backdrop. Keep its key above the playfield
// even when bending lifts an island above the disc.
fn moon_ray(x: &Kernel, y: &Kernel) -> Ray {
    Ray::towards([
        k(sky::MOON[0]).sub(x).mul(&k(0.65)),
        k(sky::MOON[1])
            .sub(y)
            .mul(&k(0.45))
            .min(&k(0.))
            .sub(&k(112.)),
        k(-72.),
    ])
}

struct Ground {
    surface: Surface,
    u: Kernel,
    v: Kernel,
}

const DEPTH: f32 = 6.;
fn platform() -> Shape<impl Field> {
    ellipse(21., DEPTH).metric(DEPTH.recip())
}

struct Sunset {
    scale: f32,
    sky: DiffuseSh,
    moon: Ray,
    environment: Kernel,
    occlusion: Kernel,
}
impl Sunset {
    fn irradiance(&self, normal: &Normal, source: &Ray) -> [Kernel; 3] {
        let key = normal.lambert(source);
        let fill = self.sky.evaluate(normal);
        std::array::from_fn(|i| {
            let power = [1.6, 0.88, 0.39][i];
            let gain = key.mul_add(&k(power), &fill[i]);
            kernel!(|| if Y > 0.0 { X } else { 1.0 }).at(&gain, &self.environment)
        })
    }
    fn ambient(&self, visibility: Kernel) -> Kernel {
        kernel!(|| if Y > 0.0 { X } else { 1.0 }).at(visibility, &self.occlusion)
    }

    fn compose(
        &self,
        [cx, y]: [&Kernel; 2],
        [face, clock, trace]: [&Kernel; 3],
        ground: Ground,
        sky: &Rgba,
    ) -> Rgba {
        let x = cx.mul(face);
        let arc = circle(6.).stroke(2.).at(-10., -8.).left_of(-6.).below(-8.);
        let tip = circle(2.).at(-16., -8.);
        let tail = arc.union(&tip);
        let body = ellipse(6.1, 0.94).at(0., -7.);
        let paws = circle(2.5).at(3.8, -2.5).mirrored();
        let torso = body.union(&tail);
        let fur = torso.union(&paws);
        let scarf = rectangle(10., 1.65)
            .at(-12., -12.)
            .flutter(clock, 0.32, 1.65);
        let collar = capsule(5., 2.2).at(0., -11.);
        let head = ellipse(11., 1.22).at(0., -20.);
        let wedge = petal(1.9, 0.35, 7.);
        let ears = wedge.expand(0.85).at(7.4, -30.).mirrored();
        let silhouette = head.union(&ears);

        let kitten = fur.union(&silhouette);
        let silk = scarf.union(&collar);
        let whole = kitten.union(&silk);
        // Reflect the light and receiver into the same frame as the paint.
        let [dx, dy, dz] = self.moon.direction();
        let ray = Ray::towards([dx.mul(face), dy.clone(), dz.clone()]);
        let light = CutoutLight {
            ray: &ray,
            spread: 0.10,
            footprint: 1. / self.scale,
            reach: 9.,
        };
        let visibility = light.through(
            &whole,
            [x.clone(), y.sub(&ground.v), ground.v.mul(&k(DEPTH))],
        );
        let shade =
            visibility.occlusion(self.occlusion.mul(&k(0.75)), self.environment.mul(&k(0.76)));
        let terrain = Point::new(&ground.u, &ground.v, self.scale).surface(|p| {
            p.hit(&platform())
                .weighted(shade)
                .over(0x332255, &ground.surface.color)
        });
        let guide = self.guide(&terrain.color, [cx, y], trace);
        let cat = Point::new(&x, y, self.scale).surface(|cat| {
            let background = &guide.color;
            let outline = cat.hit(&fur.expand(0.6)).over(0x9586bd, background);
            let chest = Normal::dome(
                &kernel!(|| X / 7.0).at(cx, y),
                &kernel!(|| (Y + 7.0) / 7.0).at(cx, y),
            );
            let chin = self.ambient(contact_visibility(&silhouette, [&x, y, &k(0.)], 7.));
            let gain = self
                .irradiance(&chest, &self.moon)
                .map(|c| kernel!(|| X * (0.3 + 0.7 * Y)).at(&c, &chin));
            let coat = cat.hit(&fur).over(diffuse(0xffecd2, gain), &outline);
            let chest = cat
                .hit(&body)
                .weighted(ramp(5., -0.15).at(y, &x))
                .over(0xc8b4d4, &coat);

            let silk = cat.hit(&scarf).over(0xf43e51, &chest);
            let band = cat.hit(&collar).over(0xc92550, &silk);
            let stripe = cat.hit(&collar.expand(-0.7)).over(0xff8852, &band);
            let scarf = cat
                .hit(&collar.expand(-0.25))
                .weighted(0.65)
                .over(0xff4351, &stripe);

            let outline = cat.hit(&silhouette.expand(0.55)).over(0x775886, &scarf);
            let face_normal = Normal::dome(
                &kernel!(|| X / 11.0).at(cx, y),
                &kernel!(|| (Y + 20.0) * 1.22 / 11.0).at(cx, y),
            );
            let head_hit = cat.hit(&silhouette);
            let cream = diffuse(0xfffbea, self.irradiance(&face_normal, &self.moon));
            let face = head_hit.over(&cream, &outline);
            let shade =
                Rgba::rgb(0xdbb7ca).mix(head_hit.coverage.mul(&ramp(20., 0.1).at(y, &x)), &face);
            let inner = ears.expand(-1.1);
            let pink = cat.hit(&inner.excluding(&head, 0.6)).over(0xff9791, &shade);
            let rim = rim_light()
                .at(&head_hit.distance, face_normal.lambert(&self.moon))
                .mul(&self.environment);
            let face = head_hit.weighted(&rim).over(0xffedac, &pink);

            let eyes = ellipse(1.5, 0.76).at(4., -20.).mirrored().at(2., 0.);
            let cheeks = circle(0.).at(6., -17.).mirrored().at(2., 0.);
            let blush = cat.glow(&cheeks, 2.6).over(0xff908c, &face);
            let pupils = cat.hit(&eyes).over(0x281e42, &blush);
            let glint = cat
                .hit(&eyes.expand(-0.65).above(-20.2))
                .over(0xffffff, &pupils);
            cat.hit(&ellipse(0.93, 1.4).at(2., -17.8))
                .over(0x873952, &glint)
        });
        let landscape = terrain
            .color
            .select(&terrain.mask.or(&ground.surface.mask), sky);
        cat.select(&guide.select(&landscape))
    }

    fn island(&self, u: &Kernel, v: &Kernel, source: &Ray, background: &Rgba) -> Surface {
        Point::new(u, v, self.scale).surface(|island| {
            let stone = ellipse(21., 1.21).at(0., 4.).below(1.);
            let outline = island.hit(&stone).over(0x231d4b, background);
            let rock = Normal::dome(
                &kernel!(|| X / 21.0).at(u, v),
                &kernel!(|| (Y - 4.0) * 1.21 / 21.0).at(u, v),
            );
            let cap = ellipse(22., 4.).metric(0.25).at(0., 3.);
            let ledge = self.ambient(contact_visibility(&cap, [u, v, &k(0.)], 8.));
            let gain = self
                .irradiance(&rock, source)
                .map(|c| kernel!(|| X * (0.4 + 0.6 * Y)).at(&c, &ledge));
            let stone = island
                .hit(&stone.expand(-0.65))
                .over(diffuse(0x534483, gain), &outline);
            let edge = island.hit(&cap).over(0x287fa2, &stone);
            let light = kernel!(|| (1.0 - X * 0.13).clamp(0.0, 1.0)).at(v, u);
            let grass = island
                .hit(&cap.expand(-0.7))
                .weighted(&light)
                .over(0x55ebcf, &edge);
            let lip = island.hit(&platform()).over(0xfff6c3, &grass);
            let top = island.hit(&ellipse(19., 6.).metric(1. / 6.));
            let moss = top.over(0x78edcb, &lip);
            let light =
                kernel!(|| (0.38 + X * 0.046 * Y).clamp(0.0, 1.0)).at(u, &source.direction()[0]);
            let moss = top.weighted(&light).over(0xd4ffdc, &moss);

            // Gilt setting and a cut crystal suspended below the moss.
            let bezel = diamond(5.6, 0.95).at(0., 13.);
            let mount = island.hit(&bezel).over(0x31235e, &moss);
            let trim = island.hit(&bezel.stroke(0.36)).over(0xffbd79, &mount);
            let gem = diamond(0., 0.72).at(0., 13.);
            let glow = island.glow(&gem, 12.).over(0x49ecea, &trim);
            let jewel = island.hit(&gem.expand(2.65)).over(0x54ffe3, &glow);
            let facet = island
                .hit(&gem.expand(2.65).left_of(0.))
                .over(0xbafff5, &jewel);
            island.hit(&gem.expand(1.2)).over(0xfffddd, &facet)
        })
    }
    // The same surface coordinates drive the island material and its shadow.
    fn terrain(
        &self,
        background: &Rgba,
        [x, y]: [&Kernel; 2],
        [shift, level]: [&Kernel; 2],
    ) -> Ground {
        let dx = x.sub(&k(FIRST as f32));
        let i = index_of(FIRST as f32, GAP as f32, (COUNT - 1) as f32).at(x, y);
        let heights = DiscreteManifold::new(
            ROOMS.into_iter().flatten().map(|n| n as f32).collect(),
            COUNT,
            ROOMS.len(),
        )
        .kernel();
        let u = dx.sub(&i.mul(&k(GAP as f32)));
        let v = y.sub(&wave(x).mul(shift)).sub(&heights.at(&i, level));
        let portal_x = x.sub(&k(game::center(COUNT - 1) as f32));
        let portal = Point::new(&portal_x, &v, self.scale).surface(|p| {
            let ring = circle(16.).at(0., -19.);
            let glow = p.glow(&ring, 14.).weighted(0.68).over(0xffad48, background);
            let light = p.glow(&ring.expand(0.5), 6.).over(0xffcb68, &glow);
            let halo = p.hit(&ring.expand(3.3).stroke(0.28)).over(0xffdc98, &light);
            let crown = diamond(2.3, 0.62).at(0., -38.3);
            let star = p.hit(&crown).over(0xfffbd4, &halo);
            p.hit(&ring.stroke(1.1)).over(0xfff8bf, &star)
        });
        let source = moon_ray(&x.sub(&u), &y.sub(&v));
        let island = self.island(&u, &v, &source, &portal.color);
        Ground {
            u,
            v,
            surface: Surface {
                mask: portal.mask.or(&island.mask),
                color: island.color,
            },
        }
    }

    fn guide(&self, background: &Rgba, [cx, cy]: [&Kernel; 2], trace: &Kernel) -> Surface {
        let points: Vec<_> = (2..=8).map(|n| game::flight(n as f32 / 8.)).collect();
        let j = index_of(19., 7.5, 6.).at(cx, cy);
        let dot = circle(1.2).indexed(&points, &j);
        let mut guide = Point::new(cx, cy, self.scale).surface(|p| {
            let hit = p.hit(&dot);
            let hint = Rgba::rgb(0xfffbe0)
                .mix(hit.coverage.mul(&guide_ramp(1)().at(trace, cx)), background);
            hit.weighted(guide_ramp(0)().at(trace, cx))
                .over(0xff4569, &hint)
        });
        guide.mask = trace.ge(&k(0.)).and(&guide.mask);
        guide
    }
}

pub fn scene([w, h]: [u32; 2], params: [Kernel; super::PARAMETERS]) -> Rgba {
    let [
        px,
        py,
        shift,
        level,
        menu,
        face,
        clock,
        progress,
        trace,
        environment,
        occlusion,
    ] = params;
    let scale = (w as f32 / WIDTH as f32).min(h as f32 / HEIGHT as f32);
    // y grows downward. Warm sunset, cool sky and mint light from below.
    let sunset = DiffuseSh::ambient([0.29, 0.22, 0.41])
        .directional([-0.6, -0.9, 0.2], [0.28, 0.35, 0.78])
        .directional([0.0, 1.0, 0.15], [0.08, 0.52, 0.39])
        .directional([0., 0., 1.], [0.31, 0.27, 0.25]);
    let moon = moon_ray(&px, &py);
    let sunset = Sunset {
        moon,
        scale,
        sky: sunset,
        environment,
        occlusion,
    };
    let x = world_axis(w as f32, WIDTH as f32, scale);
    let y = world_axis(h as f32, HEIGHT as f32, scale).at(Kernel::y(), Kernel::x());
    let (lettering, label) = sky::lettering([w, h], scale, &menu);
    let sky = sky::background([w, h], scale, &lettering);
    let cx = x.sub(&px);
    let cy = y.sub(&py);
    let ground = sunset.terrain(&sky, [&x, &y], [&shift, &level]);
    let scene = sunset.compose([&cx, &cy], [&face, &clock, &trace], ground, &sky);
    hud(&scene, scale, [&x, &y], &progress, &label)
}

fn hud(scene: &Rgba, scale: f32, [x, y]: [&Kernel; 2], progress: &Kernel, label: &Kernel) -> Rgba {
    let index = index_of(367., 16., 6.).at(x, y);
    let mark_x = kernel!(|| X - 367.0 - Y * 16.0).at(x, &index);
    let mark = diamond(3.8, 1.).at(0., 16.);

    let viewport = rectangle(WIDTH as f32 * 0.5, HEIGHT as f32 * 0.5)
        .at(WIDTH as f32 * 0.5, HEIGHT as f32 * 0.5);
    let outside = kernel!(|s: f32| (0.5 + X * s).clamp(0.0, 1.0))(scale)
        .at(&viewport.sample(x, y, 0.5 / scale).distance, y);
    let marks = Point::new(&mark_x, y, scale).surface(|p| {
        let rim = p.hit(&mark).over(0x968bb7, scene);
        let center = p.hit(&mark.expand(-1.2)).over(0x171835, &rim);
        let complete = kernel!(|| (X - Y + 1.0).clamp(0.0, 1.0)).at(progress, &index);
        p.hit(&mark).weighted(&complete).over(0x80ffe1, &center)
    });
    let text = Rgba::rgb(0xffe7b3).mix(label, &marks.color);
    Rgba::rgb(0x08091b).mix(&outside, &text)
}

const WIDTH: usize = 480;
// A saturated cosine has flat feet at every island. At x = FIRST + n*GAP
// the sign is exactly (-1)^n. The renderer pulls back by this displacement.
pub(super) fn wave(x: &Kernel) -> Kernel {
    pixelflow_compiler::kernel!(
        |first: f32, frequency: f32| (((X - first) * frequency).cos() * 1.5).clamp(-1.0, 1.0)
    )(FIRST as f32, std::f32::consts::PI / GAP as f32)
    .at(x, Kernel::y())
}

#[test]
fn guide_ramps_preserve_trace_states_and_saturated_edges() {
    use pixelflow_core::{Manifold, Uniform};

    for offset in 0..=1 {
        let trace = Uniform::new(0.0);
        let field = guide_ramp(offset)().at(trace.kernel(), Kernel::y());
        let ramp = Manifold::compile(&field, [3, 2]);
        let mut args = ramp.block();
        for step in -1200..=1200 {
            let trace_value = step as f32 / 800.0;
            args.set(trace, trace_value).unwrap();
            let expected = (trace_value + offset as f32).clamp(0.0, 1.0);
            for point in [[0., 0.], [2.5, 1.25]] {
                let actual = ramp.with_uniforms(&args).eval_at(point[0], point[1]);
                assert!((actual - expected).abs() <= 1.0 / 510.0);
                if trace_value.abs() >= 1.0 || trace_value == 0.0 {
                    assert_eq!(actual.to_bits(), expected.to_bits());
                }
            }
        }
    }
}
