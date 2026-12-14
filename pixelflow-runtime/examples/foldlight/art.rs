//! Distances are measured in game units. Only coverage depends on the drawable.
use super::game::{self, COUNT, FIRST, GAP, HEIGHT, ROOMS, WIDTH, wave};
use pixelflow_compiler::kernel;
use pixelflow_core::{DiscreteManifold, Kernel};
use pixelflow_graphics::lighting::{DiffuseSh, Normal, diffuse};
use pixelflow_graphics::scene3d::Rgba;
use pixelflow_graphics::sdf::{
    Point, Surface, capsule, circle, diamond, ellipse, petal, rectangle,
};

#[path = "sky.rs"]
mod sky;

kernel! {
    pub fn world_axis(n: f32, size: f32, scale: f32) -> f32 {
        (X + (0.5 - n * 0.5)) / scale + size * 0.5
    }
    pub fn ramp(offset: f32, slope: f32) -> f32 {
        ((X + offset) * slope).clamp(0.0, 1.0)
    }
    pub fn rim_light() -> f32 {
        (X + 1.45).clamp(0.0, 1.0) * (Y * 0.14).clamp(0.0, 1.0)
    }

    pub fn index_of(first: f32, spacing: f32, last: f32) -> f32 {
        ((X - first) / spacing).round().clamp(0.0, last)
    }
}

fn k(v: f32) -> Kernel {
    Kernel::constant(v)
}

struct Sunset {
    scale: f32,
    sky: DiffuseSh,
    environment: Kernel,
    occlusion: Kernel,
}
impl Sunset {
    fn irradiance(&self, normal: &Normal) -> [Kernel; 3] {
        self.sky
            .evaluate(normal)
            .map(|gain| kernel!(|| if Y > 0.0 { X } else { 1.0 }).at(&gain, &self.environment))
    }
    fn visibility(&self, normal: &Normal, offset: [Kernel; 3], radius: f32) -> Kernel {
        kernel!(|| if Y > 0.0 { X } else { 1.0 })
            .at(&normal.visibility(offset, radius), &self.occlusion)
    }
    fn cat(
        &self,
        [cx, y]: [&Kernel; 2],
        face: &Kernel,
        clock: &Kernel,
        background: &Rgba,
    ) -> Surface {
        let x = cx.mul(face);
        Point::new(&x, y, self.scale).surface(|cat| {
            let arc = circle(6.).stroke(2.).at(-10., -8.).left_of(-6.).below(-8.);
            let tip = circle(2.).at(-16., -8.);
            let tail = arc.union(&tip);
            let body = ellipse(6.1, 0.94).at(0., -7.);
            let paws = circle(2.5).at(3.8, -2.5).mirrored();
            let torso = body.union(&tail);
            let fur = torso.union(&paws);
            let outline = cat.hit(&fur.expand(0.6)).over(0x9586bd, background);
            let chest = Normal::dome(
                &kernel!(|| X / 7.0).at(cx, y),
                &kernel!(|| (Y + 7.0) / 7.0).at(cx, y),
            );
            let chin = self.visibility(
                &chest,
                [cx.neg(), kernel!(|| -20.0 - Y).at(cx, y), k(2.)],
                9.,
            );
            let gain = self
                .irradiance(&chest)
                .map(|c| kernel!(|| X * (0.3 + 0.7 * Y)).at(&c, &chin));
            let coat = cat.hit(&fur).over(&diffuse(0xffecd2, gain), &outline);
            let chest = cat
                .hit(&body)
                .weighted(&ramp(5., -0.15).at(y, &x))
                .over(0xc8b4d4, &coat);

            let scarf = rectangle(10., 1.65)
                .at(-12., -12.)
                .flutter(clock, 0.32, 1.65);
            let silk = cat.hit(&scarf).over(0xf43e51, &chest);
            let collar = capsule(5., 2.2).at(0., -11.);
            let band = cat.hit(&collar).over(0xc92550, &silk);
            let stripe = cat.hit(&collar.expand(-0.7)).over(0xff8852, &band);
            let scarf = cat
                .hit(&collar.expand(-0.25))
                .weighted(0.65)
                .over(0xff4351, &stripe);

            let head = ellipse(11., 1.22).at(0., -20.);
            let wedge = petal(1.9, 0.35, 7.);
            let ears = wedge.expand(0.85).at(7.4, -30.).mirrored();
            let silhouette = head.union(&ears);
            let outline = cat.hit(&silhouette.expand(0.55)).over(0x775886, &scarf);
            let face_normal = Normal::dome(
                &kernel!(|| X / 11.0).at(cx, y),
                &kernel!(|| (Y + 20.0) * 1.22 / 11.0).at(cx, y),
            );
            let head_hit = cat.hit(&silhouette);
            let cream = diffuse(0xfffbea, self.irradiance(&face_normal));
            let face = head_hit.over(&cream, &outline);
            let shade =
                Rgba::rgb(0xdbb7ca).mix(&head_hit.coverage.mul(&ramp(20., 0.1).at(y, &x)), &face);
            let inner = ears.expand(-1.1);
            let pink = cat.hit(&inner.excluding(&head, 0.6)).over(0xff9791, &shade);
            let rim = rim_light().at(&head_hit.distance, &x);
            let face = head_hit.weighted(&rim).over(0xffda8c, &pink);

            let eyes = ellipse(1.5, 0.76).at(4., -20.).mirrored().at(2., 0.);
            let cheeks = circle(0.).at(6., -17.).mirrored().at(2., 0.);
            let blush = cat.glow(&cheeks, 2.6).over(0xff908c, &face);
            let pupils = cat.hit(&eyes).over(0x281e42, &blush);
            let glint = cat
                .hit(&eyes.expand(-0.65).above(-20.2))
                .over(0xffffff, &pupils);
            cat.hit(&ellipse(0.93, 1.4).at(2., -17.8))
                .over(0x873952, &glint)
        })
    }

    fn island(&self, u: &Kernel, v: &Kernel, background: &Rgba) -> Surface {
        Point::new(u, v, self.scale).surface(|island| {
            let stone = ellipse(21., 1.21).at(0., 4.).below(1.);
            let outline = island.hit(&stone).over(0x231d4b, background);
            let rock = Normal::dome(
                &kernel!(|| X / 21.0).at(u, v),
                &kernel!(|| (Y - 4.0) * 1.21 / 21.0).at(u, v),
            );
            let ledge = self.visibility(&rock, [u.neg(), v.neg(), k(4.)], 7.);
            let gain = self
                .irradiance(&rock)
                .map(|c| kernel!(|| X * (0.4 + 0.6 * Y)).at(&c, &ledge));
            let stone = island
                .hit(&stone.expand(-0.65))
                .over(&diffuse(0x534483, gain), &outline);
            let cap = ellipse(22., 4.).metric(0.25).at(0., 3.);
            let edge = island.hit(&cap).over(0x287fa2, &stone);
            let light = kernel!(|| (1.0 - X * 0.13).clamp(0.0, 1.0)).at(v, u);
            let grass = island
                .hit(&cap.expand(-0.7))
                .weighted(&light)
                .over(0x55ebcf, &edge);
            let lip = island
                .hit(&ellipse(21., 6.).metric(1. / 6.))
                .over(0xfff6c3, &grass);
            let top = island.hit(&ellipse(19., 6.).metric(1. / 6.));
            let moss = top.over(0x78edcb, &lip);
            let light = kernel!(|| (X * 0.033 + 0.38).clamp(0.0, 1.0)).at(u, v);
            let moss = top.weighted(&light).over(0xd4ffdc, &moss);

            let gem = diamond(0., 0.74).at(0., 13.);
            let glow = island.glow(&gem, 9.).over(0x65f5e7, &moss);
            island.hit(&gem.expand(1.7)).over(0xffefbd, &glow)
        })
    }
    // The same surface coordinates drive the island material and its shadow.
    fn terrain(
        &self,
        background: &Rgba,
        [x, y]: [&Kernel; 2],
        [cx, cy]: [&Kernel; 2],
        shift: &Kernel,
        level: &Kernel,
    ) -> Surface {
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
            p.hit(&ring.stroke(1.1)).over(0xfff8bf, &glow)
        });
        let island = self.island(&u, &v, &portal.color);
        // The platform's top is foreshortened 6:1. The body proxy follows
        // the jumping cat in screen space, independent of the island shear.
        let up = Normal::from_direction([k(0.), k(-1.), k(0.)]);
        let blocked = self.visibility(
            &up,
            [
                cx.neg(),
                kernel!(|| Y - X - 6.5).at(cy, &v),
                kernel!(|| -6.0 * Y).at(&u, &v),
            ],
            6.5,
        );
        let shadow = Point::new(&u, &v, self.scale).surface(|p| {
            let weight = kernel!(|| 0.84 * (1.0 - X)).at(&blocked, &v);
            p.hit(&ellipse(21., 6.).metric(1. / 6.))
                .weighted(&weight)
                .over(0x18204a, &island.color)
        });
        Surface {
            mask: portal.mask.or(&island.mask).or(&shadow.mask),
            color: shadow.color,
        }
    }

    fn guide(&self, background: &Rgba, [cx, cy]: [&Kernel; 2], trace: &Kernel) -> Surface {
        let points: Vec<_> = (2..=8).map(|n| game::flight(n as f32 / 8.)).collect();
        let j = index_of(19., 7.5, 6.).at(cx, cy);
        let dot = circle(1.2).indexed(&points, &j);
        let mut guide = Point::new(cx, cy, self.scale).surface(|p| {
            let hit = p.hit(&dot);
            let hint =
                Rgba::rgb(0xfffbe0).mix(&hit.coverage.mul(&ramp(1., 1.).at(trace, cx)), background);
            hit.weighted(&ramp(0., 1.).at(trace, cx))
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
        .directional([0.85, -0.6, 0.4], [1.25, 0.73, 0.25])
        .directional([-0.6, -0.9, 0.2], [0.28, 0.35, 0.78])
        .directional([0.0, 1.0, 0.15], [0.08, 0.52, 0.39])
        .directional([0., 0., 1.], [0.31, 0.27, 0.25]);
    let sunset = Sunset {
        scale,
        sky: sunset,
        environment,
        occlusion,
    };
    let x = world_axis(w as f32, WIDTH as f32, scale);
    let y = world_axis(h as f32, HEIGHT as f32, scale).at(&Kernel::y(), &Kernel::x());
    let (lettering, label) = sky::lettering([w, h], scale, &menu);
    let sky = sky::background([w, h], scale, &lettering);
    let cx = x.sub(&px);
    let cy = y.sub(&py);
    let terrain = sunset.terrain(&sky, [&x, &y], [&cx, &cy], &shift, &level);
    let guide = sunset.guide(&terrain.color, [&cx, &cy], &trace);
    let cat = sunset.cat([&cx, &cy], &face, &clock, &guide.color);
    let world = terrain.select(&sky);
    let scene = cat.select(&guide.select(&world));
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
