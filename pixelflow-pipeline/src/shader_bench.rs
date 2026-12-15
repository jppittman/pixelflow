//! Withheld real-shader benchmark set — ShaderToy / iquilezles.org ports for
//! the `FINAL` (publication-only) corpus tier.
//!
//! The twelve ports are reserved for final evaluation. Training and
//! model selection use separate kernels. All fields use the public kernel
//! API, with shared builder terms for the two fractal recurrences.
//!
//! # What "port" means here
//!
//! A pixelflow kernel is pure arithmetic over coordinates X/Y and uniforms — no
//! texture sampling, no buffers/gather, no data-dependent loops. That rules
//! out transcribing a raymarch loop or a texture-backed hash/noise verbatim.
//! Every port below is therefore an honest *computational kernel* of the
//! cited shader's per-pixel math, not a pixel-perfect replica: raymarch loops
//! become direct closed-form field evaluations, texture noise becomes a
//! sin-based pseudo-hash, and iteration counts (fractals, fbm octaves) are
//! fixed and unrolled by hand. Each function's doc comment states exactly
//! what was kept and what was simplified.
//!
//! # Licensing
//!
//! ShaderToy's default license is CC BY-NC-SA 3.0; individual shaders may
//! declare others (iq marks many of his own MIT). ShaderToy's shader pages
//! sit behind bot-verification that blocks automated fetch (confirmed
//! 2026-08-27: both direct fetch and a text-extraction proxy returned the
//! "verifying you are not a bot" interstitial, never shader content) — so no
//! GLSL source was copied from ShaderToy for any kernel here, and no
//! per-shader license override could be positively confirmed except where
//! noted. Every entry below is attributed and, absent a confirmed override,
//! treated conservatively as ShaderToy's site default. iquilezles.org article
//! pages fetched cleanly and are cited directly; that site states no explicit
//! license, so formulas taken from it are likewise treated conservatively.
//!
//! | Name | Title | Author | Source | License | Category |
//! |---|---|---|---|---|---|
//! | `cosine_palette` | Cosine Color Palette (article) | Inigo Quilez (iq) | <https://iquilezles.org/articles/palettes/> (example: shadertoy.com/view/Xl2GRc) | CC BY-NC-SA 3.0 (default, unconfirmed) | transcendental-heavy, famous |
//! | `smooth_min_scene` | smin (smooth minimum) (article) | Inigo Quilez (iq) | <https://iquilezles.org/articles/smin/> (example: shadertoy.com/view/DlVcW1) | CC BY-NC-SA 3.0 (default, unconfirmed) | SDF-composition-heavy |
//! | `mandelbrot_distance` | distance to the Mandelbrot set (article) | Inigo Quilez (iq) | <https://iquilezles.org/articles/distancefractals/> (example: shadertoy.com/view/lsX3W4) | CC BY-NC-SA 3.0 (default, unconfirmed) | `If`/branch-heavy, famous |
//! | `star_sdf` | 2D distance functions — sdPentagram (article) | Inigo Quilez (iq) | <https://iquilezles.org/articles/distfunctions2d/> (example: shadertoy.com/view/t3X3z4) | CC BY-NC-SA 3.0 (default, unconfirmed) | SDF-composition-heavy |
//! | `gyroid_slice` | gyroid SDF | zzggbb | <https://www.shadertoy.com/view/wtfSRS> (2019-07-17) | CC BY-NC-SA 3.0 (default, unconfirmed) | SDF-composition-heavy, famous technique |
//! | `plasma` | Plasma 90x | bitek | <https://www.shadertoy.com/view/4ssGR7> (2013-04-16) | CC BY-NC-SA 3.0 (default, unconfirmed) | transcendental-heavy |
//! | `domain_warp_fbm` | Domain Warping (article) | Inigo Quilez (iq) | <https://iquilezles.org/articles/warp/> (example: shadertoy.com/view/4s23zzM) | CC BY-NC-SA 3.0 (default, unconfirmed) | transcendental-heavy, famous |
//! | `kaleidoscope_fold` | Kaleidoscope Tutorial | deliaev | <https://www.shadertoy.com/view/WdcSRr> (2020-07-22) | CC BY-NC-SA 3.0 (default, unconfirmed) | `If`/branch-heavy |
//! | `metaballs` | Metaball | unresolved handle | <https://www.shadertoy.com/view/Xdl3Wl> (2013); technique: Blinn 1982 | CC BY-NC-SA 3.0 (default, unconfirmed) | `If`/branch-heavy |
//! | `julia_set` | Julia - Distance 2 | Inigo Quilez (iq) | <https://www.shadertoy.com/view/3llyzl> | CC BY-NC-SA 3.0 (confirmed) | `If`/branch-heavy, famous |
//! | `smoothstep_vignette` | smoothstep (glossary) | Patricio Gonzalez Vivo (Book of Shaders) | <https://thebookofshaders.com/glossary/?search=smoothstep> | CC BY-NC-SA (site-wide, version unconfirmed) | fma-friendly polynomial |
//! | `torus_slice` | Signed Distance Functions — sdTorus (article) | Inigo Quilez (iq) | <https://iquilezles.org/articles/distfunctions/> (playlist: shadertoy.com/playlist/43cXRl) | CC BY-NC-SA 3.0 (default, unconfirmed) | SDF-composition-heavy |
//!
//! All twelve fetched/searched 2026-08-27.
//!
//! # What was tried and abandoned
//!
//! An earlier draft attempted a true multi-octave (3+) domain warp
//! (`f(p + 4*warp1(p + 4*warp2(p)))`, iq's exact two-level "Warping" recipe)
//! and a full raymarched "Seascape"-style ocean. Both were dropped: the
//! two-level warp's node count (each level re-evaluates a multi-octave fbm
//! twice) blew well past the corpus's ~30-400 node realistic band before
//! reaching iq's actual visual richness, and a raymarched ocean has no
//! honest "2D slice" simplification — collapsing the marched loop to one
//! step stops being recognizably the cited shader's computation rather than
//! a simplification of it. `domain_warp_fbm` below keeps one warp level and
//! two fbm octaves instead.

use pixelflow_ir::kernel::{BuiltTerm, KernelBuilder};
use pixelflow_ir::library::Terms;
use pixelflow_ir::{Kernel, Uniform};
use std::f32::consts::TAU;

// Keep the recurrence state shared. Building these fractals by composing
// whole Kernel values repeatedly copies the previous iterations.
fn norm_squared(a: &mut KernelBuilder, x: BuiltTerm, y: BuiltTerm) -> BuiltTerm {
    let xx = a.mul(x, x);
    let yy = a.mul(y, y);
    a.add(xx, yy)
}

fn viewport(coord: Kernel, half: f32) -> Kernel {
    coord.min(&k(half)).max(&k(-half))
}

fn length2(x: &Kernel, y: &Kernel) -> Kernel {
    x.mul(x).add(&y.mul(y))
}

fn k(value: f32) -> Kernel {
    Kernel::constant(value)
}

/// iq's cosine colour palette — `color(t) = a + b*cos(2*pi*(c*t+d))` — summed
/// over the three channels of iq's first published coefficient set
/// (a=b=0.5, c=1, d=0/0.33/0.67).
///
/// - Shader: "Cosine Color Palette" article / example
///   <https://www.shadertoy.com/view/Xl2GRc>
/// - Author: Inigo Quilez (iq)
/// - Source: <https://iquilezles.org/articles/palettes/>
/// - License: no explicit license stated on iquilezles.org; the linked
///   ShaderToy example's own declared license could not be confirmed
///   (ShaderToy's bot-verification blocks automated fetch), treated
///   conservatively as ShaderToy's site-wide default, CC BY-NC-SA 3.0.
/// - Fetched: 2026-08-27.
/// - Simplified: `t` is the radial distance from the origin (viewport-
///   clamped) rather than a 1D gradient parameter; the three RGB channels
///   are summed into one scalar rather than returned as a vec3 — this
///   corpus's kernels are single-channel.
fn cosine_palette() -> Kernel {
    fn channel(t: &Kernel, d: f32) -> Kernel {
        let dk = k(d);
        let td = t.add(&dk);
        let two_pi = k(TAU);
        let arg = td.mul(&two_pi);
        let c = arg.cos();
        let half = k(0.5);
        let hc = c.mul(&half);
        hc.add(&half)
    }
    let x = viewport(Kernel::x(), 2.0);
    let y = viewport(Kernel::y(), 2.0);
    let t = length2(&x, &y).sqrt();
    let r = channel(&t, 0.0);
    let g = channel(&t, 0.33);
    let b = channel(&t, 0.67);
    let rg = r.add(&g);
    rg.add(&b)
}

/// iq's quadratic polynomial smooth-minimum, unioning two circle SDFs at
/// different centers — the composition iq's own article demonstrates.
///
/// - Shader: "smin (smooth minimum)" article / examples
///   <https://www.shadertoy.com/view/DlVcW1>
/// - Author: Inigo Quilez (iq)
/// - Source: <https://iquilezles.org/articles/smin/>
/// - License: no explicit license stated on iquilezles.org; the linked
///   ShaderToy example's declared license could not be confirmed (ShaderToy
///   blocks automated fetch), treated conservatively as CC BY-NC-SA 3.0.
/// - Fetched: 2026-08-27.
/// - Simplified: the two circle SDFs are this corpus's own primitive (same
///   form as the existing `circle_sdf` named kernel) rather than iq's own
///   demo shapes; only the `smin` formula itself is transcribed verbatim.
fn smooth_min_scene() -> Kernel {
    // `circle_at`: (center_x, center_y, radius), grouped into one tuple so
    // the builder stays under clippy's/CLAUDE.md's argument-count limit.
    fn circle(x: &Kernel, y: &Kernel, circle_at: (f32, f32, f32)) -> Kernel {
        let (cx, cy, r) = circle_at;
        let cxk = k(cx);
        let cyk = k(cy);
        let dx = x.sub(&cxk);
        let dy = y.sub(&cyk);
        let d = length2(&dx, &dy).sqrt();
        let rk = k(r);
        d.sub(&rk)
    }
    // iq: k *= 4.0; h = max(k-|a-b|,0)/k; return min(a,b) - h*h*k*(1/4).
    fn smin(x: &Kernel, y: &Kernel, smoothing: f32) -> Kernel {
        let kk = k(smoothing * 4.0);
        let diff = x.sub(y);
        let ad = diff.abs();
        let kmad = kk.sub(&ad);
        let zero = k(0.0);
        let hn = kmad.max(&zero);
        let h = hn.div(&kk);
        let h2 = h.mul(&h);
        let h2k = h2.mul(&kk);
        let quarter = k(0.25);
        let term = h2k.mul(&quarter);
        let m = x.min(y);
        m.sub(&term)
    }
    let x = viewport(Kernel::x(), 2.0);
    let y = viewport(Kernel::y(), 2.0);
    let c1 = circle(&x, &y, (-0.35, 0.0, 0.55));
    let c2 = circle(&x, &y, (0.35, 0.05, 0.5));
    smin(&c1, &c2, 0.3)
}

/// Distance estimate to the Mandelbrot set via the Hubbard-Douady potential
/// `d = sqrt(m2/dz2) * 0.5 * ln(m2)`, fixed at 5 unrolled iterations. Escape
/// is a compare-and-freeze (`If`) rather than a data-dependent loop
/// exit: pixelflow kernels have no branches, so a fixed iteration count
/// keeps updating past an escaped point unless something stops it — the
/// freeze makes that numerically harmless instead of a silently wrong
/// answer.
///
/// - Shader: "distance to the Mandelbrot set" article / example
///   <https://www.shadertoy.com/view/lsX3W4>
/// - Author: Inigo Quilez (iq)
/// - Source: <https://iquilezles.org/articles/distancefractals/>
/// - License: no explicit license stated on iquilezles.org; the linked
///   ShaderToy example's declared license could not be confirmed (ShaderToy
///   blocks automated fetch), treated conservatively as CC BY-NC-SA 3.0.
/// - Fetched: 2026-08-27.
/// - Simplified: 5 fixed unrolled iterations (the article's own examples
///   iterate until escape or a few hundred steps); escape is an `If`
///   freeze rather than an early `break`; `c` is the pixel position clamped
///   into `[-2,2]^2` rather than driven by a pan/zoom camera transform.
fn mandelbrot_distance() -> Kernel {
    const ITERS: usize = 5;
    const BAILOUT2: f32 = 100.0;

    let mut a = KernelBuilder::default();
    let cx = a.graft(&viewport(Kernel::x(), 2.0));
    let cy = a.graft(&viewport(Kernel::y(), 2.0));

    let mut zx = a.constant(0.0);
    let mut zy = a.constant(0.0);
    let mut dzx = a.constant(0.0);
    let mut dzy = a.constant(0.0);
    let bail = a.constant(BAILOUT2);
    let two = a.constant(2.0);
    let one = a.constant(1.0);

    for _ in 0..ITERS {
        let r2 = norm_squared(&mut a, zx, zy);
        let escaped = a.ge(r2, bail);

        // dz' = 2*(z*dz) + 1 (complex derivative recurrence).
        let zx_dzx = a.mul(zx, dzx);
        let zy_dzy = a.mul(zy, dzy);
        let re = a.sub(zx_dzx, zy_dzy);
        let re2 = a.mul(re, two);
        let new_dzx = a.add(re2, one);

        let zx_dzy = a.mul(zx, dzy);
        let zy_dzx = a.mul(zy, dzx);
        let im = a.add(zx_dzy, zy_dzx);
        let new_dzy = a.mul(im, two);

        // z = z*z + c.
        let zx2 = a.mul(zx, zx);
        let zy2 = a.mul(zy, zy);
        let re_z = a.sub(zx2, zy2);
        let new_zx = a.add(re_z, cx);
        let zxzy = a.mul(zx, zy);
        let im_z = a.mul(zxzy, two);
        let new_zy = a.add(im_z, cy);

        zx = a.select(escaped, zx, new_zx);
        zy = a.select(escaped, zy, new_zy);
        dzx = a.select(escaped, dzx, new_dzx);
        dzy = a.select(escaped, dzy, new_dzy);
    }

    let m2 = norm_squared(&mut a, zx, zy);
    let eps = a.constant(1e-6);
    let m2s = a.max(m2, eps);
    let dz2 = norm_squared(&mut a, dzx, dzy);
    let dz2s = a.max(dz2, eps);
    let ratio = a.div(m2s, dz2s);
    let sr = a.sqrt(ratio);
    let lm = a.ln(m2s);
    let half = a.constant(0.5);
    let hl = a.mul(lm, half);
    let root = a.mul(sr, hl);
    a.finish(root)
}

/// `sdPentagram` — a five-pointed star SDF, built from two reflections
/// across fixed axes plus a clamped-projection distance to the final edge.
///
/// - Shader: "2D distance functions" article — `sdPentagram` / example
///   <https://www.shadertoy.com/view/t3X3z4>
/// - Author: Inigo Quilez (iq)
/// - Source: <https://iquilezles.org/articles/distfunctions2d/>
/// - License: no explicit license stated on iquilezles.org; the linked
///   ShaderToy example's declared license could not be confirmed (ShaderToy
///   blocks automated fetch), treated conservatively as CC BY-NC-SA 3.0.
/// - Fetched: 2026-08-27.
/// - Simplified: `sign(...)` (not a pixelflow op) is replaced with a
///   `Ge`+`If` producing +-1 — GLSL's `sign(0)==0` becomes `+1` here, a
///   difference only on the measure-zero set where the argument is exactly
///   zero.
fn star_sdf() -> Kernel {
    // p -= 2*max(dot(v,p),0)*v.
    fn fold(px: &Kernel, py: &Kernel, vx: f32, vy: f32) -> (Kernel, Kernel) {
        let vxk = k(vx);
        let vyk = k(vy);
        let dpx = px.mul(&vxk);
        let dpy = py.mul(&vyk);
        let dot = dpx.add(&dpy);
        let zero = k(0.0);
        let m = dot.max(&zero);
        let two = k(2.0);
        let m2 = m.mul(&two);
        let ox = m2.mul(&vxk);
        let oy = m2.mul(&vyk);
        (px.sub(&ox), py.sub(&oy))
    }

    const K1X: f32 = 0.809_017;
    const K2X: f32 = 0.309_017;
    const K1Y: f32 = 0.587_785_25;
    const K2Y: f32 = 0.951_056_5;
    const K1Z: f32 = 0.726_542_53;
    const R: f32 = 0.6;

    let x0 = viewport(Kernel::x(), 2.0);
    let y0 = viewport(Kernel::y(), 2.0);
    let px0 = x0.abs();

    let (px1, py1) = fold(&px0, &y0, K1X, -K1Y);
    let (px2, py2) = fold(&px1, &py1, -K1X, -K1Y);
    let px3 = px2.abs();
    let rk = k(R);
    let py3 = py2.sub(&rk);

    let v3xk = k(K2X);
    let v3yk = k(-K2Y);
    let dpx3 = px3.mul(&v3xk);
    let dpy3 = py3.mul(&v3yk);
    let dot3 = dpx3.add(&dpy3);
    let clamped = dot3.min(&k(K1Z * R)).max(&k(0.0));
    let ox = clamped.mul(&v3xk);
    let oy = clamped.mul(&v3yk);
    let qx = px3.sub(&ox);
    let qy = py3.sub(&oy);
    let len = length2(&qx, &qy).sqrt();

    let t1 = py3.mul(&v3xk);
    let t2 = px3.mul(&v3yk);
    let cross = t1.sub(&t2);
    let zero = k(0.0);
    let pos = cross.ge(&zero);
    let one = k(1.0);
    let negone = k(-1.0);
    let sgn = pos.select(&one, &negone);
    len.mul(&sgn)
}

/// Gyroid triply-periodic minimal surface, evaluated directly as a
/// 3-variable implicit field (`sin(x)cos(y) + sin(y)cos(z) + sin(z)cos(x)`)
/// with a second, higher-frequency detail octave — the closed-form
/// technique widely used in the raymarching/SDF shader community as an
/// infill/lattice primitive.
///
/// - Shader: "gyroid SDF"
///   <https://www.shadertoy.com/view/wtfSRS>
/// - Author: zzggbb (ShaderToy handle), posted 2019-07-17.
/// - License: ShaderToy default (CC BY-NC-SA 3.0); the shader's own license
///   declaration could not be confirmed — ShaderToy's bot-verification
///   blocks automated fetch of the page.
/// - Fetched: 2026-08-27.
/// - Simplified: the raymarch loop is dropped entirely — this evaluates the
///   implicit gyroid field directly at (x, y, z), a true closed-form 2D
///   slice rather than a stepped ray. Exact GLSL was not transcribed (fetch
///   blocked); this reimplements the standard gyroid formula the cited
///   shader is an example of. A second, higher-frequency/lower-amplitude
///   gyroid term is layered in as detail (a common technique in gyroid
///   infill shaders). The raw implicit value is returned rather than the
///   corrected pseudo-distance some implementations multiply in.
fn gyroid_slice() -> Kernel {
    fn gyroid(x: &Kernel, y: &Kernel, z: &Kernel) -> Kernel {
        let sx = x.sin();
        let cy = y.cos();
        let sy = y.sin();
        let cz = z.cos();
        let sz = z.sin();
        let cx = x.cos();
        let t1 = sx.mul(&cy);
        let t2 = sy.mul(&cz);
        let t3 = sz.mul(&cx);
        let s = t1.add(&t2);
        s.add(&t3)
    }
    let x = viewport(Kernel::x(), 6.0);
    let y = viewport(Kernel::y(), 6.0);
    let z = Uniform::new(0.0).kernel();

    let g1 = gyroid(&x, &y, &z);

    let detail_f = k(3.0);
    let xd = x.mul(&detail_f);
    let yd = y.mul(&detail_f);
    let zd = z.mul(&detail_f);
    let g2 = gyroid(&xd, &yd, &zd);

    let amp = k(0.25);
    let g2s = g2.mul(&amp);
    g1.add(&g2s)
}

/// Classic multi-sine "plasma" effect: axis-aligned, diagonal, and radial
/// sine waves summed and animated by a time parameter.
///
/// - Shader: "Plasma 90x" ("an oldskool plasma effect")
///   <https://www.shadertoy.com/view/4ssGR7>
/// - Author: bitek (ShaderToy handle), posted 2013-04-16.
/// - License: ShaderToy default (CC BY-NC-SA 3.0); the shader's own license
///   declaration could not be confirmed — ShaderToy's bot-verification
///   blocks automated fetch of the page.
/// - Fetched: 2026-08-27.
/// - Simplified: exact GLSL was not transcribed (fetch blocked); this
///   reimplements the standard four-term plasma sum (axis + diagonal +
///   radial sines) the cited shader is a classic example of, rather than
///   its specific palette/post-processing. The kernel's clock — a uniform,
///   because it is one value for a whole frame — stands in for ShaderToy's
///   `iTime`.
fn plasma() -> Kernel {
    let x = viewport(Kernel::x(), 6.0);
    let y = viewport(Kernel::y(), 6.0);
    let t = Uniform::new(0.0).kernel();

    let f1 = k(1.0);
    let xt = x.mul(&f1);
    let term1arg = xt.add(&t);
    let term1 = term1arg.sin();

    let f2 = k(1.3);
    let yt = y.mul(&f2);
    let term2arg = yt.add(&t);
    let term2 = term2arg.sin();

    let f3 = k(0.7);
    let xy = x.add(&y);
    let xyt = xy.mul(&f3);
    let term3arg = xyt.add(&t);
    let term3 = term3arg.sin();

    let r = length2(&x, &y).sqrt();
    let f4 = k(1.7);
    let rt = r.mul(&f4);
    let term4arg = rt.add(&t);
    let term4 = term4arg.sin();

    let s12 = term1.add(&term2);
    let s123 = s12.add(&term3);
    let s1234 = s123.add(&term4);
    let quarter = k(0.25);
    s1234.mul(&quarter)
}

/// Domain-warped fractional-Brownian-motion pattern:
/// `f(p) = fbm(p + k*fbm(p + offset))`.
///
/// - Shader: "Domain Warping" article / example
///   <https://www.shadertoy.com/view/4s23zzM>
/// - Author: Inigo Quilez (iq)
/// - Source: <https://iquilezles.org/articles/warp/>
/// - License: no explicit license stated on iquilezles.org; the linked
///   ShaderToy example's declared license could not be confirmed (ShaderToy
///   blocks automated fetch), treated conservatively as CC BY-NC-SA 3.0.
/// - Fetched: 2026-08-27.
/// - Simplified: the article's value/gradient noise (texture- or
///   hash-function-backed) is replaced by the standard
///   `fract(sin(dot(p,k))*c)` GLSL pseudo-hash idiom (no textures/buffers
///   are representable in this e-graph); fbm is truncated to 2 octaves; the
///   warp is a single level with a scalar offset field reused for both
///   coordinates. The article's own recipe warps twice with a
///   2-component field each time — this port keeps only the first level,
///   to stay inside the corpus's ~30-400 node band (see the module doc's
///   "what was tried and abandoned").
/// - Numerically ill-conditioned by construction, documented rather than
///   "fixed": `hash()`'s `fract(sin(d)*43758.547)` multiplies `sin(d)` by a
///   huge constant *before* subtracting `floor`, so any conforming
///   evaluator's rounding latitude that CLAUDE.md's "Floating point at the
///   edges" explicitly licenses (`MulAdd` fusing one rounding instead of
///   two; an e-graph-extracted form associating `Add(Mul,Mul)` differently)
///   is amplified past `floor`/`fract`'s cancellation into an output that
///   two independently-correct evaluators are not guaranteed to agree on —
///   occasionally not even to the same integer. This is the *only* kernel
///   in this corpus using that idiom, which is why `egraph_off_on`'s raw
///   `oracle()` diff reports it an order of magnitude above every other
///   kernel; it is not a compiler defect (see
///   `pixelflow-pipeline/tests/domain_warp_fbm_hash_conditioning.rs`, whose
///   module doc has the full bisection against an independent `f64`
///   reference, and which is the check to consult — or extend — before
///   treating a large `same_form`/`cross_form` number here as a miscompile).
fn domain_warp_fbm() -> Kernel {
    fn hash(x: &Kernel, y: &Kernel) -> Kernel {
        let kx = k(127.1);
        let ky = k(311.7);
        let xkx = x.mul(&kx);
        let yky = y.mul(&ky);
        let d = xkx.add(&yky);
        let s = d.sin();
        let c = k(43_758.547);
        let v = s.mul(&c);
        let f = v.floor();
        v.sub(&f) // fract(v) in [0, 1).
    }
    fn fbm2(x: &Kernel, y: &Kernel) -> Kernel {
        let n0 = hash(x, y);
        let two = k(2.0);
        let x2 = x.mul(&two);
        let y2 = y.mul(&two);
        let ox = k(7.3);
        let oy = k(1.7);
        let x2o = x2.add(&ox);
        let y2o = y2.add(&oy);
        let n1 = hash(&x2o, &y2o);
        let half = k(0.5);
        let quarter = k(0.25);
        let n0h = n0.mul(&half);
        let n1q = n1.mul(&quarter);
        n0h.add(&n1q)
    }
    let x = viewport(Kernel::x(), 4.0);
    let y = viewport(Kernel::y(), 4.0);

    let ox = k(5.2);
    let oy = k(1.3);
    let xo = x.add(&ox);
    let yo = y.add(&oy);
    let q = fbm2(&xo, &yo);

    let kwarp = k(4.0);
    let qk = q.mul(&kwarp);
    let wx = x.add(&qk);
    let oy2 = k(3.1);
    let qk_oy = qk.add(&oy2);
    let wy = y.add(&qk_oy);

    fbm2(&wx, &wy)
}

/// N-fold kaleidoscope: fold the polar angle into a repeating wedge (mirror
/// symmetry via `floor` + `abs`), reconstruct Cartesian coordinates, and
/// evaluate a striped pattern with a hard-threshold `If` branch plus a
/// radial ring modulation.
///
/// - Shader: "Kaleidoscope Tutorial"
///   <https://www.shadertoy.com/view/WdcSRr>
/// - Author: deliaev (ShaderToy handle), posted 2020-07-22.
/// - License: ShaderToy default (CC BY-NC-SA 3.0); the shader's own license
///   declaration could not be confirmed — ShaderToy's bot-verification
///   blocks automated fetch of the page.
/// - Fetched: 2026-08-27.
/// - Simplified: exact GLSL was not transcribed (fetch blocked); this
///   reimplements the standard polar-fold kaleidoscope technique (angle
///   mod-folded into a wedge, then mirrored) the cited shader teaches, with
///   its own simple striped/thresholded pattern in place of a sampled
///   texture.
fn kaleidoscope_fold() -> Kernel {
    const SEGMENTS: f32 = 6.0;

    let x = viewport(Kernel::x(), 4.0);
    let y = viewport(Kernel::y(), 4.0);

    let r = length2(&x, &y).sqrt();
    let theta = y.atan2(&x);

    // Fold theta into [-seg/2, seg/2]: theta - seg*floor(theta/seg + 0.5).
    let seg = k(TAU / SEGMENTS);
    let half = k(0.5);
    let ts = theta.div(&seg);
    let tsh = ts.add(&half);
    let n = tsh.floor();
    let ns = n.mul(&seg);
    let folded = theta.sub(&ns);
    let mirrored = folded.abs();

    let cm = mirrored.cos();
    let sm = mirrored.sin();
    let fx = r.mul(&cm);
    let fy = r.mul(&sm);

    let freq = k(8.0);
    let fxf = fx.mul(&freq);
    let fyf = fy.mul(&freq);
    let sp = fxf.sin();
    let cp = fyf.cos();
    let pattern = sp.mul(&cp);

    let zero = k(0.0);
    let branch_cond = pattern.gt(&zero);
    let one = k(1.0);
    let negone = k(-1.0);
    let branch = branch_cond.select(&one, &negone);
    let stripe = branch.mul(&pattern); // == |pattern|, via a genuine If.

    let ring_f = k(5.0);
    let rf = r.mul(&ring_f);
    let ring = rf.sin();

    let blend = k(0.5);
    let stripe_h = stripe.mul(&blend);
    let ring_h = ring.mul(&blend);
    stripe_h.add(&ring_h)
}

/// Three-ball metaball field: sum of inverse-square "energy" contributions,
/// thresholded to a hard silhouette (`If`) and blended with a softened
/// version of the same threshold.
///
/// - Shader: "Metaball", posted 2013 (a simple 2D metaballs shader).
///   <https://www.shadertoy.com/view/Xdl3Wl>
/// - Author: not resolved — ShaderToy's bot-verification blocks automated
///   fetch of the page, and the handle did not surface via web search.
/// - License: ShaderToy default (CC BY-NC-SA 3.0), unconfirmed per-shader.
/// - Fetched: 2026-08-27.
/// - Technique origin: the underlying metaball/"blobby object" field is Jim
///   Blinn's ("A Generalization of Algebraic Surface Drawing," ACM ToG
///   1(3), 1982) — this port implements that classic sum-of-fields
///   technique (which the cited shader is one of many modern examples of)
///   rather than transcribing the cited shader's exact GLSL (not
///   fetchable).
fn metaballs() -> Kernel {
    // `ball_at`: (center_x, center_y, radius_squared), grouped into one
    // tuple so the builder stays under clippy's/CLAUDE.md's argument-count
    // limit.
    fn ball(x: &Kernel, y: &Kernel, ball_at: (f32, f32, f32)) -> Kernel {
        let (cx, cy, r2) = ball_at;
        let cxk = k(cx);
        let cyk = k(cy);
        let dx = x.sub(&cxk);
        let dy = y.sub(&cyk);
        let d2 = length2(&dx, &dy);
        let eps = k(1e-3);
        let d2s = d2.max(&eps);
        let r2k = k(r2);
        r2k.div(&d2s)
    }
    let x = viewport(Kernel::x(), 3.0);
    let y = viewport(Kernel::y(), 3.0);

    let e1 = ball(&x, &y, (-0.6, 0.0, 0.25));
    let e2 = ball(&x, &y, (0.5, 0.3, 0.2));
    let e3 = ball(&x, &y, (0.0, -0.5, 0.18));
    let e12 = e1.add(&e2);
    let field = e12.add(&e3);

    let threshold = k(1.0);
    let hard_cond = field.ge(&threshold);
    let one = k(1.0);
    let zero = k(0.0);
    let hard = hard_cond.select(&one, &zero);

    // Poor-man's smoothstep-ish soft blend: clamp((field-thr)*4+0.5, 0, 1).
    let diff = field.sub(&threshold);
    let four = k(4.0);
    let scaled = diff.mul(&four);
    let halfk = k(0.5);
    let biased = scaled.add(&halfk);
    let soft = biased.min(&k(1.0)).max(&k(0.0));

    let hardh = hard.mul(&halfk);
    let softh = soft.mul(&halfk);
    hardh.add(&softh)
}

/// Cubic Julia set (`z -> z^3 + c` for FIXED c, `z0` = pixel position), fixed
/// at 5 unrolled iterations with escape-freeze, smooth-colored from the
/// final (frozen) modulus via the classic `n - log2(log2(|z|))`-family
/// escape-time estimate.
///
/// - Shader: "Julia - Distance 2" — "an SDF for the Julia set of f(z)=z^3+C"
///   <https://www.shadertoy.com/view/3llyzl>
/// - Author: Inigo Quilez (iq)
/// - License: CC BY-NC-SA 3.0 (confirmed).
/// - Fetched: 2026-08-27.
/// - Simplified: 5 fixed unrolled iterations rather than a data-dependent
///   distance-estimate raymarch; escape is an `If` freeze, not an early
///   `break`; smooth coloring is evaluated once from the final frozen z
///   rather than iq's true continuous per-iteration distance estimate (this
///   kernel has no loop-carried iteration counter to make that exact).
///   Exact GLSL was not transcribed (ShaderToy fetch blocked) — this
///   reimplements the standard cubic-Julia escape-time algorithm.
fn julia_set() -> Kernel {
    const ITERS: usize = 5;
    const BAILOUT2: f32 = 100.0;
    const CX: f32 = -0.4;
    const CY: f32 = 0.6;

    let mut a = KernelBuilder::default();
    let mut zx = a.graft(&viewport(Kernel::x(), 1.6));
    let mut zy = a.graft(&viewport(Kernel::y(), 1.6));
    let cx = a.constant(CX);
    let cy = a.constant(CY);
    let bail = a.constant(BAILOUT2);
    let two = a.constant(2.0);

    for _ in 0..ITERS {
        let r2 = norm_squared(&mut a, zx, zy);
        let escaped = a.ge(r2, bail);

        // z^2 = (zx^2 - zy^2, 2*zx*zy).
        let zx2 = a.mul(zx, zx);
        let zy2 = a.mul(zy, zy);
        let z2x = a.sub(zx2, zy2);
        let zxzy = a.mul(zx, zy);
        let z2y = a.mul(zxzy, two);

        // z^3 = z^2 * z.
        let a1 = a.mul(z2x, zx);
        let a2 = a.mul(z2y, zy);
        let z3x = a.sub(a1, a2);
        let a3 = a.mul(z2x, zy);
        let a4 = a.mul(z2y, zx);
        let z3y = a.add(a3, a4);

        let new_zx = a.add(z3x, cx);
        let new_zy = a.add(z3y, cy);

        zx = a.select(escaped, zx, new_zx);
        zy = a.select(escaped, zy, new_zy);
    }

    let r2f = norm_squared(&mut a, zx, zy);
    let eps = a.constant(1.0001);
    let r2s = a.max(r2f, eps);
    let l1 = a.log2(r2s);
    let halfk = a.constant(0.5);
    let l1h = a.mul(l1, halfk);
    let floor_eps = a.constant(0.0001);
    let l1he = a.max(l1h, floor_eps);
    let l2 = a.log2(l1he);
    let itersk = a.constant(ITERS as f32);
    let root = a.sub(itersk, l2);
    a.finish(root)
}

/// Radial vignette plus a thin highlight ring, both built from the standard
/// GLSL `smoothstep` — the cubic Hermite `t*t*(3-2t)` curve — evaluated with
/// `MulAdd` so `(3-2t)` is a genuine fused multiply-add.
///
/// - Source: "smoothstep" glossary entry
///   <https://thebookofshaders.com/glossary/?search=smoothstep>
/// - Author: Patricio Gonzalez Vivo (The Book of Shaders), copyright 2015.
/// - License: Book of Shaders site-wide license (Creative Commons
///   Attribution-NonCommercial-ShareAlike); the exact version was not
///   visible in the fetched excerpt.
/// - Fetched: 2026-08-27.
/// - Simplified: this is the bare `smoothstep` primitive applied directly
///   as a radial falloff and a ring, not transcribed from any single
///   specific ShaderToy vignette shader — `smoothstep`-as-vignette is the
///   standard, widely-taught technique the glossary entry itself describes.
fn smoothstep_vignette() -> Kernel {
    // smoothstep(e0, e1, x) = let t = clamp((x-e0)/(e1-e0), 0, 1) in
    // t*t*(3-2t), with (3-2t) computed as MulAdd(t, -2, 3).
    fn smoothstep(e0: f32, e1: f32, x: &Kernel) -> Kernel {
        let e0k = k(e0);
        let e1k = k(e1);
        let num = x.sub(&e0k);
        let den = e1k.sub(&e0k);
        let raw = num.div(&den);
        let t = raw.min(&k(1.0)).max(&k(0.0));
        let negtwo = k(-2.0);
        let three = k(3.0);
        let poly = t.mul_add(&negtwo, &three); // 3 - 2t
        let t2 = t.mul(&t);
        t2.mul(&poly)
    }

    let x = viewport(Kernel::x(), 3.0);
    let y = viewport(Kernel::y(), 3.0);
    let r = length2(&x, &y).sqrt();

    let vig_ss = smoothstep(0.6, 1.8, &r);
    let one = k(1.0);
    let vig = one.sub(&vig_ss);

    let ring_in = smoothstep(0.9, 1.0, &r);
    let ring_out = smoothstep(1.0, 1.1, &r);
    let ring = ring_in.sub(&ring_out);

    let vig_w = k(0.7);
    let ring_w = k(0.3);
    let vigw = vig.mul(&vig_w);
    let ringw = ring.mul(&ring_w);
    vigw.add(&ringw)
}

/// Torus SDF (`sdTorus`), evaluated as a genuine 3-input field over (X, Y,
/// Z) — a true slice through the 3D shape needs no raymarch, the distance
/// function is closed-form. Unioned (`min`) with a second, smaller torus for
/// scene composition.
///
/// - Shader: "Signed Distance Functions" article — `sdTorus`, playlist
///   <https://www.shadertoy.com/playlist/43cXRl>
/// - Author: Inigo Quilez (iq)
/// - Source: <https://iquilezles.org/articles/distfunctions/>
/// - License: no explicit license stated on iquilezles.org; the linked
///   ShaderToy playlist's per-shader licenses could not be confirmed
///   (ShaderToy blocks automated fetch), treated conservatively as
///   CC BY-NC-SA 3.0.
/// - Fetched: 2026-08-27.
/// - Simplified: no camera/raymarch — the SDF is evaluated directly at
///   (x, y, z) as a genuine 3-variable field, in place of stepping a ray
///   through it; the second torus (union) is this port's own addition for
///   scene composition, not part of the cited article.
fn torus_slice() -> Kernel {
    // `p`: (x, y, z); `radii`: (major, minor) — grouped into tuples so the
    // builder stays under clippy's/CLAUDE.md's argument-count limit.
    fn torus(p: (&Kernel, &Kernel, &Kernel), radii: (f32, f32)) -> Kernel {
        let (x, y, z) = p;
        let (major, minor) = radii;
        let qx = length2(x, z).sqrt();
        let majork = k(major);
        let qx2 = qx.sub(&majork);
        let d = length2(&qx2, y).sqrt();
        let minork = k(minor);
        d.sub(&minork)
    }
    let x = viewport(Kernel::x(), 3.0);
    let y = viewport(Kernel::y(), 3.0);
    let z = Uniform::new(0.0).kernel();

    let t1 = torus((&x, &y, &z), (1.0, 0.35));

    let zoff = k(0.8);
    let z2 = z.sub(&zoff);
    let t2 = torus((&x, &y, &z2), (0.5, 0.15));

    t1.min(&t2)
}

/// Held-out shader names in manifest order.
pub const SHADERTOY_KERNEL_NAMES: [&str; 12] = [
    "cosine_palette",
    "smooth_min_scene",
    "mandelbrot_distance",
    "star_sdf",
    "gyroid_slice",
    "plasma",
    "domain_warp_fbm",
    "kaleidoscope_fold",
    "metaballs",
    "julia_set",
    "smoothstep_vignette",
    "torus_slice",
];

/// The five original named production kernels, in manifest order.
pub const NAMED_KERNEL_NAMES: [&str; 5] = ["swirl", "circle_sdf", "poly", "redundant", "normalize"];

/// sin(sqrt(x*x + y*y) * freq) * amp + bias — the swirl shader core.
fn swirl() -> Kernel {
    let x = Kernel::x();
    let y = Kernel::y();
    let xx = x.mul(&x);
    let yy = y.mul(&y);
    let d = xx.add(&yy);
    let s = d.sqrt();
    let kf = k(3.0);
    let sf = s.mul(&kf);
    let sn = sf.sin();
    let ka = k(0.5);
    let prod = sn.mul(&ka);
    let kb = k(0.5);
    prod.add(&kb)
}

/// Circle SDF: sqrt((x-cx)^2 + (y-cy)^2) - r.
fn circle_sdf() -> Kernel {
    let x = Kernel::x();
    let y = Kernel::y();
    let cx = k(0.3);
    let cy = k(-0.2);
    let dx = x.sub(&cx);
    let dy = y.sub(&cy);
    let dx2 = dx.mul(&dx);
    let dy2 = dy.mul(&dy);
    let sum = dx2.add(&dy2);
    let dist = sum.sqrt();
    let r = k(0.5);
    dist.sub(&r)
}

/// FMA-bait polynomial: a*x*x + b*x + c (Horner-able, fusion-able).
fn poly() -> Kernel {
    let x = Kernel::x();
    let ka = k(2.0);
    let kb = k(-3.0);
    let kc = k(1.0);
    let xx = x.mul(&x);
    let ax2 = ka.mul(&xx);
    let bx = kb.mul(&x);
    let s1 = ax2.add(&bx);
    s1.add(&kc)
}

/// Redundancy bait: (x+y)*(x+y) + 2*(x+y) — CSE + distribution territory.
fn redundant() -> Kernel {
    let x = Kernel::x();
    let y = Kernel::y();
    let s = x.add(&y);
    let s2 = s.mul(&s);
    let two = k(2.0);
    let ts = two.mul(&s);
    s2.add(&ts)
}

/// Division/sqrt bait: x / sqrt(x*x + y*y) (normalize — rsqrt rewrites).
fn normalize() -> Kernel {
    let x = Kernel::x();
    let y = Kernel::y();
    let xx = x.mul(&x);
    let yy = y.mul(&y);
    let d = xx.add(&yy);
    let s = d.sqrt();
    x.div(&s)
}

/// Resolve any manifest kernel name — one of [`NAMED_KERNEL_NAMES`] or of
/// [`SHADERTOY_KERNEL_NAMES`] — to its kernel.
#[must_use]
pub fn named_kernel(name: &str) -> Option<Kernel> {
    match name {
        "swirl" => Some(swirl()),
        "circle_sdf" => Some(circle_sdf()),
        "poly" => Some(poly()),
        "redundant" => Some(redundant()),
        "normalize" => Some(normalize()),
        _ => named_shadertoy_kernel(name),
    }
}

/// Resolve a name from [`SHADERTOY_KERNEL_NAMES`] to its kernel.
/// [`named_kernel`] falls back to this for any name outside the five
/// original production kernels.
#[must_use]
pub fn named_shadertoy_kernel(name: &str) -> Option<Kernel> {
    match name {
        "cosine_palette" => Some(cosine_palette()),
        "smooth_min_scene" => Some(smooth_min_scene()),
        "mandelbrot_distance" => Some(mandelbrot_distance()),
        "star_sdf" => Some(star_sdf()),
        "gyroid_slice" => Some(gyroid_slice()),
        "plasma" => Some(plasma()),
        "domain_warp_fbm" => Some(domain_warp_fbm()),
        "kaleidoscope_fold" => Some(kaleidoscope_fold()),
        "metaballs" => Some(metaballs()),
        "julia_set" => Some(julia_set()),
        "smoothstep_vignette" => Some(smoothstep_vignette()),
        "torus_slice" => Some(torus_slice()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_declared_name_resolves() {
        for name in SHADERTOY_KERNEL_NAMES {
            assert!(
                named_shadertoy_kernel(name).is_some(),
                "{name} must resolve to a builder"
            );
        }
        assert!(named_shadertoy_kernel("does_not_exist").is_none());
    }

    #[test]
    fn every_named_production_kernel_resolves() {
        for name in NAMED_KERNEL_NAMES {
            assert!(named_kernel(name).is_some(), "{name} must resolve");
            assert!(
                named_shadertoy_kernel(name).is_none(),
                "{name} is not a ShaderToy port"
            );
        }
        assert!(named_kernel("julia_set").is_some());
        assert!(named_kernel("does_not_exist").is_none());
    }

    #[test]
    fn names_are_unique() {
        for (i, a) in SHADERTOY_KERNEL_NAMES.iter().enumerate() {
            for b in &SHADERTOY_KERNEL_NAMES[i + 1..] {
                assert_ne!(a, b, "duplicate kernel name {a}");
            }
        }
    }

    #[test]
    fn node_counts_stay_in_the_corpus_realistic_band() {
        // `arena.len()` — the arena's actual entry count — not
        // `node_count_subtree` (which re-walks a shared node once per
        // *reference* and is meant for BwdGenerator's largely tree-shaped
        // synthetic output). The fractal kernels here deliberately reuse
        // per-iteration state across several downstream consumers — real
        // sharing that both the JIT (`compile`) and the scalar
        // oracle's memoized evaluator (`eval.rs`'s per-`ExprId` memo table)
        // compile/evaluate once each, so `arena.len()` is what "expression
        // size" actually means for these — `node_count_subtree` explodes
        // combinatorially (a fully-unrolled-tree count) on exactly this
        // pattern without describing anything real about compiled cost.
        for name in SHADERTOY_KERNEL_NAMES {
            let kernel = named_shadertoy_kernel(name).expect("known kernel");
            let (arena, _) = kernel.parts();
            let n = arena.len();
            assert!(
                (15..=400).contains(&n),
                "{name}: {n} arena nodes outside the corpus's realistic band \
                 (~30-400, generous floor of 15 for the simplest ports)"
            );
        }
    }
}
