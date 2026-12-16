# Every material has an origin

**Status:** Proposed

**Created:** 2026-12-15

**Verified against:** `beca6e3ea5bc746fd38696a2928d044f2902eb04`

**Every material exists in its own coordinate system. The caller supplies
the relationship between coordinate systems.**

If we do `Manifold<T>` again, the goal is to make a surface this easy to
write and this easy to read. Here is the old
[`Surface`](https://github.com/jppittman/pixelflow/blob/3cc562724244ab3886637d8a13607cde92004153/pixelflow-graphics/src/scene3d.rs#L346-L369)
in the retired `kernel!` syntax, with the intersection test abbreviated.

```rust
kernel!(pub struct Surface = |
    geometry: kernel,
    material: kernel,
    background: kernel
| Jet3 -> Field {
    let t = geometry;
    let mask = /* valid intersection */;

    let hx = X * t;
    let hy = Y * t;
    let hz = Z * t;

    let mat_val = material.at(hx, hy, hz, W);
    let bg_val = background;

    mask.select(mat_val, bg_val)
});
```

Look how little this knows about the material.

The prettiest line is `let bg_val = background;`. The geometry tells us
how far along the ray to go. We give the material the point we found.
The background still sees the original ray. There is nothing to undo,
because only the argument to the material changed.

## A ray can start somewhere else

The surface above assumes a ray from the origin. After a bounce, the next
ray starts where the last one landed.
[`PathJet`](https://github.com/jppittman/pixelflow/blob/3cc562724244ab3886637d8a13607cde92004153/pixelflow-core/src/jet/path_jet.rs#L28-L40)
made each coordinate rich enough to say that.

```rust
pub struct PathJet<T = Field> {
    pub val: T,
    pub dir: T,
}
```

One coordinate along the ray is `val + t * dir`. With `PathJet<Jet3>`,
both the origin and the direction carried screen derivatives. At a
[reflection](https://github.com/jppittman/pixelflow/blob/3cc562724244ab3886637d8a13607cde92004153/pixelflow-graphics/src/scene3d.rs#L848-L867),
the caller kept the hit point, changed the direction and handed the next
scene another ray.

## Give the result the same freedom

Imagine a volume slider centered at its own origin. Its ends are at
`X = -1` and `X = 1`. The same local expression `(X + 1) * 0.5` tells the
material where to paint the fill and what volume a press requests.
Put the slider on a plane, reverse it, then cover part of it.

**It should take one coordinate map to move the whole slider and one
selection to cover it.** A caller composing the scene should have no
opportunity to move the paint and leave the response behind. The surface
should know as little about a pure response to input as it knew about
the checkerboard.

The telling test is a cover painted exactly like the slider underneath.
Adding it should leave every pixel unchanged and prevent a press there
from changing the volume. The spatial choice still matters even when the
compiler can erase it from the picture.

Today's [`KernelFn::at`](../../pixelflow-core/src/kernel_fn.rs) already
composes arguments for any result type. [`Hit::select`](../../pixelflow-graphics/src/scene3d.rs)
already chooses a whole color. The open question is how to keep both
properties as the result grows richer. The [compiled manifold](../DENOTATION.md#5-the-lattice-and-evaluation)
and its storage representation can remain separate decisions.
