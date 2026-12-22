---
name: vesper-outfits
description: Create and review Vesper assets, outfit layers, shared motifs, joint placement and painter order using procedural PixelFlow kernels. Use for concept-to-kernel asset authoring, wardrobe changes, or visual fit checks.
---

# Vesper outfits and procedural assets

Vesper's asset pipeline goes from **concept art to procedural PixelFlow
`kernel!` kernels**. Read
[`pixelflow-kernel-author`](../pixelflow-kernel-author/SKILL.md) before
authoring or reviewing any asset kernel: write all geometry, SDFs, gradients,
lighting, textures, masks, and bounded folds inside `kernel! { ... }` — do not
build assets by converting concept art into SVGs, Ruby/Swift/ImageMagick scripts,
`.paths` exports, or baked `.rgba.z` raster atlases.

For existing wardrobe fit checks in this repo, start at
`pixelflow-graphics/examples/vesper_wardrobe.rs` and read `Outfit::layers` and
`vesper_wardrobe/drawing.rs`. The checked-in `.paths` files under
`vesper_wardrobe/layers/` are a legacy reference for the existing wardrobe
example; new and migrated Vesper assets (outfits, icons, weapons, effects) are
authored directly as procedural PixelFlow kernels. Keep editable sources and
concept art local.

## From concept art to procedural `kernel!` kernels

1. **Read the concept art for structure, not pixels.** Break the design into
   silhouette, major planes of light and shadow, materials (brass, silver, frost,
   cloth, emissive glow), repeating motifs, and one or two telling details.
2. **Author inside `kernel!` using `pixelflow-kernel-author` idioms.**
   - Give every shape, motif, medallion, weapon, and garment piece its own local
     origin `(0, 0)` (e.g., Vesper icons use canonical `[-36, 36]` space; outfits
     use the `280 × 320` bind frame with the head on a `1254 × 1254` canvas placed
     at `(109, 13)` with side `60`, preserving neck and wrist pivots).
   - Place, mirror, rotate, scale, and repeat pieces by **contramap** (`.at(u, v)`
     or explicit `(x: f32, y: f32)` helper arguments — never `X`/`Y` inside private
     helpers). Apply inverse transforms to pigment and coverage together so
     materials move with geometry.
   - Express repeated elements (rays, studs, petals, facets, ripples, flames) as
     bounded folds or polar symmetry, not unrolled copy-paste blocks or
     imperative pixel loops.
   - Use premultiplied compositing (`over`, additive/screen glow without blowing
     alpha) and local dark ink rims so silhouettes stay crisp over dark UI,
     meadow daylight, and moonlit stone.
   - Keep math out of the Rust `Kernel::` fluent builder; only use host
     combinators (`.at(...)`, `.select(...)`, `Rgba::mix`, `DiscreteManifold`)
     to wire tables, runtime-variable structure, or library field composition.
3. **Preserve joint ownership and painter order for outfits.**
   - Choose the joint that moves each piece. Share skin, boots, and hair across
     outfits.
   - Draw the cape and rear lining behind the legs, the front skirt over the
     thighs, and the sleeve lip over the upper arm.
   - Make the bracer enclose both edges of the forearm while exposing the wrist
     and elbow. Keep the boot cuff around the shin and the heel planted.
   - Select pieces in the existing order unless overlap genuinely differs.

## Check the result

Render a visual comparison against the concept art (or the existing baked asset
when migrating) and inspect it directly at both full size and half size. Iterate
on silhouette, rim weight, shading contrast, glow balance, and alignment before
retiring any legacy asset.

For the `vesper_wardrobe` example in this repo:

```sh
set -eu
cargo test -p pixelflow-graphics --example vesper_wardrobe
out=$(mktemp -d)
for outfit in starter plate; do
    cargo run --release -p pixelflow-graphics --example vesper_wardrobe -- "$outfit" 0 "$out/$outfit.rgba"
    magick -size 560x640 -depth 8 "rgba:$out/$outfit.rgba" "$out/$outfit.png"
done
printf '%s\n' "$out"
```

Check leg openings, cuff seams, belt, heel, cape edge, and trim (and for icons,
medallion rim symmetry, centerpiece readability, and dark-background contrast).
Hand poses 0 to 3 are rest, windup, strike, and follow-through; they change the
hand only. If the game rig is available, also inspect the moving joints
throughout the parry. State which poses and renders were actually checked.
