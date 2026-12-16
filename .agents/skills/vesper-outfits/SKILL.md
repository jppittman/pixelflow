---
name: vesper-outfits
description: Create and review Vesper outfit layers, shared motifs, joint placement and painter order in the PixelFlow wardrobe example. Use for wardrobe shader changes or visual fit checks.
---

# Vesper outfits

Start at `pixelflow-graphics/examples/vesper_wardrobe.rs`. Read `Outfit::layers`
and `vesper_wardrobe/drawing.rs` before changing the art. A clean checkout
contains the derived `.paths` files. Rendering needs neither the source SVGs
nor the private game's atlas. Keep editable sources and reference images local.

## From a concept to a layer

Redraw the silhouette, joint overlap, shading and trim in that order.
Use the 280 × 320 bind drawing. The head alone occupies a 1254 × 1254 canvas
placed at (109, 13) with side 60. Preserve the neck and wrist pivots.

Follow a nearby layer's paint records. Supply opacity, local bounds, a solid
RGB color or ordered gradient stops, then closed contours using M, L, Q and Z.
Keep holes oriented opposite their outer contour. For repeated ornaments,
use the same motif name and geometry with invertible placement matrices.
Apply the inverse to pigment and coverage together through `.at()`. Let
the compiler decide which fields to share or sample.

Choose the joint that moves each piece. Share skin, boots and hair across
outfits. Draw the cape and rear lining behind the legs, the front skirt over
the thighs, and the sleeve lip over the upper arm. Make the bracer enclose
both edges of the forearm while exposing the wrist and elbow. Keep the boot
cuff around the shin and the heel planted. A new outfit should select pieces
in the existing order unless its overlap genuinely differs.

## Check the result

From the repository root run the example tests, then render the affected
outfit and a second outfit that shares the edited piece.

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

Inspect at full size and half size. Check leg openings, cuff seams, belt,
heel, cape edge and trim. Hand poses 0 to 3 are rest, windup, strike and
follow-through. They change the hand only. If the game rig is available,
also inspect the moving joints throughout the parry. State which poses
were actually checked.
