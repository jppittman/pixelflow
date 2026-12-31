# pixelflow-graphics/src/ui

**Is.** A [graphics](../../intent.md) surface that gives premultiplied colour
and a reply at each point, plus a pure step from input and interaction state
to the next state and an optional action.

## Owns
- [`Surface`](mod.rs) pairs `Rgba`, a `RecordKernel<Reply>` and a flat list of
  controls. `at` transforms the picture, reply and every slider value map
  together. `center` expresses a translation in these same local coordinates.
- `select` chooses a whole surface and retains both sets of controls. `over`
  blends ink and takes the first non-passing reply. `modal` replaces the focus
  scope. A clip governs acquisition. A captured slider can continue outside.
- [Layout](layout.rs) places centred cells. [Paint](paint.rs) supplies feedback
  and meters. [Labels](caption.rs) validate glyphs and bake padded [text](../fonts/intent.md).
- [Regions](regions.rs) places a bounded stack from a presentation table.
  The last covering cell supplies both material and pointer reply. Inactive
  slots pass through and blocked cells never activate a choice. Replacing
  the snapshot keeps both compiled projections and the keyboard order.
- [Catalog](catalog.rs) selects a page of actual offers and maps controls to
  values. Browsing changes a cursor. Selection and persistence belong to the app.

## Never
- No second hit-test geometry, callbacks, platform event loop or application
  commands. The host supplies device identities and ordered occurrences.
- A control ID and its shortcuts must be unambiguous within a focus scope.
  A sampled reply must come from the presented menu or its active capture.

## Contract
- [Mnemonic](caption.rs) pairs a caption with its first matching letter or
  digit. ASCII matching ignores case. Bind its key to the control. Its
  label sets that letter in the bold one of two [`Faces`](caption.rs), and the
  whole run stays one glyph. A glyph cache can use the character index.
- [`color` and `reply`](mod.rs) expose independent demands. Compile paint for
  a [frame](../render/intent.md) and replies only at active pointer positions.
- [`Surface::pointers` and `captured`](input.rs) prepare a `Picker` per positive
  batch size. `bind` and `sample_with_inputs` update uniforms and tables.
  [RecordManifold](../../../pixelflow-core/src/lattice/manifold/record.rs)
  reports surviving input axes, so an unused coordinate need not be supplied.
- `State::step` consumes `Input` and returns `(State, Option<Action>)`. Deliver
  `Blur` on a scope change. The application retains state between events.

## Enforced by
[Menu tests](../../tests/menu.rs) check duplicate IDs, modal shortcuts, shared
stencils, simultaneous pointers, nonlinear placements and captured drags.
[Catalog tests](../../tests/catalog.rs) cover partial pages and both byte orders.
[The menu example](../../examples/menu.rs) wires up the two projections.

## Behind
As of 2026-12-22 the picker uses CPU record collapse even when paint targets
a device. [Caption creation](caption.rs) bakes a fresh table per call. Reuse
the returned kernel for unchanged text and bind feedback separately.

## Decided in
[Menus and HUDs](../../README.md#menus-and-huds) ·
[Material origins](../../../docs/graphics/2026-12-15-every-material-has-an-origin.md) ·
[Product types](../../../docs/language/2026-12-15-product-types.md) ·
[Module map](../../../docs/MODULES.md)
