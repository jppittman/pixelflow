# pixelflow-runtime/src/audio/backend

**Is.** The [runtime](../../../intent.md) adapter that prepares the shared
[audio mixer](../../audio.rs) for the sample clock of a particular device.

## Owns
- [Target selection](mod.rs) exposes the worklet adapter on WASI. The shared
  `AudioScene` binds sounds and independent tracks before any sink opens.
- [ALSA](../../platform/linux/audio.rs) and
  [AudioQueue](../../platform/macos/audio.rs) sinks open on a `CreateSink`
  message. Each prepares the scene off the driver's thread and measures when
  the samples it pulls are heard.
- [The browser session](../../platform/web/session.rs) receives each context's rate.
  [Device::publish](worklet.rs) sends resident signal and gain modules to
  the host before transferring one device pointer to the processor. The
  [worklet](../../platform/web/worklet.js) owns the independent callback.

## Never
- Never compile, allocate or wait on a producer in the mixer’s sample pull.
  Link all region shapes first. Keep captured tables alive with their programs.
- Do not advance sound by display refresh, and do not let a sink change what
  another plays. A sink reads a track's [slot](../slot.rs) and takes nothing
  from it. Lag stays between the driver and [the clock](../timeline.rs).
- Never let a sink start a sound by its own count. [Time support](../domain.rs)
  clips a half-open interval before phase wrap. Reduce a periodic sample
  index before converting it to floating point.
- Leave actual audio device calls to [platform](../../platform/intent.md)
  and compiled sample loops to [core](../../../../pixelflow-core/src/lattice/intent.md).

## Contract
- [`AudioScene::prepare`](../../audio.rs) uses `Lattice::compile_x` or
  `compile_resampled` with resident powers of two up to the 256-sample mix
  block. `export` and `with_image` allow a prior extraction to be linked.
- `AudioTarget::render` fills mono samples, the first heard at a given time.
  `render_frames` also handles interleaved output. `audio_stack` reserves a separate callback
  stack and `audio_render` lends the prepared buffer to one processor.

## Enforced by
[Audio tests](tests.rs) cover odd pulls, independent origins, lagging, late and
concurrent sinks,
invalid amplitudes, stale images, resampling and overlays.
[Offline checks](../../../examples/foldlight/web/verify.js) exercise the browser path.

## Behind
As of 2026-12-24 each worklet callback stack lives for the page. A new clock
measurement places later starts but does not correct a loop already playing.

## Decided in
[Scenes and sinks](../../../../docs/runtime/2026-12-24-a-scene-plays-on-many-sinks.md) ·
[Reusable sample domains](../../../../docs/MASTER_PLAN.md#what-gets-reused) ·
[Browser host](../../platform/web/intent.md) ·
[Module map](../../../../docs/MODULES.md)
