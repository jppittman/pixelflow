# pixelflow-runtime/src/audio/backend

**Is.** The [runtime](../../../intent.md) adapter that prepares the shared
[audio scene](../../audio.rs) for the sample clock of a particular device.

## Owns
- [Target selection](mod.rs) exposes the worklet adapter on WASI. The shared
  `AudioScene` is one kernel and the starts it reads.
- [ALSA](../../platform/linux/audio.rs) and
  [AudioQueue](../../platform/macos/audio.rs) sinks open on a `CreateSink`
  message, on the default device or one that `RequestAudioDevices` listed. Only
  they read the platform's name for it. Each prepares the scene off the
  driver's thread and measures when the samples it pulls are heard.
- [The browser session](../../platform/web/session.rs) receives each context's rate.
  [Device::publish](../../platform/web/worklet.rs) sends the signal's resident modules to
  the host before transferring one device pointer to the processor. The
  [worklet](../../platform/web/worklet.js) owns the independent callback.

## Never
- Never compile, allocate or wait on a producer in the sample pull.
  Link all region shapes first. Keep captured tables alive with their programs.
- Do not advance sound by display refresh, and do not let a sink change what
  another plays. A sink reads a start's [slot](../slot.rs) and takes nothing
  from it. Lag stays between the driver and [the clock](../timeline.rs).
- Never panic or log on a bad sample in a callback. `render_frames` draws
  silence and returns an error, which the driver reports from another thread.
- Never mix here. Sounds are added, scaled and repeated by the kernel.
- Never give a kernel one `f32` of elapsed time. [Time](../start.rs) is whole
  seconds and samples, both exact, and a block ends at each whole second.
- Leave actual audio device calls to [platform](../../platform/intent.md)
  and compiled sample loops to [core](../../../../pixelflow/src/lattice/intent.md).

## Contract
- [`AudioScene::prepare`](../../audio.rs) uses `Lattice::compile_row`,
  with resident powers of two up to the 256-sample block. The rate is an argument. `export` and `with_image` allow a prior extraction to be linked.
- `AudioTarget::render` fills mono samples, the first heard at a given time.
  `render_frames` also handles interleaved output. `audio_stack` reserves a separate callback
  stack and `audio_render` lends the prepared buffer to one processor.

## Enforced by
[Audio tests](tests.rs) cover odd pulls, independent origins, lagging, late and
concurrent sinks,
long-running loops, refused signals and stale images.
[Offline checks](../../../examples/foldlight/web/verify.js) exercise the browser path.

## Behind
As of 2026-12-24 each worklet callback stack lives for the page. A new clock
measurement places later starts but does not correct a loop already playing.

## Decided in
[Scenes and sinks](../../../../docs/runtime/2026-12-24-a-scene-plays-on-many-sinks.md) ·
[Reusable sample domains](../../../../docs/MASTER_PLAN.md#what-gets-reused) ·
[Browser host](../../platform/web/intent.md) ·
[Module map](../../../../docs/MODULES.md)
