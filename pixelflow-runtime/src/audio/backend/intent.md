# pixelflow-runtime/src/audio/backend

**Is.** The [runtime](../../../intent.md) adapter that prepares the shared
[audio mixer](../../audio.rs) for the sample clock of a particular device.

## Owns
- [Target selection](mod.rs) enables the native device adapter with `audio`
  and exposes the worklet adapter on WASI. The shared `AudioScene` binds
  sounds and independent windows before device preparation.
- [Native startup](../device.rs) implements `EngineTroupe::play_with_audio`.
  It prepares at `NativeAudioSink::default_sample_rate`, requests two channels
  and 512 frames, then keeps the sink alive across `play`. [ALSA](../../platform/linux/audio.rs)
  and [AudioQueue](../../platform/macos/audio.rs) own their OS resources.
- [The browser session](../../platform/web/session.rs) receives the audio rate.
  [Device::publish](worklet.rs) sends resident signal and gain modules to
  the host before transferring one device pointer to the processor. The
  [worklet](../../platform/web/worklet.js) owns the independent callback.

## Never
- Never compile, allocate or wait on a producer in the mixer’s sample pull.
  Link all region shapes first. Keep captured tables alive with their programs.
- Do not advance sound by display refresh. [Time support](../domain.rs)
  clips a half-open interval before phase wrap. Reduce a periodic sample
  index before converting it to floating point.
- Leave actual audio device calls to [platform](../../platform/intent.md)
  and compiled sample loops to [core](../../../../pixelflow-core/src/lattice/intent.md).

## Contract
- [`AudioScene::prepare`](../../audio.rs) and the [library builder](../library.rs)
  share [block preparation](../../../../pixelflow-core/src/lattice/manifold/blocks.rs)
  for continuous fields, gain envelopes and sampled loops. The target build
  supplies executable rows for 44.1 and 48 kHz, including periodic-table
  production and each power of two through the 256-sample mix block. Playback
  checks the sampled terms and shapes, then binds the application's tables.
  Other clocks specialize the stored extraction, as with `export` and
  `with_image`. A scene without an image still supports live compilation.
- `AudioTarget::render` fills mono samples. Native `render_frames` also
  handles interleaved output. `audio_stack` reserves a separate callback
  stack and `audio_render` lends the prepared buffer to one processor.

## Enforced by
[Audio tests](tests.rs) cover odd pulls, independent origins, queue overflow,
invalid amplitudes, stale images, resampling, crossfades and overlays.
[Offline checks](../../../examples/foldlight/web/verify.js) exercise the browser path.

## Behind
As of 2026-12-22 the worklet device and callback stack live for the page.
Native queued-block submission via [display messages](../../display/messages.rs)
is a separate path from the prepared mixer and has different buffering rules.

## Decided in
[Reusable sample domains](../../../../docs/MASTER_PLAN.md#what-gets-reused) ·
[Browser host](../../platform/web/intent.md) ·
[Module map](../../../../docs/MODULES.md)
