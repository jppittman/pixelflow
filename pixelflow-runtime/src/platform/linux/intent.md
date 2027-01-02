# pixelflow-runtime/src/platform/linux

**Is.** The [Linux host](../intent.md) that turns X11 observations into display
events and lends buffers that the X server can show.

## Owns
- [Connection](connection.rs) initializes Xlib threading before opening the
  display. The ops, window and shared segments keep it alive together.
  [Screen validation](screen_format.rs) checks depth, byte order and masks
  against [the graphics layout](../../../../pixelflow-graphics/src/render/color.rs)
  before choosing storage. A pixel format mismatch is an error.
- [X11Memory](memory.rs) probes MIT-SHM and trial attachment at startup.
  Shared segments use the image’s byte stride divided by four for pitch.
  The logged heap path covers unavailable shared memory.
- [LinuxOps](platform.rs) tracks shared frames by segment until completion.
  [X11Window](window.rs) presents shared images with completion requested.
  `XPutImage` copies heap pixels, so that loan can return immediately.
- [Refresh](refresh.rs) tracks XPresent counters while mapped and logs a
  60 Hz deadline when Present is unavailable. [Events](events.rs) translate
  keys, modifiers, buttons, scrolling and resize. The window owns CLIPBOARD
  and PRIMARY selection handling. [Audio](audio.rs) opens one ALSA device
  per sink with `audio`.

## Never
- Do not infer buffer release from a refresh. A shared frame remains in
  flight until the matching event or synchronized teardown. A failed put,
  absent target or unknown completion must report an error.
- [The driver](../../display/intent.md) handles frame demand, credit
  and engine sends. The X11 adapter writes observations into `DriverOut`.
  Keep any second window protocol behind a separate `PlatformOps` implementation.

## Contract
[Exports](mod.rs) include `LinuxOps`, `LinuxAudioSink` and `PlatformMemory`.
`LinuxOps::new` takes the [X11 waker](waker.rs) the troupe rings.
[Launch](../../engine_troupe/launch/linux.rs) hands it over and refuses a second engine. `PlatformOps::FRAMES`
is two. `allocate` uses physical dimensions. `pump` drains input and releases. It waits in
`XNextEvent`, or in a poll with a deadline without Present, or on the bell without a window.

## Enforced by
[Live X11 tests](display_tests.rs) cover shared and heap presentation, readback,
exactly-once release, resize cleanup and rings that race a wait. [Memory tests](memory.rs) check the
completion ABI. [Layout tests](screen_format.rs) reject incompatible servers.
[Build selection](../../../build.rs) links X11 and Xext and gates display tests.

## Behind
As of 2026-12-27 a second engine in one process panics at launch, because the
waker hand-off holds one. The X11 driver
displays sRGB values without converting for a monitor profile.

## Decided in
[X11 presentation](../../../../docs/runtime/2026-12-11-zero-copy-presentation.md) ·
[Driver boundaries](../../../../docs/runtime/2026-09-03-wayland-driver.md) ·
[Module map](../../../../docs/MODULES.md)
