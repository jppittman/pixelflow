# pixelflow-runtime/src/platform/macos

**Is.** The Cocoa end of the pull (DENOTATION §5): `MetalOps`, the `PlatformOps` that holds the
`NSApplication` and its windows, reports each window's extent in points and in device pixels (a
change of either is a new extent and a recompile), allocates frames as `IOSurface`s the
collapse writes into, and shows one by making it the view's layer contents: no copy, no Metal.
It runs on the main thread and carries no language.

## Owns
- The `NSApplication`, every `MacWindow` (`NSWindow`, `NSView`, its plain backing `CALayer`, its
  `DisplayLink`), and the `PixelflowWindowDelegate` and `PixelflowDisplayLinkTarget` classes.
- Frame memory (`surface.rs`): `IoSurfaceMemory`, the `PlatformMemory`, is a surface *locked*
  for the CPU and the only form that derefs to pixels; `Unlocked`, one the window server may
  read, has no deref. `unlock`/`lock` each consume the other, so writing an unlocked surface
  does not compile. Format read off `PlatformPixel::packed_shifts` (refused if Core Animation
  cannot show it). Tagged with the window's `ColorSpace` by an exhaustive `match`, read back
  or panic; the window server converts it for the display (sRGB red `205,0,0` shows as
  `188,39,26` on a P3 panel, as the old `CAMetalLayer` did).
- Presentation and release: `MacWindow::present` unlocks the frame and swaps it in as contents
  (one `CATransaction`, actions off); the frame it displaces is *held*. `release_unused`, at
  every `handle_os` pass, gives back (`out.blitted`), locked again, each held surface that
  `IOSurfaceIsInUse` says was let go of; the shown one is never checked. `DisplayLink`
  (`-[NSView displayLinkWithTarget:selector:]`, macOS 14) runs in the pump's mode. It wakes the pump for
  reclamation and supplies the visible view's source and target timestamps in
  `DriverOut.refresh`. A platform subscription starts before the first present. Dropping a window drops its frames.
- The event pump, `MetalOps::handle_os`: it hand-pumps `nextEventMatchingMask` in `PUMP_MODE`.
  Only the first wait blocks, and only on `Idle`; the queue then drains.
- Points versus pixels: `Surface` carries points (`width_px`, `height_px`) and device pixels
  (`frame_width`, `frame_height`) with the backing `scale`; `events::map_event` flips Y.
- The queues from AppKit delegate callbacks to the pump (`CLOSED_WINDOWS`, `SCALE_CHANGES`),
  spending the wake token (`consume_wake_token`), `FRAMES = 3` (measured), and the Objective-C
  FFI: `sys` is the raw runtime, `cocoa` the typed wrappers over it.

## Never
- No AppKit call off the main thread: nothing here spawns a thread, and the one cross-thread
  entry, `CocoaWaker::wake`, only enqueues onto the main dispatch queue.
- No clock: no timer, deadline or bounded wait re-checks `IOSurfaceIsInUse`; it is read only at
  a pass a message, an event or a refresh caused. No copy of a frame; no `Blitted` at the swap.
- No send: nothing here holds an actor handle or calls `.send(`; events go into `DriverOut`.
- No keyboard or scroll event goes through `sendEvent:` (`event_type::is_spatial` gates it).
- No terminal logic, kernel or SIMD: nothing here imports `pixelflow_core` or `core-term`.

## Contract
`mod.rs` declares `cocoa`, `display_link` and `surface` (both private), `events`, `platform`,
`sys`, `window`, re-exports `MetalOps` and `Presentation`, and names `PlatformMemory`.
`MetalOps` keeps its name with Metal gone: a rename touches CI, `xtask` and docs.
`MetalOps` implements `PlatformOps`: `allocate` (a surface at the lattice, pitch
`bytesPerRow / 4`), `handle_data` (`Present`), `handle_control` (window, cursor, bell,
clipboard, fullscreen), `handle_management` (`Create`, `Destroy`), `handle_os` (the pump).

## Enforced by
- `platform/mod.rs` gates the module whole; `scripts/check-cfg-encapsulation.sh` has no
  baseline entry under this path. `PlatformOps` takes a `DriverOut` (the no-send line).
- `xtask launch-stability-check` (informational): 15 `open` launches, then a crash-report scan.
- `surface.rs` tests: a frame's pixels are the surface's base address; a collapse writes the same
  bytes into a surface as into a heap frame of its pitch. `window.rs` `abi_alignment`.
- `tests/macos_presentation/` (`harness = false`: its tests run on the main thread, against the
  runner's window server): a plain, top-left, never-redrawn layer; three surfaces lent; the link
  runs only while something is held; a displaced surface pinned in use
  (`IOSurfaceIncrementUseCount`) is kept, then given back once; resizes and `Destroy` leave
  `IoSurfaceMemory::live()` where it started.

## Behind
- `objc.rs` is declared nowhere and compiled by nothing; `sys` and `cocoa` are the live pair.
- `window.rs` and `platform.rs` call `sys::send` directly despite `cocoa.rs`'s header; no code
  asserts the main thread (`unsafe impl Send for MetalOps` rests on the `[main]` placement).
- A failed `DisplayMgmt::Create` is `eprintln!`ed and no event reaches the engine; the
  `NSAutoreleasePool` in `MetalOps::new` is never drained.
- `map_key`/`map_modifiers` have no test; `window.rs`'s window tests and
  `tests/macos_integration_tests.rs` run on libtest threads, where AppKit refuses a window.
- A resize posts no event the pump waits on: `poll_resize` sees it at the next pass.
- Nothing runs in AppKit's live-resize run-loop mode (zero-copy presentation §6).
- `IOSurface` as `CALayer.contents` is undocumented by Apple (only `CGImage` is).

## Decided in
`docs/runtime/2026-12-11-zero-copy-presentation.md` §2, §3.7–3.9, §5 PR 3;
`docs/runtime/pixelflow-runtime-engine-mesh-migration.md` §5.1 (`PlatformOps` returns events);
the `CocoaWaker` header in `platform/waker.rs` (the `dispatch_async` hop); CLAUDE.md
"Platform Notes".
