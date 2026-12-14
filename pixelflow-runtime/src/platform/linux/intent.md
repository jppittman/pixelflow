# pixelflow-runtime/src/platform/linux

**Is.** The X11 end of the pull: one OS window whose size is the lattice's extent
(a resize is a new extent and a recompile, DENOTATION §5), frames in memory the
X server reads, and the server's events as `DisplayEvent`s. It is `PlatformOps`
for Xlib and nothing else; the pixel is `PlatformPixel` (`Pixel::packed_shifts`).

## Owns
- The X connection: `Connection` (`connection.rs`), `XInitThreads` before
  `XOpenDisplay`, opened once by `LinuxOps::new` and held by an `Arc` in the ops, the
  window and every shared segment, so `XCloseDisplay` runs after the last of them.
- The screen's pixel layout (`screen_format.rs`): checked once in `LinuxOps::new`,
  before the memory probe, against `PixelLayout::platform()`, derived from
  `Pixel::packed_shifts` (its one home); a mismatch is an error naming both layouts.
- Frame memory (`memory.rs`): `X11Memory` is `PlatformMemory`, a MIT-SHM
  `SharedSegment` the collapse writes into (pitch = `bytes_per_line / 4`) or a heap
  block. `MemoryKind` is probed once, in `LinuxOps::new`, by `XShmQueryExtension`
  and one trial attach under a temporary error handler (heap only for MIT-SHM's
  reasons, never the pixel layout's), logged once at `info`, and
  never revisited. A segment is made `XShmCreateImage`, `shmget`, `shmat`,
  `XShmAttach`, `XSync`, `IPC_RMID`, and dropped `XShmDetach`, `XFlush`, `shmdt`,
  `XFree` (never `XDestroyImage`), on any thread.
- Presentation, dispatched once on the frame's memory: a segment is
  `XShmPutImage(…, send_event = True)` and `XFlush`, then waits in `in_flight`,
  keyed by segment, until its `ShmCompletion` is read in `handle_os`; a heap frame
  is `XPutImage` and is released at once. `ShmCompletionEvent` is our own
  `#[repr(C)]` struct; the `x11` crate's has the wrong layout.
- X to the runtime's vocabulary: keysym to `KeySymbol`, state bits to `Modifiers`,
  buttons 4-7 to `MouseScroll`, `ConfigureNotify` to `Resized`.
- The selection protocol: CLIPBOARD and PRIMARY, one `PasteData` per `request_paste`.
- The scale factor (`Xft.dpi / 96`, read once) and the poll: `handle_os` blocks in
  `XNextEvent` when `Idle`; `X11Waker` interrupts it from another thread, and a
  completion event ends it like any other event.

## Never
- No send to the engine: events leave through `DriverOut` (`out.event`, `out.blitted`).
- No xlib call outside this directory except `X11Waker` (`platform/waker.rs`).
- No frame allocation outside `allocate`, which the keeper calls per surface change.
- No thread, channel, timer or `XSync` on the present path; no runtime switch
  between the shared and heap paths: the path is the frame's memory.
- No release before the server reports it: a shared frame leaves `in_flight` only
  on its completion event (or, at `Destroy`, after the sync that queues it). A
  completion for a segment not in flight is a `HandlerError`.
- No silent present: a `Present` with no window, or a failed put, is a `HandlerError`.
- No terminal logic; no platform `#[cfg]` on an item (gated whole at `mod linux;`).
- No Wayland branch: a second driver is a second `impl PlatformOps`.

## Contract
`mod.rs` re-exports `LinuxOps` and `set_shared_waker` and names `PlatformMemory`.
`platform.rs` is the `PlatformOps` impl (trait in `display/ops.rs`); `window.rs` is
`X11Window` (`show_shared`, `show_heap`) and `SelectionAtoms`; `events.rs` is
`map_event`; `connection.rs` and `memory.rs` as above. `FRAMES` is 2. Create emits
`WindowCreated`; `RequestRedraw` is a no-op, every present being a whole frame.
`ActivePlatform` is `PlatformActor<LinuxOps>` (`platform/mod.rs`).

## Enforced by
- `PlatformOps` (`display/ops.rs`): events return through `&mut DriverOut`.
- `scripts/check-cfg-encapsulation.sh`: `scripts/cfg_encapsulation_baseline.txt` has no
  entry under `platform/linux/`, and a new one fails.
- `scripts/check-driver-cfg-coverage.sh`: `use_x11_display` is built by ubuntu-latest.
- `build.rs`: the X11 driver links X11 and Xext, and a missing one fails the build.
- `mod tests` in `memory.rs` (`ShmCompletionEvent` vs `XShm.h`), `screen_format.rs`
  (the platform layout accepted; 24/16-bpp, swapped, MSBFirst refused), `events.rs`.
- `display_tests.rs`, compiled only under `cfg(x11_display_tests)` and run by CI job
  `x11-display` under Xvfb: the collapse writes into the segment the server shows
  (pointer identity, pixmap readback), a frame returns only after its completion and
  exactly once, a resize storm leaves no segment behind, and with MIT-SHM disabled
  the heap path presents and releases at once.

## Behind
- `linux/` is selected by `target_os`, `X11Waker` by `use_x11_display`: a Linux build
  with another `DISPLAY_DRIVER` does not compile (Wayland plan, "the seam").
- `ColorSpace::Srgb` is shown unconverted, logged once at startup: no conversion from
  the display's `_ICC_PROFILE`, so a wide-gamut panel oversaturates.
- No Wayland driver exists; only the plan's spike is done (`2026-09-03-wayland-driver.md`).
- `set_shared_waker` drops a second set (`.ok()`); `handle_control` ignores no window.

## Decided in
`docs/runtime/2026-12-11-zero-copy-presentation.md` (§2, §3.10, §5 PR 2);
`docs/runtime/2026-09-03-wayland-driver.md`; CLAUDE.md "Platform Notes".

## Refresh

The platform subscribes once. Each mapped window requests its next media stream
counter through XPresent. A completion supplies timing for `DriverOut.refresh`.
MIT-SHM completions independently release storage. When libXpresent or the server
extension is unavailable the driver logs the reason and waits on the X socket
with a 60 Hz deadline. Unmapping suspends requests until the next MapNotify.
