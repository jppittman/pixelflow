# Zero-copy presentation

Status: `Proposed` (2026-12-11). §5 PR 1 is built: frames have a pitch and
the platform allocates them, still in heap memory and still copied. PR 2 and
PR 3 are not.

**Goal: the collapse writes its pixels into memory the OS reads directly, and
presenting a frame is telling the OS which memory to show. No CPU copy between
the kernel and the screen, and no thread besides the ones we already have.**

The pull protocol already promises this. §8 of
[the mesh migration](pixelflow-runtime-engine-mesh-migration.md) puts the
framebuffer with the driver *because* "the intended design is zero-copy, the
renderer writing directly into the OS framebuffer", and lists the copy in both
backends as "a known defect against the design, not a constraint on it". This
page is the "tracked separately" that section defers to.

It is also the answer to PR #1509, which tried to make presentation cheap by
moving the copy onto a presenter thread, one per platform, and added a third
copy on X11. The overlap that PR wanted comes from the buffer pool alone (§4).
The rest of that PR is replaced, not fixed.

## 1. The problem, in English

A window shows a picture. The picture is a table of pixels, one per device
pixel of the window, computed by a kernel. The kernel's collapse writes each
pixel into a block of memory, row by row; rows may be further apart in memory
than they are wide.

Showing the picture means the OS's compositor reads that block. On X11 the X
server reads it. On macOS the window server reads it. Today both backends
first copy the block somewhere else: X11 pushes it through the socket with
`XPutImage`, and macOS copies it into a Metal texture with `replaceRegion`.
Both copies are the full frame, 16 MB at 2560×1600, on the platform thread,
which is also the thread that reads keyboard input.

The OS can read memory we write, if we allocate it the OS's way: a SysV
shared-memory segment attached to the X server (MIT-SHM), or an `IOSurface`
on macOS. If the collapse writes into that memory, there is nothing to copy.
Showing becomes one request: "show segment *s*", or "this layer's contents
are now surface *s*".

While the OS is reading a block, nobody may write into it. So a block shown
must not be lent to the renderer until the OS says it is done with it. To keep
the renderer busy while blocks are being shown, there must be more than one:
`n` of them, where `n` is the platform's, because how long the OS holds a
block after it is replaced is the platform's.

Words, harvested:

| Noun | Category |
|---|---|
| frame | a table of pixels over the window's lattice |
| memory (block) | where a frame's table is stored, and who can read it |
| pitch | the distance between rows in memory |
| pool | the frames that exist for the current window size |
| window, generation | which pool a frame belongs to (unchanged) |

| Verb | Relates |
|---|---|
| allocate | the platform makes memory the OS can read, at a lattice extent |
| collapse | a kernel writes a frame's table (unchanged) |
| show (present) | the platform tells the OS which frame to display |
| release (blitted) | the OS is done reading a frame; it may be written again |

| Invariant |
|---|
| a frame is in exactly one place: at rest, lent to the renderer, or shown |
| no frame is written while the OS can read it |
| a frame's rows are `pitch ≥ width` apart; the collapse writes exactly `width` per row |
| showing does work independent of the frame's size |

## 2. The denotation

**A frame is a discrete kernel.** `μ(frame) : [0, w) × [0, h) → Pixel`,
DENOTATION §5–6: a table *is* the function it tabulates. Where the table
lives is not part of its meaning. A frame in a heap `Vec`, in a shared
segment and in an `IOSurface` are the same value if they index the same.

```
index(frame)(x, y) = memory[y · pitch + x]        for x < w, y < h
index(collapse(f) into frame) = f                 on [0, w) × [0, h)
```

The pitch is the frame's, not the renderer's: the collapse ABI is already
`fn(ctx, out, pitch)` (DENOTATION §5, "Evaluation is whole-domain"), so a
destination at any stride is filled in place. Padding between `w` and `pitch`
is never written and never read as a pixel.

**Memory is a capability, chosen once.** It means "storage for a `w × h`
table that this platform's compositor can read without a copy". The platform
chooses it when the process starts, the same way `PlatformPixel` is chosen,
and every frame of a run has the same kind. It is a type, not a mode flag
checked per frame.

**The window shows a frame.** `μ(display) = index(f)` for the last frame
shown, of the current generation. Showing is `display := f`. It does not
read `f`'s pixels on the platform thread.

**A pixel's value means a color in the window's color space.** The
application declares it when the window is created
(`WindowDescriptor::color_space`, fixed for the window's life), and the
platform shows each value as that color on the display it has. Every
platform assumes the same meaning; a backend never picks its own. Today
there is one, `ColorSpace::Srgb`. macOS tags its frames sRGB and the
window server converts them for the display. X has no color management,
so X11 shows the values unconverted: sRGB on an sRGB panel, oversaturated
on a wider one, as for every X client that does not convert from the
display's `_ICC_PROFILE` itself. Each platform's window constructor
destructures the field irrefutably, so a second color space does not
compile until every platform shows it.

**Release is a fact the OS reports, not a step we perform.** A frame comes
back to the pool (`DriverEmit::Blitted`) exactly when the OS has finished
reading it, and not before:

| Backend | Released when |
|---|---|
| X11, MIT-SHM | the X server sends `XShmCompletionEvent` for its `XShmPutImage(…, send_event = True)` |
| X11, no MIT-SHM (remote display) | `XPutImage` returns: Xlib has copied the pixels into the request stream |
| macOS | it has been displaced as the layer's contents, and `IOSurfaceIsInUse` is false at a transition (below) |
| test mock | immediately |

`Blitted`'s meaning narrows from "the platform copied it" to "the OS no longer
reads it". The keeper is unchanged by this: it rests whatever comes back.

**Every release is a transition on an input.** The platform is a Mealy
machine like every other node: it changes state only because a message or an
OS event arrived. X11 reports release as an event. macOS does not: whether
the window server still reads a surface is a state, `IOSurfaceIsInUse`, with
no notification when it changes. So the macOS backend reads that state at
transitions it already makes, and never on a clock of its own:

- every `handle_os` pass, which follows every message the actor receives
  (a request, a present, an event);
- every refresh of the display, delivered by the view's display link as a
  source on the main run loop, *while the backend holds a displaced
  surface*. The window server releases a surface because it composited a
  newer one, and it composites on the refresh, so the refresh is the input
  the release follows. With nothing held, the link is paused.

**The pool.** `n` frames per generation, `n ≥ 1`, supplied by the platform:
2 on X11, 3 on macOS (§5). Nothing in the keeper is specific to any `n`; at
`n = 1` it is today's single buffer. A frame is in exactly one of: `resting`
(keeper), lent (renderer), shown or held (platform). The generation check
(`Presented::{Blit, Superseded}`) stays as the one identity check of the
pull protocol.

**Not concepts** (the code may not reintroduce them):

- a presenter thread, or any thread the platform owns besides the one it runs on
- a staging buffer, or a CPU copy of a frame on the way to the screen
- a channel the scheduler cannot see, and a "drain" that polls one
- a timer, deadline or bounded wait that wakes the platform to re-check
  state: a transition happens because something occurred, not because time
  passed
- "double buffering" as a mechanism: the pool is `n` frames, and 2 is one
  platform's `n`
- a frame's previous contents: a lent frame holds whatever some earlier
  frame left, `n` presents ago or never, so every render writes the whole
  lattice. Dirty tracking lives upstream, in what the scene is built from
  (`core-term`'s cell buffer patches only dirty rows, and each scene still
  carries the whole table). Rendering only damaged rows *into the frame*
  would need each frame's own damage since it was last drawn, the union of
  the last `n` frames' damage; that is a design of its own, not a tweak
- a runtime switch between presentation paths (`ShmMode`): the path is the
  memory's type, decided once
- a "sync" and an "async" present living side by side

## 3. Consequences, followed through

1. **`Frame` carries a pitch and is generic over its memory.**
   `Frame<P, M = Vec<P>>` with `M: DerefMut<Target = [P]> + Send`, and
   `pitch` in elements. Every existing `Frame<P>` (tests, benches, glyph code)
   keeps meaning a heap frame with `pitch == width` and does not change. The
   generic is monomorphized: the memory's kind is settled at one point, the
   platform's type alias, and every use downstream is unconditional. That is
   the style guide's "dispatch once, at construction".

2. **`render_bands` steps by `pitch`, not `width`.** It hands each worker
   `STRIPE_ROWS · pitch` elements and the collapse `stride = pitch`. That is
   the whole renderer change.

3. **The renderer is generic over `M` the same way.** `RenderRequest`,
   `RenderResponse`, `RendererActor` and `Scene::render` gain the defaulted
   `M`. `pixelflow-graphics` stays platform-agnostic: it learns that a frame's
   memory is any slice, not what an `IOSurface` is.

4. **The runtime names one frame type.** `platform/` selects
   `PlatformMemory` beside `PlatformPixel`, in one dispatch line per OS, and
   `PlatformFrame = Frame<PlatformPixel, PlatformMemory>` is what `Window`,
   `WindowMeta::tear` and the coordinator carry.

5. **The platform allocates; the keeper decides how many and when.**
   `PlatformOps` gains `fn allocate(&mut self, surface: &Surface) ->
   PlatformFrame`. Only the platform can make OS-readable memory, and on X11
   only through its display connection. `WindowKeeper::surface_changed` takes
   the pool from the caller instead of calling `Frame::new`. The display
   `intent.md` line "a backend never allocates a `Frame`" becomes "a backend
   allocates frame memory when the keeper asks and decides nothing about how
   many exist or who holds them".

6. **Showing never blocks, so there is no presenter thread.**
   `XShmPutImage` is a request of a few bytes. Setting a layer's contents is a
   pointer swap inside a Core Animation transaction. Both are microseconds on
   the platform thread, whatever the frame size.

7. **Release arrives through the loop that already runs.** On X11 the
   completion is an X event, read by the `XNextEvent` pump in `handle_os`
   like every other event. On macOS a displaced surface is returned at the
   first transition (§2) at which the window server no longer reads it: a
   `handle_os` pass, or a display-link refresh while something is held.
   Nothing polls a side channel, nothing waits on a deadline, and no
   handler but `handle_os` and `handle_data` touches release.

8. **On macOS presentation leaves Metal.** The view's layer becomes a plain
   `CALayer` whose `contents` is an `IOSurface`; `contentsScale` is the
   backing scale so one frame pixel is one device pixel. No `MTLDevice`, no
   `nextDrawable`, no `replaceRegion`. Because the swap happens in the main
   thread's transaction, new contents commit with the window's new frame
   during a resize. A presenter thread would have given that up for good.

9. **macOS's pixel format becomes BGRA.** `BGRA` is what the window server
   composites natively, and the packed kernel packs for whatever
   `PlatformPixel::packed_shifts` says, so switching `PlatformPixel` from
   `Rgba8` to `Bgra8` on macOS costs nothing at runtime.

10. **X11 memory keeps its connection alive.** A shared segment is detached
    (`XShmDetach`) when its frame is dropped, and a superseded frame may be
    dropped after the window is gone or on another thread. So the memory
    holds a shared handle to the display connection, and the connection
    closes when the last frame and the window are both gone. Each segment is
    marked `IPC_RMID` right after both sides attach, so a crash leaks
    nothing.

## 4. Why the overlap needs no thread

`CoordinatorNode::flush` sends `Present` (Data lane) and `RequestWindow`
(Management lane) in one flush. The scheduler drains control, management,
control, data in every pass (`actor-scheduler/src/lib.rs`, `handle_wake`). So the
request reaches the keeper *before* the present reaches the platform, and with
any other frame resting it is granted at once. Frame N+1 rasterizes on the
render pool while frame N is shown. That is the overlap #1509 measured, and it
comes from `n ≥ 2`, with presentation synchronous and on the platform thread.

With presentation as cheap as §3.6 makes it, nothing else on the platform
thread is expensive. Its other work is titles, cursor, clipboard,
create/destroy and reading events.

## 5. Plan

Three PRs, stacked. Each is green on its own and changes behavior only where
it says.

### PR 1: frames have a pitch and the platform allocates them

- `Frame<P, M = Vec<P>>` with `pitch`; `render_bands` and the collapse use it.
- The renderer types gain the defaulted `M`.
- `PlatformMemory = Vec<PlatformPixel>` on both platforms, so this PR changes
  no memory and no copy. It is the seam.
- `PlatformOps::allocate`; the keeper takes its pool from it.
- The `n`-frame pool, `n` supplied by the platform (2 on both platforms in
  this PR), with #1509's `WindowKeeper` tests carried over and generalized:
  the keeper's laws are tested at `n = 1, 2, 3`, and `n = 1` behaves exactly
  like today's single buffer.
- Both backends' existing `present` reads rows at `pitch`.
- Display `intent.md` and this page's status updated.

Laws as tests: a collapse into a frame with `pitch > width` indexes the same
as one with `pitch == width`, and never writes the padding; the pool lends
`n` distinct frames, then none; a request made while every frame is out is
granted when one is released; a resize supersedes every frame of the old
generation wherever it is.

### PR 2: X11 shows shared memory

- `PlatformMemory` on Linux is the X11 image memory: a shared segment, or a
  heap block when the display has no MIT-SHM. Which one is probed once, at
  startup, against the real connection, including a trial attach. It is
  logged at `info` once; it is never revisited.
- `Present` is `XShmPutImage(…, send_event = True)` and `XFlush`. The frame
  waits in the ops, keyed by segment, until its `ShmCompletion` arrives in
  `handle_os`. The heap path is `XPutImage` from the frame and releases at
  once.
- No `XSync` on the present path.
- **A CI job under Xvfb** (`xvfb-run`), so this backend is tested at all.
  Today nothing in CI opens an X display, which is how a 1,500-line presenter
  could arrive with only `#[ignore]`d tests. The job runs the X11 tests
  unignored: the collapse writes into the segment (pointer identity), a frame
  returns only after its completion event, a resize storm leaves no segments
  behind (`ipcs -m` before and after), and the no-MIT-SHM path presents.

Settled by a spike against XQuartz (X.Org, MIT-SHM 1.2), 2026-12-11:

- **Do not use the `x11` crate's `XShmCompletionEvent`.** It declares
  `serial` as `c_uint` where C has `unsigned long`, so on LP64 (every target
  we build) every later field is shifted and `shmseg` was wrong on 300 of 300
  events. PR 2 declares its own `#[repr(C)]` struct: `type: c_int, serial:
  c_ulong, send_event: c_int, display: *mut Display, drawable: XID,
  major_code: c_int, minor_code: c_int, shmseg: c_ulong, offset: c_ulong`.
  A test pins its size against the C header's.
- **Order: attach, `XSync`, then `IPC_RMID`.** Removing the segment before
  `XShmAttach` works on Linux and fails with `BadAccess` on macOS. Puts after
  `IPC_RMID` work on both.
- **`XShmAttach` reports failure asynchronously:** it returns 1, and
  `BadAccess` arrives at the next `XSync`. The startup probe is a temporary
  `XSetErrorHandler`, attach, `XSync`, restore. The handler is process-wide,
  so the probe runs once, before anything else uses Xlib.
- **One completion per put, in put order, never for a segment not in
  flight.** The put call itself took 2–3 µs at the median. Completion came
  about 0.5 ms later. For comparison, `XPutImage` of a 2560×1600 heap frame
  took 6–7 ms at the median, with a max of 86 ms.
- **Teardown:** `XShmDetach`, `XSync`, `shmdt`, clear `img->data`, `XFree`
  the image, never `XDestroyImage`. Twenty resize cycles left no segments.
- **Xvfb will never fall back to heap memory by itself.** Linux has no
  practical segment size limit, so the CI job forces the no-MIT-SHM path by
  running a second Xvfb with `-extension MIT-SHM`. (macOS's 4 MB `shmmax`
  is irrelevant: the X11 backend is Linux-only.)
- **Read pixels back through a `Pixmap`**, not the window: the window
  readback differed in a 15×15 corner on XQuartz, which is the resize grip,
  not the data.

### PR 3: macOS shows IOSurfaces

- `PlatformMemory` on macOS is an `IOSurface` (`BGRA`, its own
  `bytesPerRow`). `PlatformPixel` on macOS becomes `Bgra8`.
- The view's layer is a plain `CALayer`. `Present` unlocks the surface and
  sets it as contents with implicit animations disabled; the surface it
  displaces is held, and released per §2, and locked again before it is lent.
- `n = 3` on macOS.
- The display link (`-[NSView displayLinkWithTarget:selector:]`) runs while
  a displaced surface is held and is paused otherwise. Its callback posts the
  existing coalesced wake event, so the pump returns and `handle_os` reads
  `IOSurfaceIsInUse`.
- Metal leaves the presentation path entirely.
- Tests: the collapse writes into the surface's base address; a displaced
  surface is not lent while `IOSurfaceIsInUse`; colors match the current path
  pixel for pixel on a fixed scene, read back from the surface.

Settled by a spike on a 120 Hz Retina XDR display (backing scale 2, Display
P3), 2026-12-11:

- **It works.** A plain `CALayer` (an `NSView` with `wantsLayer`) shows a
  BGRA `IOSurface` set as `contents`, 1:1 on Retina with
  `contentsScale = backingScaleFactor`. Use `contentsGravity = topLeft`: the
  default stretches the surface to the layer on resize. Surface row 0 is the
  top of the view. In Rust, the `IOSurfaceRef` is passed as the `id`
  argument to `setContents:` directly.
- **Tag the surface with the window's color space.** Untagged, bytes reach
  the panel unconverted. Tagged sRGB, the window server converts to the
  display's P3, so red `255,0,0` shows as `234,51,35`. The spike's first
  reading, that today's Metal layer was untagged and so untagged surfaces
  kept today's colors, was wrong: the PR 3 build compared against PR 1 and
  found the Metal layer converting (xterm red `205,0,0` shown as
  `188,39,26`). Decided 2026-12-11: the window declares sRGB, every
  platform assumes it, and macOS tags (§2).
- **The swap costs 28–46 µs at the median** (begin, disable actions, set
  contents, commit) at 2560×1600, against a 16 MB copy today.
- **A displaced surface is always still in use right after the swap**
  (300 of 300) and on the next main-loop turn, and is freed about 4–22 ms
  later (one composite and some). So `Blitted` is never emitted at
  displacement. The ops hold displaced surfaces and release each at the
  first pass where `IOSurfaceIsInUse` is false. `IOSurfaceGetUseCount` is no
  signal: it counts only this process's own increments.
- **The window server sends nothing when it lets go,** and with the
  renderer waiting for that frame, no other input may arrive. So release
  needs an input that follows it: the display refresh (§2). An earlier draft
  of this page woke `handle_os` on a few-millisecond deadline instead. That
  is a clock feeding the machine inputs that did not happen, and it is
  refused.
- **`n = 3` on macOS.** At the next frame's start the displaced surface was
  still in use 2–28% of the time, so with two surfaces the renderer would
  wait on the window server that often. `n` is the platform's: 2 on X11
  (completion arrives in about 0.5 ms), 3 on macOS.
- **A surface just shown can report not-in-use** for a while before the
  window server marks it. That is why release is checked only on displaced
  surfaces, never on the one being shown.

## 6. Open questions, each answered in its PR, by measurement

- **The display link needs macOS 14.** The app bundle declares
  `LSMinimumSystemVersion` 10.13 (`core-term/build.rs`). Decided
  2026-12-11: PR 3 raises it to 14 (Sonoma, 2023). The older `CVDisplayLink`
  calls back on its own thread, which §2 rules out.

- **`n = 3` on a 60 Hz display.** The spike ran at 120 Hz. At 60 Hz the
  window server holds a displaced surface roughly twice as long. PR 3
  measures whether three is still enough there.
- **`IOSurface` as `CALayer.contents`** works (§5, PR 3 spike), but Apple
  only documents `CGImage` for `contents`. Chromium relies on the same
  behavior. Recorded as a dependency on undocumented behavior.
- **Live resize on macOS.** The pump reads events in the default run-loop
  mode, and AppKit's live-resize loop runs in another, so neither path
  presents during a drag today. Out of scope here; recorded so it is not
  mistaken for a regression.

## 7. What is measured

The claim is a copy removed and a platform thread that no longer works in
proportion to the frame. Both are measured on real hardware at 2560×1600, not
under Xvfb, before and after each backend PR:

- time in the platform's `Present` handler (expected: microseconds, flat in
  frame size);
- end-to-end frame time on `bench_scene_chrome`;
- input latency under a `yes` flood, the case where the platform thread being
  busy was visible before.

An `#[ignore]`d benchmark gates nothing. Anything that should stay true
becomes a test in the Xvfb or macOS job.
