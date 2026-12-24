# A scene plays on many sinks

Status: `Proposed` (2026-12-24). §7 steps 1 and 2 are built: sound, on any
number of sinks. §6 says what the code has today.

**Goal: one model for picture and sound. Clips play on tracks, tracks layer
into a scene, and any number of sinks sample the scene. A window is a sink.
So are speakers, and so are headphones.**

## 1. The problem, in English

A ball bounces. Clouds drift across the sky and come back round. A drum
pattern repeats. A cat goes where the player sends it. Each is a thing that
changes with time. The clouds and the drums repeat, a jump sound ends, and the
cat depends on input as well as time.

These things are stacked. The cat is in front of the clouds. The jump is mixed
over the drums. Starting one or stopping one leaves the others alone, and each
keeps its own rhythm.

The result is shown somewhere, and often in more than one place: two windows,
or a window and the speakers, or the speakers and the headphones. Each place
samples when its own hardware is ready and as finely as its hardware can. Two
places need not play the same thing. A DJ's headphones hear the next record
while the room hears this one.

When the ball lands and makes a thump, the picture and the sound agree on when
that was.

## 2. The nouns

| Noun | Meaning |
|---|---|
| timeline | absolute time `T`, the host's monotonic clock, one for every sink |
| layer | a function `m ↦ g·m + f` on what is beneath it |
| clip | a layer at every local time: `Inputs × T → Layer`, with an optional end |
| track | a layer at every time on the timeline: which clip, since when, with which inputs |
| scene | an ordered stack of tracks, and so also a layer at every time |
| sink | a place that samples a scene: a lattice, a device, and a clock |
| clock | a sink's map from its own sample or frame number to the time on the timeline when that one is seen or heard |

A layer's `f` and `g` are fields over the sink's space. For a window that is
the plane, with `f` a premultiplied colour and `g = 1 − α`. For a mono speaker
it is a point, with `f` a pressure and `g` a gain in `[0, 1]`.

A **loop** is not a noun. It is a clip that is periodic in its local time.

A **channel** is one component of a value: red, or left. It is not a track.

## 3. The laws

1. **Layers compose.** `(g₂, f₂) ∘ (g₁, f₁) = (g₂·g₁, g₂·f₁ + f₂)`, with
   identity `(1, 0)`. This is a monoid over the reals, and holds within
   tolerance in `f32`. Adding is `g = 1`, covering is `g = 0`, ducking is
   `f = 0`, and an empty track is the identity.
2. **A scene is a layer.** So a scene can be one track of another. A mixing
   bus and a picture-in-picture are both this, and neither needs a type.
3. **A track is a function of the timeline.** A clip played at `s` gives
   `track(t) = clip(t − s)` from `s` until its end, and the identity outside.
4. **Playing replaces.** The latest `play` or `stop` wins, and none is refused
   because an earlier one is unread.
5. **Stopping is playing nothing.** A stopped track is the identity, and can
   play again.
6. **Sinks only observe.** Sample `n` of a sink is `scene(clock(n))`, whatever
   other sinks exist and however often they sample. The one exception is a
   start that arrives too late for a sink (§4).
7. **Tracks are independent.** A track with a 40-second loop above one with a
   1-second loop is two loops. Nothing has the combined period.

## 4. What follows

**The start time belongs to the start.** With two sinks there are two next
pulls, so "at the next pull" would break law 6. A `play` or a `stop` is
stamped on the timeline once, and every sink reads the same stamp.

**Two pairs of verbs.** A track plays and stops. A sink opens and closes.
Stopping a track silences it on every sink. Closing a sink ends that one place,
and the scene carries on in the others.

**Sinks open and close by message.** Applications send `CreateSink` and
`DestroySink` to the engine, which passes them to the platform driver beside
the messages for windows. Each platform implements them. There is no call that
opens a device.

**Playing cannot fail.** A track is a function of time whether or not anyone
is listening, so losing a device is the driver's news and not the track's.

**A crossfade is two tracks**, one clip fading out and one fading in. It needs
nothing of its own.

**A track holds a value, not a queue.** A queue gives each start to
one reader. With two sinks, each would miss what the other took. A track is one slot that
is replaced and read, never drained. It holds the latest start and the one
before it, because a start stamped ahead leaves the earlier sound playing until
then.

**Picture and sound can be one clip.** The ball's height and its thump come
from the same `t`, so a clip may have a picture and a sound. A window samples
the one and a speaker the other. A clip with no sound is the identity on a
speaker. One start then begins both.

```text
p = fract(t / T)
picture: a ball at height 4·h·p·(1 − p)
sound:   a thump that starts where p = 0
```

**Routing is choosing a scene.** A sink is given the scene it samples. Main
and cue mixes are two scenes sharing tracks. There is no routing graph.

**A shared clock is the synchronization.** Tracks are functions of absolute
time, so two sinks that sample the time a thing is seen or heard agree with
each other. Neither knows the other exists. A sink that lags samples further
ahead.

**Lag is the driver's business.** Only the driver can ask the device how far
behind it is, so the driver supplies `clock` and nothing above it sees a lag:
no parameter, no setting, no delay in the public API. Lag and drift are the
same fact, since a clock that is late or slightly fast is still a map from `n`
to `T`. The driver measures again as it runs.

Windows are close to this now: X11 and macOS both report refresh times, and
the pacer turns them into `target_timestamp`. The audio drivers ask before
each pull when its first sample will be heard: `snd_pcm_delay` on ALSA, the
queue's time and the device's latency on macOS, `getOutputTimestamp` on the web.

**A start can arrive too late.** Speakers that are 200 ms behind have already
drawn the next 200 ms when a key is pressed. Nothing can make that jump sound
on time there. The sink does the best that is left. A finite clip plays whole
from the first sample not yet drawn, because half a jump is worse than a late
one. A loop joins in phase, because staying on the beat is what a loop is for.
A start stamped far enough ahead is exact on every sink.

A start from before the sink opened is not late. The sink joins the sound
wherever it has got to, and hears nothing of one that is over.

**A delay someone wants is part of the music.** `delay(d, x)(t) = x(t − d)`
works on a clip, a track or a scene and gives back the same kind of thing. An
echo is a delayed clip on a second track. It is never how lag is corrected.

**Live and looped tracks mix like any others.** Foldlight's sky is
still today. Drifting clouds in it would be a loop. The cat is a clip whose
inputs the simulation writes. The theme is a loop and the jump is a finite
clip. The application plays clips and writes
inputs. It does not assemble frames.

**A still scene needs no pulls.** If no track varies between now and the next
start, a sink has nothing new to sample. `AppData::Skipped` states by
hand what this makes derivable.

## 5. How a loop gets cheap

A clip says what it is. The compiler decides what to keep, and no caller marks
a track "cached". There are three cases, and two exist in some form:

- **Part of the picture does not read `t`.** Tabulate it once. The scene
  compiler already does this with the Foldlight sky
  (`pixelflow-core/src/lattice/materialize.rs`).
- **Part of it reads `t` only to move.** Drifting clouds are a fixed picture
  sampled at `x − v·t`. Tabulate the picture and move the sample point. The
  cost is one tile, however long the loop. Reconstruction between pixels
  changes them, so it stays something the caller permits.
- **The whole cycle is small.** Tabulate it over time. Audio already does this
  for exact cycles up to 4 MiB. It rarely suits a window: one second at
  1080p and 60 Hz is about 500 MB.

Tracks are separate in meaning, not necessarily in code. The compiler may fuse
two into one program or keep one's table and sample it from another. By law 7
a table belongs to one track, so mixing loops never multiplies their sizes.

Local time is formed by subtracting the start, and wrapping if the clip loops,
in integers. Only then is it an `f32`. Audio does this today; windows need it
for the same reason.

## 6. Where the code is

| Noun | Sound | Picture |
|---|---|---|
| layer | `gain·mix + field`, written into the mixer | `Rgba::over`, premultiplied |
| clip | `Sound` | none |
| track | `Track`, one slot (`pixelflow-runtime/src/audio/slot.rs`) | none |
| clock | measured by the driver at each pull (`audio/timeline.rs`) | `target_timestamp`, from refresh times |
| scene | `AudioScene` | none; `Scene` is one bound frame |
| sink | `AudioTarget`, any number per scene, opened by `CreateSink` | a native window; commands reach only the primary one |

What the model removes or renames:

- `add_overlay` is binding a clip whose `g` is not 1.
- `display::messages::Window` is a lent frame, a buffer on its way to a sink.
  Lending by value is right and stays. The name does not.
- `WindowId` names sound sinks too, so it is a sink's id.
- `WindowId::PRIMARY` is where every window command goes. Commands and input
  need the window's own id before there can be two.
- `RequestFrame` stops reaching applications whose scene is clips and inputs.
  An application that computes whole frames can keep it.

## 7. Order of work

1. **Sound, one sink.** Built. Tracks are slots.
2. **Sound, two sinks.** Built. Drivers report a clock, starts are stamped, and
   a scene is prepared once for each sink. Law 6 is the test: each sink's
   output is unchanged by the other's pulls.
3. **A picture track.** The bouncing ball, played once, with its thump.
4. **Foldlight.** Add drifting clouds; then clouds, cat, theme and jump are
   four tracks.
5. **Two windows.** Ids through the engine and both native drivers. Closing a
   window then ends only that sink, and the application decides whether to quit.

## 8. Open

- **Correcting a clock without a click.** A new measurement moves `clock(n)`.
  Today it places only the starts that come after it. A loop that is already
  playing keeps its own device's rate, so it drifts slowly against other sinks
  and is out of phase after a dropout. Sound cannot jump, so the driver has to
  bend the rate slightly until it agrees. How fast it may bend is unmeasured, and a table baked at the
  nominal rate is then sampled between its entries.
- **Devices that misreport their lag.** Some Bluetooth devices do. A user's
  correction would belong in the driver's settings, not in an application.
- **Losing a device.** That sink logs an error and ends, and the rest play on.
  The application is not told yet.
- **Changing devices.** A macOS sink reads its device's latency once, when it
  opens. If the default output changes, the old latency is used.
- **Choosing a clip without compiling.** Clips are bound before they are
  played. For a window the likely form is one program that picks each
  track's clip by a uniform, since `If` skips an arm nobody needs. Its cost as
  clips are added is unmeasured.
- **Live inputs to sound.** An input that steps between blocks clicks. Sound
  may need its inputs interpolated, where a window does not.
- **The terminal.** Its cell grid is a separate program with its own frame
  type. It is a live track in this model, and nothing here needs it to move.
