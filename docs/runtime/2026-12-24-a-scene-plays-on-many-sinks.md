# A scene plays on many sinks

Status: `Proposed` (2026-12-24). Sound is built: scenes, starts, and any number
of sinks. §6 says what the code has today, and §7 what comes next.

**Goal: one model for picture and sound. A scene is a kernel. It reads the time
since things started, and any number of sinks sample it. A window is a sink. So
are speakers, and so are headphones.**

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
| start | a function of the timeline: the moment a thing last began, or none |
| time | what a kernel reads of a start: `now − start` |
| scene | a kernel, and the starts it reads |
| sink | a place that samples a scene: a lattice, a device, and a clock |
| clock | a sink's map from its own sample or frame number to the time on the timeline when that one is seen or heard |

What is not a noun, because the language already says it:

| Idea | Kernel |
|---|---|
| mix, or layer | `a + b`, or `over` for colour |
| duck, or fade | `gain * mix + voice` |
| crossfade | `a * (1 − w) + b * w` |
| loop | `tune.at(time % 16.0, 0.0)` |
| a sound with an end | `(t >= 0 & t < end).select(sound, 0.0)` |
| delay, or echo | `sound.at(t − d, 0.0)` |
| track, clip, bus | the name of a subexpression |

A mixer in the runtime would be a second language for composing fields, weaker
than the one the fields are written in. A window has always been given one
kernel. A speaker is too.

## 3. The laws

1. **Sinks only observe.** Sample `n` of a sink is `scene(clock(n))`, whatever
   other sinks exist and however often they sample. The one exception is a
   start that arrives too late for a sink (§4).
2. **The latest request wins.** None is refused because an earlier one is
   unread.
3. **A sample does not depend on its pull.** The same time gives the same
   value, whichever block it is drawn in and however long the scene has played.

Everything else follows from the algebra of kernels. Scenes compose because
kernels do.

## 4. What follows

**The start is all the runtime supplies.** A kernel cannot know when a key was
pressed, or when a device will be heard. The application sets a `Start` with
`play` and `stop`, and each sink works out the time since then.

**A start is stamped once.** With two sinks there are two next pulls, so "at
the next pull" would break law 1. Every sink reads the same stamp.

**Time is exact, because it is two integers.** An `f32` of seconds cannot tell
samples apart after a few minutes. So a kernel is given whole seconds and
samples into the second, each exact. `time % period` reduces the seconds first,
with one rounding, and only then adds the rest. A loop is as precise after a
hundred days as in its first cycle. Samples are added as `Int`, since the
optimizer may regroup an `f32` sum and break law 3.

**Sinks open and close by message.** Applications send `CreateSink` and
`DestroySink` to the engine, which passes them to the platform driver beside
the messages for windows. Each platform implements them. There is no call that
opens a device.

**The platform names its devices, and the application does not.** ALSA, CoreAudio
and a browser each identify a device differently. An application sends
`RequestAudioDevices` and is sent a list of `AudioDevice`s, as it is for a paste.
Each shows a label and keeps the platform's name private, so only a device the
runtime offered can be asked for.

**Playing cannot fail.** A start is a moment whether or not anyone is
listening, so losing a device is the driver's news.

**A start holds a value, not a queue.** A queue gives each request to one
reader. With two sinks, each would miss what the other took. A start is one
slot that is replaced and read, never drained. It holds the latest request and
the one before it, because a request stamped ahead leaves the earlier one in
force until then.

**Picture and sound can share a start.** The ball's height and its thump come
from the same time, so one `play` begins both.

```text
p = (time % T) / T
picture: a ball at height 4·h·p·(1 − p)
sound:   a thump that starts where p = 0
```

**Routing is choosing a scene.** A sink is given the scene it samples. Main
and cue mixes are two kernels sharing subexpressions and starts.

**A shared clock is the synchronization.** Two sinks that sample the time a
thing is seen or heard agree with each other. Neither knows the other exists. A
sink that lags samples further ahead.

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
on time there. What is best depends on the sound, so a start is made one way or
the other. `Start::whole` begins at the first sample not yet drawn, because
half a jump is worse than a late one. `Start::in_phase` joins where the sound
should be, because staying on the beat is what a loop is for. A start stamped
far enough ahead is exact on every sink.

A start from before the sink opened is not late. The sink joins the sound
wherever it has got to, and hears nothing of one that is over.

**A still scene needs no pulls.** If nothing a scene reads varies before the
next start, a sink has nothing new to sample. `AppData::Skipped` states by hand
what this makes derivable.

## 5. What is worth keeping

The runtime keeps no loops. A caller who wants one tabulated bakes it on a
lattice and samples the table, as for any other field:

```text
table = Lattice::index(n).bake(cycle)
loop  = table.kernel().at((time % period) * n / period, 0.0)
```

Foldlight's 16-second tune and jump need none of this. Run live they cost 0.3%
of one core at 48 kHz (AVX-512, unoptimized test build of the runtime, measured
2026-12-25). Compiling them takes about a quarter of a second, once, and one
extraction serves every sample rate because the rate is an argument.

For pictures the scene compiler already tabulates a part that does not read
time (`pixelflow-core/src/lattice/materialize.rs`). A part that reads time only
to move, such as drifting clouds, is a fixed picture sampled at `x − v·t`, and
costs one tile however long the loop.

## 6. Where the code is

| Noun | Sound | Picture |
|---|---|---|
| start | `Start`, one slot (`pixelflow-runtime/src/audio/slot.rs`) | none |
| time | `Time`, set for each block (`audio/start.rs`) | uniforms the application writes |
| scene | `AudioScene`: a kernel and its starts | a kernel; `Scene` is one bound frame |
| clock | measured by the driver at each pull (`audio/timeline.rs`) | `target_timestamp`, from refresh times |
| sink | `AudioTarget`, any number per scene, opened by `CreateSink` | a native window; commands reach only the primary one |

What the model still renames or removes:

- `display::messages::Window` is a lent frame, a buffer on its way to a sink.
  Lending by value is right and stays. The name does not.
- `WindowId` names sound sinks too, so it is a sink's id.
- `WindowId::PRIMARY` is where every window command goes. Commands and input
  need the window's own id before there can be two.
- `RequestFrame` stops reaching applications whose scene is a kernel of starts
  and inputs. An application that computes whole frames can keep it.

## 7. Order of work

1. **Sound.** Built. Starts are stamped, drivers report a clock, and each sink
   samples the scene's kernel. Laws 1 and 3 are the tests.
2. **A picture that reads a start.** The bouncing ball, played once, with its
   thump. `Start` and `Time` then move out of `audio`.
3. **Foldlight.** Add drifting clouds.
4. **Two windows.** Ids through the engine and both native drivers. Closing a
   window then ends only that sink, and the application decides whether to quit.

## 8. Open

- **Correcting a clock without a click.** A new measurement moves `clock(n)`.
  Today it places only the starts that come after it. A loop that is already
  playing keeps its own device's rate, so it drifts slowly against other sinks
  and is out of phase after a dropout. Sound cannot jump, so the driver has to
  bend the rate slightly until it agrees. The rate is an argument, so bending it
  compiles nothing. How fast it may bend is unmeasured.
- **Devices that misreport their lag.** Some Bluetooth devices do. A user's
  correction would belong in the driver's settings, not in an application.
- **A signal that is not a number.** A device plays silence in place of those
  samples, and its driver logs an error once, from a thread that may wait. An
  offline render panics.
- **Losing a device.** That sink logs an error and ends, and the rest play on.
  The application is not told yet, of this or of a bad signal. On macOS the sink
  ends when its queue refuses a buffer. A device that only stops asking for them
  is not noticed.
- **Changing devices.** A macOS sink reads its device's latency once, when it
  opens. If the default output changes, the old latency is used.
- **Sampled windows.** A `SampledWindow` takes clips an application computes
  while it runs. It does not keep law 1: each sink begins a clip at its own next
  pull, and one opened later does not hear it. Stamping a clip like a start would
  fix that.
- **A sound chosen later.** Every other sound a scene may play is in its kernel, so
  adding one means compiling again. A window has the same limit.
- **Live inputs to sound.** A scene reads only starts. An input that steps
  between blocks clicks, so sound may need its inputs interpolated, where a
  window does not.
- **The terminal.** Its cell grid is a separate program with its own frame
  type. Nothing here needs it to move.
