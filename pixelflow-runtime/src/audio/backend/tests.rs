use super::super::*;
use pixelflow_core::Kernel;
use std::time::{Duration, Instant};

/// A simulated device that is `lag` samples behind what it has drawn.
struct Speaker {
    target: AudioTarget,
    opened: Instant,
    lag: i64,
}

impl Speaker {
    fn open(scene: &AudioScene, rate: u32) -> Self {
        Self::open_at(scene, rate, Instant::now())
    }

    fn open_at(scene: &AudioScene, rate: u32, opened: Instant) -> Self {
        Self {
            target: scene.prepare(rate.try_into().unwrap()),
            opened,
            lag: 0,
        }
    }

    fn lagging(self, lag: i64) -> Self {
        Self { lag, ..self }
    }

    fn at(&self, sample: i64) -> Instant {
        const NANOS: u128 = 1_000_000_000;
        let nanos = u128::try_from(sample).unwrap() * NANOS / u128::from(self.target.rate.get());
        self.opened + Duration::from_nanos(nanos.try_into().unwrap())
    }

    /// When the next sample is drawn, which is when it is heard without lag.
    fn now(&self) -> Instant {
        self.at(self.target.cursor)
    }

    fn render(&mut self, output: &mut [f32]) {
        self.render_frames(output, 1);
    }

    fn render_frames(&mut self, output: &mut [f32], channels: usize) {
        let heard = self.at(self.target.cursor + self.lag);
        self.target.render_frames(heard.into(), output, channels);
    }
}

#[test]
fn cycles_wrap_before_float_conversion_across_odd_device_blocks() {
    let mut scene = AudioScene::default();
    let track = scene.track();
    let sound = scene.bind(Kernel::x().periodic_x(0.375), None);
    let mut target = Speaker::open(&scene, 8);
    track.play_at(sound, target.now());
    target.render(&mut [0.; 1]);
    target.target.cursor = 1 << 34;
    let mut samples = [0.; 7];
    target.render(&mut samples);
    assert_eq!(samples, [0.125, 0.25, 0., 0.125, 0.25, 0., 0.125]);

    let mut scene = AudioScene::default();
    const RATE: u32 = 48_000;
    const PERIOD_SECONDS: u32 = 120;
    const PERIOD: u64 = RATE as u64 * PERIOD_SECONDS as u64;
    // A power-of-two gain keeps the ramp in range without introducing
    // a target-dependent reciprocal estimate into the position check.
    const GAIN: f32 = 1. / 128.;
    let ramp = Kernel::x()
        .periodic_x(PERIOD_SECONDS as f32)
        .mul(&Kernel::constant(GAIN));
    let track = scene.track();
    let sound = scene.bind(ramp, None);
    let mut target = Speaker::open(&scene, RATE);
    track.play_at(sound, target.now());
    target.render(&mut [0.; 1]);
    let start = PERIOD as i64 * 1_000_000 - 32;
    target.target.cursor = start;
    let mut samples = [0.; 65];
    target.render(&mut samples);
    for (i, sample) in samples.into_iter().enumerate() {
        let index = (start as u64 + i as u64) % PERIOD;
        let expected = index as f32 * (1. / RATE as f32) * GAIN;
        assert_eq!(sample, expected, "sample {i}, cycle index {index}");
    }
}

#[test]
fn seconds_cross_block_boundaries_and_a_closed_producer_finishes() {
    let mut scene = AudioScene::default();
    let track = scene.track();
    let sound = scene.bind(Kernel::x(), Duration::from_millis(501));
    let mut target = Speaker::open(&scene, 8);
    track.play_at(sound, target.now());
    drop(track);
    let mut samples = [0.; 7];
    for part in samples.chunks_mut(3) {
        target.render(part);
    }
    assert_eq!(samples, [0., 0.125, 0.25, 0.375, 0.5, 0., 0.]);
}

#[test]
fn a_pull_only_evaluates_the_requested_time_interval() {
    let mut scene = AudioScene::default();
    // Values beyond one second exceed the amplitude contract. Neither
    // preparation nor an early request may evaluate and validate them.
    let track = scene.track();
    let sound = scene.bind(Kernel::x(), Duration::from_secs(2));
    let mut target = Speaker::open(&scene, 512);
    let mut block = [1.; 513];
    target.render(&mut block);
    assert_eq!(block, [0.; 513]);
    track.play_at(sound, target.now());
    target.render(&mut []);
    target.render(&mut block[..127]);
    target.render(&mut block[127..]);
    assert_eq!(target.target.cursor, 1026);
    for (i, sample) in block.into_iter().enumerate() {
        assert_eq!(sample, i as f32 / 512.);
    }
}

#[test]
#[should_panic(expected = "audio field outside")]
fn invalid_amplitude_is_reported_on_the_pull_that_reaches_it() {
    let mut scene = AudioScene::default();
    let track = scene.track();
    let sound = scene.bind(Kernel::x(), Duration::from_secs(2));
    let mut target = Speaker::open(&scene, 4);
    track.play_at(sound, target.now());
    target.render(&mut [0.; 5]);
    target.render(&mut [0.; 1]);
}

#[test]
fn mixes_and_restarts_at_block_boundaries_in_stereo() {
    let mut scene = AudioScene::default();
    let a_track = scene.track();
    let a = scene.bind(Kernel::constant(0.75), Duration::from_secs(1));
    let b_track = scene.track();
    let b = scene.bind(Kernel::constant(0.5), Duration::from_secs(1));
    let mut target = Speaker::open(&scene, 2);
    a_track.play_at(a, target.now());
    b_track.play_at(b, target.now());
    let mut frame = [0.; 2];
    target.render_frames(&mut frame, 2);
    assert_eq!(frame, [1., 1.]);
    b_track.play_at(b, target.now());
    let mut output = [0.; 6];
    target.render_frames(&mut output, 2);
    assert_eq!(output, [1., 1., 0.5, 0.5, 0., 0.]);
}

#[test]
fn the_newest_sound_wins_however_many_go_unread() {
    const UNREAD: usize = 1000;
    let mut scene = AudioScene::default();
    let track = scene.track();
    let old = scene.bind(Kernel::constant(0.25), Duration::from_secs(1));
    let new = scene.bind(Kernel::constant(0.5), Duration::from_secs(1));
    let mut target = Speaker::open(&scene, 8);
    for _ in 0..UNREAD {
        track.play_at(old, target.now());
    }
    track.play_at(new, target.now());
    let mut sample = [0.];
    target.render(&mut sample);
    assert_eq!(sample, [0.5]);
}

#[test]
#[should_panic(expected = "exact whole-sample period")]
fn unlimited_field_requires_a_proven_cycle() {
    let mut scene = AudioScene::default();
    let _sound = scene.bind(Kernel::x(), None);
    let _target = scene.prepare(48_000.try_into().unwrap());
}

#[test]
#[should_panic(expected = "exact whole-sample period")]
fn unlimited_cycle_rejects_fractional_samples() {
    let mut scene = AudioScene::default();
    let _sound = scene.bind(Kernel::x().periodic_x(0.375), None);
    let _target = scene.prepare(44_100.try_into().unwrap());
}

#[test]
#[should_panic(expected = "exact whole-sample period")]
fn unlimited_cycle_rejects_inexact_float_indices() {
    let mut scene = AudioScene::default();
    let _sound = scene.bind(Kernel::x().periodic_x(512.), None);
    let _target = scene.prepare(48_000.try_into().unwrap());
}

#[test]
fn replace_zero_and_restart_share_one_port() {
    use actor_scheduler::mealy::{Flush, send_port};
    let mut scene = AudioScene::default();
    let track = scene.track();
    let ramp = scene.bind(Kernel::x().periodic_x(0.5), None);
    let pulse = scene.bind(Kernel::constant(-0.5), Duration::from_millis(250));
    let zero = scene.bind(Kernel::constant(0.), None);
    assert_eq!(zero, Sound::ZERO);
    let mut target = Speaker::open(&scene, 8);
    let mut samples = [1.; 3];
    target.render(&mut samples);
    assert_eq!(samples, [0.; 3]);
    let mut port = Some(ramp);
    assert_eq!(send_port(&mut port, &track), Flush::Done);
    assert!(port.is_none());
    // The port played on the real clock. The rest of the test keeps its own.
    track.play_at(ramp, target.now());
    target.render(&mut samples);
    assert_eq!(samples, [0., 0.125, 0.25]);
    track.play_at(pulse, target.now());
    target.render(&mut samples);
    assert_eq!(samples, [-0.5, -0.5, 0.]);
    track.play_at(pulse, target.now());
    track.stop_at(target.now());
    target.render(&mut samples);
    assert_eq!(samples, [0.; 3]);
    track.stop_at(target.now());
    track.play_at(ramp, target.now());
    target.render(&mut samples);
    assert_eq!(samples, [0., 0.125, 0.25]);
    track.stop_at(target.now());
    target.render(&mut samples);
    assert_eq!(samples, [0.; 3]);
}

#[test]
fn two_tracks_share_a_field_but_keep_independent_origins() {
    let mut scene = AudioScene::default();
    let a = scene.track();
    let b = scene.track();
    let ramp = scene.bind(Kernel::x().periodic_x(0.5), None);
    let mut target = Speaker::open(&scene, 8);
    a.play_at(ramp, target.now());
    target.render(&mut [0.; 1]);
    b.play_at(ramp, target.now());
    let mut samples = [0.; 3];
    target.render(&mut samples);
    assert_eq!(samples, [0.125, 0.375, 0.625]);
    a.stop_at(target.now());
    target.render(&mut samples);
    assert_eq!(samples, [0.375, 0., 0.125]);
}

#[test]
#[should_panic(expected = "sound belongs to a different audio scene")]
fn track_refuses_a_foreign_sound_before_it_reaches_the_device() {
    let mut a = AudioScene::default();
    let mut b = AudioScene::default();
    let sound = a.bind(Kernel::x(), Duration::from_secs(1));
    b.track().play(sound);
}

#[test]
fn finite_domain_clips_a_periodic_field_across_a_mixer_block() {
    let mut scene = AudioScene::default();
    let track = scene.track();
    let cycle = Kernel::x().periodic_x(0.5);
    let sound = scene.bind(cycle, ..Duration::from_millis(32_126));
    let mut target = Speaker::open(&scene, 8);
    track.play_at(sound, target.now());
    let mut output = [0.; 262];
    target.render(&mut output);
    assert_eq!(&output[254..], &[0.25, 0.375, 0., 0.125, 0., 0., 0., 0.]);
    target.render(&mut output);
    assert!(output.iter().all(|&v| v == 0.));
}

#[test]
fn captured_table_survives_preparation_and_partial_device_pulls() {
    let mut scene = AudioScene::default();
    let data = vec![0.125, 0.25, -0.5, 0.375];
    let field = pixelflow_core::DiscreteManifold::new(data, 4, 1).kernel();
    let track = scene.track();
    let sound = scene.bind(
        field.at(Kernel::x().mul(&Kernel::constant(8.)), 0.),
        Duration::from_millis(500),
    );
    let mut target = Speaker::open(&scene, 8);
    track.play_at(sound, target.now());
    let mut out = [1.; 7];
    target.render(&mut out[..3]);
    target.render(&mut out[3..]);
    assert_eq!(out, [0.125, 0.25, -0.5, 0.375, 0., 0., 0.]);
}

#[test]
fn one_image_rebinds_tables_and_specializes_multiple_clocks() {
    fn scene(value: f32) -> (AudioScene, Track, Sound) {
        let mut scene = AudioScene::default();
        let table = pixelflow_core::DiscreteManifold::new(vec![value, 0.5], 2, 1).kernel();
        let field = table
            .at(Kernel::x().mul(&Kernel::constant(4.)), 0.)
            .periodic_x(0.5);
        let track = scene.track();
        let sound = scene.bind(field, None);
        (scene, track, sound)
    }
    let image = scene(0.).0.export().leak();
    for rate in [8, 16] {
        let (scene, track, sound) = scene(0.25);
        let mut target = Speaker::open(&scene.with_image(image), rate);
        track.play_at(sound, target.now());
        let mut output = [0.; 259];
        target.render(&mut output);
        for (i, v) in output.into_iter().enumerate() {
            assert_eq!(
                v,
                if i % (rate as usize / 2) < rate as usize / 4 {
                    0.25
                } else {
                    0.5
                }
            );
        }
    }
}

#[test]
#[should_panic(expected = "build image does not match")]
fn stale_image_cannot_play_the_wrong_field() {
    let mut scene = AudioScene::default();
    let _sound = scene.bind(Kernel::x(), Duration::from_secs(1));
    let image = scene.export().leak();
    let mut other = AudioScene::default();
    let _sound = other.bind(Kernel::constant(0.25), Duration::from_secs(1));
    let _target = other.with_image(image).prepare(8.try_into().unwrap());
}

#[test]
fn overlay_restarts_locally_and_releases_mid_block_without_pausing_earlier_tracks() {
    let mut scene = AudioScene::default();
    let earlier = scene.add(Kernel::x().periodic_x(1.), ..);
    let overlay = scene.add_overlay(
        Kernel::constant(0.125),
        Duration::from_millis(375),
        Kernel::x(),
    );
    let later = scene.add(Kernel::constant(0.0625), Duration::from_secs(2));
    let mut target = Speaker::open(&scene, 8);
    earlier.play_at(target.now());
    later.play_at(target.now());
    target.render(&mut [0.; 1]);
    overlay.play_at(target.now());
    let mut first = [0.; 2];
    target.render(&mut first);
    assert_eq!(first, [0.1875, 0.21875]);
    overlay.play_at(target.now());
    let mut next = [0.; 4];
    target.render(&mut next);
    assert_eq!(next, [0.1875, 0.25, 0.34375, 0.8125]);
}

#[test]
fn exported_silent_overlays_compose_across_scratch_blocks() {
    let mut scene = AudioScene::default();
    let base = scene.add(Kernel::constant(0.5), Duration::from_secs(2));
    let half = scene.add_overlay(
        Kernel::constant(0.),
        Duration::from_secs(1),
        Kernel::constant(0.5),
    );
    let fade = scene.add_overlay(Kernel::constant(0.), Duration::from_secs(1), Kernel::x());
    let image = scene.export().leak();
    let mut target = Speaker::open(&scene.with_image(image), 512);
    base.play_at(target.now());
    half.play_at(target.now());
    fade.play_at(target.now());
    let mut output = [0.; 513];
    target.render(&mut output);
    for (i, sample) in output[..512].iter().enumerate() {
        assert_eq!(*sample, i as f32 / 2048.);
    }
    assert_eq!(output[512], 0.5);
}

#[test]
#[should_panic(expected = "overlay gain outside")]
fn invalid_overlay_gain_is_rejected_before_clipping() {
    let mut scene = AudioScene::default();
    let cue = scene.add_overlay(
        Kernel::constant(0.),
        Duration::from_secs(1),
        Kernel::constant(1.1),
    );
    let mut target = Speaker::open(&scene, 8);
    cue.play_at(target.now());
    target.render(&mut [0.; 1]);
}

#[test]
fn sampled_rows_interpolate_across_rows_and_wrap_on_a_coprime_clock() {
    let data = vec![0., 0.5, -0.5, 1., 0., -1.];
    let mut scene = AudioScene::default();
    let track = scene.track();
    let sound = scene.bind_loop(pixelflow_core::DiscreteManifold::new(data.clone(), 3, 2));
    let mut target = Speaker::open(&scene, 7);
    track.play_at(sound, target.now());
    let mut output = [0.; 513];
    target.render(&mut output);
    for (i, value) in output.into_iter().enumerate() {
        let left = i * 3 / 7 % data.len();
        let fraction = (i * 3 % 7) as f32 / 7.;
        let expected = data[left] * (1. - fraction) + data[(left + 1) % data.len()] * fraction;
        assert!(
            (value - expected).abs() < 1e-6,
            "sample {i}: {value} != {expected}"
        );
    }
}

#[test]
fn alternating_loop_is_independent_of_device_pull_partition() {
    for hz in [44_100u32, 48_000, 96_000, 192_000] {
        let mut scene = AudioScene::default();
        let track = scene.track();
        let data = [-0.5, 0.5].repeat(24_000);
        let sound = scene.bind_loop(pixelflow_core::DiscreteManifold::new(data, 24_000, 2));
        let mut target = Speaker::open(&scene, hz);
        let mut reference = vec![0_f32; 2 * hz as usize + 1025];
        for size in [128, 191, 1021] {
            track.play_at(sound, target.now());
            let mut block = [0.; 1021];
            for (j, chunk) in reference.chunks_mut(size).enumerate() {
                target.render(&mut block[..chunk.len()]);
                for (k, (saved, &actual)) in chunk.iter_mut().zip(&block).enumerate() {
                    let n = (j * size + k) as u64 * 24_000;
                    let frac = (n % u64::from(hz)) as f64 / f64::from(hz);
                    let expected = if (n / u64::from(hz)).is_multiple_of(2) {
                        frac - 0.5
                    } else {
                        0.5 - frac
                    };
                    assert!((f64::from(actual) - expected).abs() < 1e-6);
                    if size == 128 {
                        *saved = actual;
                    } else {
                        assert_eq!(saved.to_bits(), actual.to_bits());
                    }
                }
            }
        }
    }
}

#[test]
fn what_one_sink_pulls_never_changes_another() {
    let mut scene = AudioScene::default();
    let track = scene.track();
    let ramp = scene.bind(Kernel::x().periodic_x(0.5), ..);
    let pulse = scene.bind(Kernel::constant(-0.5), Duration::from_millis(100));
    let opened = Instant::now();
    const STARTS_MS: [(u64, bool); 4] = [(10, true), (250, false), (400, true), (650, false)];
    let play = |partner: Option<u32>| {
        let mut speakers = Speaker::open_at(&scene, 1000, opened);
        let mut partner = partner.map(|rate| Speaker::open_at(&scene, rate, opened));
        let mut out = [0.; 900];
        let mut starts = STARTS_MS.into_iter().peekable();
        for (i, block) in out.chunks_mut(30).enumerate() {
            // Half a block ahead, so that no start is late.
            while let Some((ms, repeats)) = starts.next_if(|&(ms, _)| ms < 30 * i as u64 + 45) {
                let sound = if repeats { ramp } else { pulse };
                track.play_at(sound, opened + Duration::from_millis(ms));
            }
            if let Some(partner) = &mut partner {
                partner.render(&mut [0.; 77]);
            }
            speakers.render(block);
        }
        out
    };
    let alone = play(None);
    assert_eq!(alone[9..12], [0., 0., 0.001]);
    assert_eq!([alone[249], alone[250]], [239. * (1. / 1000.), -0.5]);
    assert_eq!(alone[349..351], [-0.5, 0.]);
    for rate in [500, 1000, 44_000] {
        assert_eq!(alone, play(Some(rate)), "beside a sink at {rate} Hz");
    }
}

#[test]
fn a_start_ahead_of_time_is_heard_together_whatever_the_lag() {
    let mut scene = AudioScene::default();
    let track = scene.track();
    let blip = scene.bind(Kernel::constant(0.5), Duration::from_millis(3));
    let opened = Instant::now();
    track.play_at(blip, opened + Duration::from_millis(500));
    for lag in [0, 40, 200] {
        let mut sink = Speaker::open_at(&scene, 1000, opened).lagging(lag);
        let mut out = [0.; 600];
        sink.render(&mut out);
        // Drawing sample n when sample n - lag is heard, the sink draws early.
        let start = 500 - lag as usize;
        for (n, sample) in out.into_iter().enumerate() {
            let expected = if (start..start + 3).contains(&n) {
                0.5
            } else {
                0.
            };
            assert_eq!(sample, expected, "lag {lag}, sample {n}");
        }
    }
}

#[test]
fn a_late_start_plays_a_finite_sound_whole_and_a_loop_in_phase() {
    let expect = |sound: fn(&mut AudioScene) -> Sound, expected: [f32; 5]| {
        let mut scene = AudioScene::default();
        let track = scene.track();
        let sound = sound(&mut scene);
        let mut sink = Speaker::open(&scene, 8).lagging(2);
        sink.render(&mut [0.; 4]);
        track.play_at(sound, sink.now());
        let mut out = [0.; 5];
        sink.render(&mut out);
        assert_eq!(out, expected);
    };
    expect(
        |scene| scene.bind(Kernel::x().periodic_x(1.), ..),
        [0.25, 0.375, 0.5, 0.625, 0.75],
    );
    expect(
        |scene| scene.bind(Kernel::x(), Duration::from_millis(500)),
        [0., 0.125, 0.25, 0.375, 0.],
    );
}

#[test]
fn a_sink_opened_later_joins_what_is_already_playing() {
    let mut scene = AudioScene::default();
    let [music, effects, over] = [scene.track(), scene.track(), scene.track()];
    let ramp = scene.bind(Kernel::x().periodic_x(0.5), ..);
    let tail = scene.bind(Kernel::constant(0.5), Duration::from_millis(500));
    let start = Instant::now();
    music.play_at(ramp, start);
    effects.play_at(tail, start);
    over.play_at(tail, start - Duration::from_secs(1));
    let mut sink = Speaker::open_at(&scene, 8, start + Duration::from_millis(375));
    let mut out = [0.; 3];
    sink.render(&mut out);
    assert_eq!(out, [0.875, 0., 0.125]);
}

#[test]
fn what_is_playing_carries_on_until_the_next_start() {
    let mut scene = AudioScene::default();
    let track = scene.track();
    let [a, b, c] =
        [0.25, 0.5, -0.5].map(|v| scene.bind(Kernel::constant(v), Duration::from_secs(1)));
    let mut sink = Speaker::open(&scene, 8);
    let second = sink.now() + Duration::from_millis(250);
    track.play_at(a, sink.now());
    track.play_at(b, second);
    let mut out = [0.; 3];
    sink.render(&mut out);
    assert_eq!(out, [0.25, 0.25, 0.5]);
    // A start before one still to come takes its place.
    track.play_at(c, sink.now() + Duration::from_millis(250));
    track.stop_at(sink.now() + Duration::from_millis(125));
    sink.render(&mut out);
    assert_eq!(out, [0.5, 0., 0.]);
}
