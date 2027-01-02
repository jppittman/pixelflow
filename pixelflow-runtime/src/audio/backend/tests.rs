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
        self.target
            .render_frames(heard.into(), output, channels)
            .expect("a numeric signal");
    }
}

/// `field` of the time since `start`, for `seconds`, and silence around it.
fn once(start: &Start, seconds: f32, field: impl Into<Kernel>) -> Kernel {
    let time = start.time();
    let sounding = time.started().and(&time.seconds().lt(&seconds.into()));
    sounding.select(field, 0.)
}

/// Past the domain of `sin`.
fn not_a_number(start: &Start) -> Kernel {
    start.time().seconds().add(&1e9.into()).sin()
}

/// A ramp from 0 to `period`, over and over.
fn ramp(start: &Start, period: f32) -> Kernel {
    start.time().started().select(start.time() % period, 0.)
}

#[test]
fn a_loop_keeps_exact_time_for_months_across_odd_device_blocks() {
    const RATE: u32 = 48_000;
    const DAY: i64 = 24 * 60 * 60;
    const SAMPLES: usize = 600;
    // Periods of any length: whole samples, a fraction of one, over a second.
    for period in [0.375, 0.1, 7., 120., 0.7001] {
        let start = Start::in_phase();
        let scene = AudioScene::new(ramp(&start, period).mul(&(1. / 128.).into()), [&start]);
        let mut sink = Speaker::open(&scene, RATE);
        start.play_at(sink.now());
        sink.render(&mut [0.; 1]);
        // A few samples before a whole second, a hundred days in.
        sink.target.cursor = i64::from(RATE) * 100 * DAY - 300;
        let first = sink.target.cursor;
        let mut out = [0.; SAMPLES];
        for part in out.chunks_mut(127) {
            sink.render(part);
        }
        let period = f64::from(period);
        for (i, sample) in out.into_iter().enumerate() {
            let time = (first + i as i64) as f64 / f64::from(RATE);
            let expected = time.rem_euclid(period);
            let actual = f64::from(sample) * 128.;
            assert!(
                (0. ..period).contains(&actual),
                "{actual} outside the cycle"
            );
            // The end of one cycle is as near to the start of the next.
            let apart = (actual - expected).abs();
            let apart = apart.min(period - apart);
            assert!(
                apart < 1e-5,
                "period {period}, sample {i}: {actual} for {expected}"
            );
        }
    }
}

#[test]
fn a_sample_is_the_same_however_it_is_pulled() {
    const RATE: usize = 1000;
    let start = Start::in_phase();
    let tone = (start.time() % 16.).mul(&440.0.into()).sin();
    let scene = AudioScene::new(tone, [&start]);
    let opened = Instant::now();
    start.play_at(opened);
    let play = |block: usize| {
        let mut sink = Speaker::open_at(&scene, RATE as u32, opened);
        let mut out = vec![0.; 40 * RATE];
        for part in out.chunks_mut(block) {
            sink.render(part);
        }
        out
    };
    let whole = play(40 * RATE);
    assert_eq!(whole[..RATE], whole[16 * RATE..17 * RATE]);
    for block in [1, 127, 480] {
        assert!(whole == play(block), "blocks of {block} differ");
    }
}

#[test]
fn a_sound_crosses_blocks_and_ends_after_its_start_is_dropped() {
    let hit = Start::whole();
    let scene = AudioScene::new(once(&hit, 0.6, hit.time().seconds()), [&hit]);
    let mut sink = Speaker::open(&scene, 8);
    hit.play_at(sink.now());
    drop(hit);
    let mut samples = [1.; 7];
    sink.render(&mut []);
    for part in samples.chunks_mut(3) {
        sink.render(part);
    }
    assert_eq!(samples, [0., 0.125, 0.25, 0.375, 0.5, 0., 0.]);
}

#[test]
fn sounds_add_clip_and_restart_in_stereo() {
    let [a, b] = [Start::whole(), Start::whole()];
    let mix = once(&a, 1., 0.75).add(&once(&b, 1., 0.5));
    let mut sink = Speaker::open(&AudioScene::new(mix, [&a, &b]), 2);
    a.play_at(sink.now());
    b.play_at(sink.now());
    let mut frame = [0.; 2];
    sink.render_frames(&mut frame, 2);
    assert_eq!(frame, [1., 1.]);
    b.play_at(sink.now());
    let mut output = [0.; 6];
    sink.render_frames(&mut output, 2);
    assert_eq!(output, [1., 1., 0.5, 0.5, 0., 0.]);
}

#[test]
fn a_gain_ducks_what_it_multiplies_and_nothing_else() {
    let [music, voice] = [Start::in_phase(), Start::whole()];
    // While it sounds, the voice fades the music in from nothing.
    let gain = once(&voice, 0.375, voice.time().seconds().sub(&1.0.into())).add(&1.0.into());
    let mix = ramp(&music, 1.).mul(&gain).add(&once(&voice, 0.375, 0.125));
    let mut sink = Speaker::open(&AudioScene::new(mix, [&music, &voice]), 8);
    music.play_at(sink.now());
    sink.render(&mut [0.; 1]);
    voice.play_at(sink.now());
    let mut out = [0.; 5];
    sink.render(&mut out);
    assert_eq!(out, [0.125, 0.15625, 0.21875, 0.5, 0.625]);
}

#[test]
fn the_newest_request_wins_however_many_go_unread() {
    const UNREAD: usize = 1000;
    let start = Start::in_phase();
    let scene = AudioScene::new(
        ramp(&start, 0.5).add(&1.0.into()).mul(&0.5.into()),
        [&start],
    );
    let mut sink = Speaker::open(&scene, 8);
    let mut out = [0.; 3];
    for _ in 0..UNREAD {
        start.stop_at(sink.now());
        start.play_at(sink.now());
    }
    sink.render(&mut out);
    assert_eq!(out, [0.5, 0.5625, 0.625]);
    for _ in 0..UNREAD {
        start.play_at(sink.now());
        start.stop_at(sink.now());
    }
    sink.render(&mut out);
    assert_eq!(out, [0.5; 3]);
}

#[test]
fn an_earlier_stop_replaces_the_stop_and_not_the_play() {
    let hit = Start::whole();
    let time = hit.time();
    let scene = AudioScene::new(time.started().select(0.5, 0.), [&hit]);
    let mut sink = Speaker::open(&scene, 8);
    let after = |samples: u32| sink.now() + std::time::Duration::from_secs(1) * samples / 8;
    hit.play_at(after(1));
    hit.stop_at(after(5));
    hit.stop_at(after(3));
    let mut out = [1.; 6];
    sink.render(&mut out);
    assert_eq!(out, [0., 0.5, 0.5, 0., 0., 0.]);
}

#[test]
fn two_starts_of_one_sound_keep_their_own_time() {
    let [a, b] = [Start::in_phase(), Start::in_phase()];
    let scene = AudioScene::new(ramp(&a, 0.5).add(&ramp(&b, 0.5)), [&a, &b]);
    let mut sink = Speaker::open(&scene, 8);
    a.play_at(sink.now());
    sink.render(&mut [0.; 1]);
    b.play_at(sink.now());
    let mut samples = [0.; 3];
    sink.render(&mut samples);
    assert_eq!(samples, [0.125, 0.375, 0.625]);
    a.stop_at(sink.now());
    sink.render(&mut samples);
    assert_eq!(samples, [0.375, 0., 0.125]);
}

#[test]
#[should_panic(expected = "not one of the scene's starts")]
fn a_start_left_out_of_its_scene_is_refused() {
    let [a, b] = [Start::whole(), Start::whole()];
    let _scene = AudioScene::new(once(&a, 1., 0.5).add(&once(&b, 1., 0.5)), [&a]);
}

#[test]
#[should_panic(expected = "not a number")]
fn a_signal_that_is_not_a_number_stops_an_offline_render() {
    let start = Start::whole();
    let mut target = AudioScene::new(not_a_number(&start), [&start]).prepare(8.try_into().unwrap());
    target.render(Instant::now(), &mut [0.; 1]);
}

#[test]
fn a_device_is_given_silence_only_where_the_signal_is_not_a_number() {
    let bad = Start::whole();
    let mix = Kernel::constant(0.25).add(&once(&bad, 0.25, not_a_number(&bad)));
    let mut sink = Speaker::open(&AudioScene::new(mix, [&bad]), 8);
    bad.play_at(sink.now() + Duration::from_millis(250));
    let mut out = [1.; 12];
    let drawn = sink.target.render_frames(sink.now().into(), &mut out, 2);
    assert_eq!(drawn, Err(NotANumber));
    assert_eq!(
        out,
        [
            0.25, 0.25, 0.25, 0.25, 0., 0., 0., 0., 0.25, 0.25, 0.25, 0.25
        ]
    );
    // The next block is not blamed for the last.
    let mut out = [1.; 2];
    sink.render(&mut out);
    assert_eq!(out, [0.25; 2]);
}

/// A loop over a baked table, and the start that plays it.
fn table_loop(first: f32) -> (AudioScene, Start) {
    let start = Start::in_phase();
    let table = pixelflow_core::DiscreteManifold::new(vec![first, 0.5], 2, 1).kernel();
    let phase = (start.time() % 0.5).mul(&4.0.into());
    (
        AudioScene::new(table.at([Kernel::from(phase), Kernel::from(0.)]), [&start]),
        start,
    )
}

#[test]
fn one_image_rebinds_tables_and_serves_every_rate() {
    let image = table_loop(0.).0.export().leak();
    for rate in [8, 16] {
        let (scene, start) = table_loop(0.25);
        let mut sink = Speaker::open(&scene.with_image(image), rate);
        start.play_at(sink.now());
        let mut out = [0.; 259];
        sink.render(&mut out);
        for (i, v) in out.into_iter().enumerate() {
            let half = rate as usize / 4;
            assert_eq!(
                v,
                if (i / half).is_multiple_of(2) {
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
fn a_stale_image_cannot_play_the_wrong_signal() {
    let image = table_loop(0.).0.export().leak();
    let start = Start::whole();
    let other = AudioScene::new(start.time().seconds(), [&start]);
    let _target = other.with_image(image).prepare(8.try_into().unwrap());
}

#[test]
fn what_one_sink_pulls_never_changes_another() {
    let [music, pulse] = [Start::in_phase(), Start::whole()];
    let mix = ramp(&music, 0.5).add(&once(&pulse, 0.0995, -0.5));
    let scene = AudioScene::new(mix, [&music, &pulse]);
    let opened = Instant::now();
    let play = |partner: Option<u32>| {
        let changes: [(u64, &dyn Fn(Instant)); 4] = [
            (10, &|at| music.play_at(at)),
            (250, &|at| pulse.play_at(at)),
            (400, &|at| music.stop_at(at)),
            (650, &|at| pulse.play_at(at)),
        ];
        // Whatever the last run left playing.
        music.stop_at(opened);
        pulse.stop_at(opened);
        let mut speakers = Speaker::open_at(&scene, 1000, opened);
        let mut partner = partner.map(|rate| Speaker::open_at(&scene, rate, opened));
        let mut out = [0.; 900];
        let mut changes = changes.into_iter().peekable();
        for (i, block) in out.chunks_mut(30).enumerate() {
            // Half a block ahead, so that no start is late.
            while let Some((ms, change)) = changes.next_if(|&(ms, _)| ms < 30 * i as u64 + 45) {
                change(opened + Duration::from_millis(ms));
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
    assert!(alone[249] > 0.2 && alone[250] < -0.2);
    assert_eq!(alone[649..651], [0., -0.5]);
    assert_eq!(alone[749..751], [-0.5, 0.]);
    for rate in [500, 1000, 44_000] {
        assert_eq!(alone, play(Some(rate)), "beside a sink at {rate} Hz");
    }
}

#[test]
fn a_start_ahead_of_time_is_heard_together_whatever_the_lag() {
    let blip = Start::whole();
    let scene = AudioScene::new(once(&blip, 0.0025, 0.5), [&blip]);
    let opened = Instant::now();
    blip.play_at(opened + Duration::from_millis(500));
    for lag in [0, 40, 200] {
        let mut sink = Speaker::open_at(&scene, 1000, opened).lagging(lag);
        let mut out = [0.; 600];
        sink.render(&mut out);
        // Drawing sample n when sample n - lag is heard, the sink draws early.
        let start = 500 - lag as usize;
        for (n, sample) in out.into_iter().enumerate() {
            let sounding = (start..start + 3).contains(&n);
            assert_eq!(
                sample,
                if sounding { 0.5 } else { 0. },
                "lag {lag}, sample {n}"
            );
        }
    }
}

#[test]
fn a_late_start_plays_whole_or_in_phase_as_it_was_made() {
    for (start, expected) in [
        (Start::in_phase(), [0.25, 0.375, 0.5, 0.625, 0.75]),
        (Start::whole(), [0., 0.125, 0.25, 0.375, 0.5]),
    ] {
        let scene = AudioScene::new(ramp(&start, 1.), [&start]);
        let mut sink = Speaker::open(&scene, 8).lagging(2);
        sink.render(&mut [0.; 4]);
        start.play_at(sink.now());
        let mut out = [0.; 5];
        sink.render(&mut out);
        assert_eq!(out, expected);
    }
}

#[test]
fn a_sink_opened_later_joins_what_is_already_playing() {
    let [music, tail, over] = [Start::in_phase(), Start::whole(), Start::whole()];
    let mix = ramp(&music, 0.5)
        .add(&once(&tail, 0.5, 0.5))
        .add(&once(&over, 0.5, 0.5));
    let scene = AudioScene::new(mix, [&music, &tail, &over]);
    let start = Instant::now();
    music.play_at(start);
    tail.play_at(start);
    over.play_at(start - Duration::from_secs(1));
    let mut sink = Speaker::open_at(&scene, 8, start + Duration::from_millis(375));
    let mut out = [0.; 3];
    sink.render(&mut out);
    assert_eq!(out, [0.875, 0., 0.125]);
}

#[test]
fn what_is_playing_carries_on_until_the_next_change() {
    let start = Start::whole();
    let scene = AudioScene::new(once(&start, 1., start.time().seconds()), [&start]);
    let mut sink = Speaker::open(&scene, 8);
    let second = sink.now() + Duration::from_millis(250);
    start.play_at(sink.now());
    start.play_at(second);
    let mut out = [0.; 4];
    sink.render(&mut out);
    assert_eq!(out, [0., 0.125, 0., 0.125]);
    // A change before one still to come takes its place.
    start.play_at(sink.now() + Duration::from_millis(250));
    start.stop_at(sink.now() + Duration::from_millis(125));
    sink.render(&mut out);
    assert_eq!(out, [0.25, 0., 0., 0.]);
}

#[test]
fn late_sampled_lattice_reconstructs_partial_rows_on_any_pull_schedule() {
    let mut scene = AudioScene::default();
    let mut port = scene.sampled_window(3.try_into().unwrap());
    let image = scene.export().leak();
    let mut sink = Speaker::open(&scene.with_image(image), 7);
    let data = [0., 0.25, 0.5, 0.75, 0.25, -0.25, -0.5];
    let mut whole = [0.; 25];
    port.present(&data).unwrap();
    sink.render(&mut whole);
    for (i, actual) in whole.iter().enumerate() {
        let x = i as f32 * 3. / 7.;
        let sample = |j| data.get(j).copied().unwrap_or(0.);
        let a = sample(x as usize);
        let expected = a + (sample(x as usize + 1) - a) * x.fract();
        assert!(
            (actual - expected).abs() < 0.00001,
            "sample {i}: {actual} vs {expected}"
        );
    }
    port.present(&data).unwrap();
    let mut split = [0.; 25];
    for block in split.chunks_mut(4) {
        sink.render(block);
    }
    assert_eq!(split, whole);
    port.present(&data).unwrap();
    sink.render(&mut split[..3]);
    port.present(&[0.5; 9]).unwrap();
    sink.render(&mut split[..8]);
    assert_eq!(&split[..8], &[0.5; 8]);
    port.stop().unwrap();
    sink.render(&mut split);
    assert_eq!(split, [0.; 25]);
}

#[test]
fn a_sampled_presentation_reaches_every_sink_and_outlives_a_closed_one() {
    let mut scene = AudioScene::default();
    let mut port = scene.sampled_window(4.try_into().unwrap());
    let [mut first, mut second] = [4, 4].map(|rate| Speaker::open(&scene, rate));
    port.present(&[0.5; 4]).unwrap();
    let mut out = [0.; 4];
    first.render(&mut out);
    assert_eq!(out, [0.5; 4]);
    // The other sink begins the clip at its own next pull.
    second.render(&mut out[..1]);
    second.render(&mut out[1..]);
    assert_eq!(out, [0.5; 4]);
    drop(first);
    port.present(&[0.25; 4]).unwrap();
    second.render(&mut out);
    assert_eq!(out, [0.25; 4]);
}
