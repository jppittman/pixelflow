use super::super::*;
use pixelflow_core::Kernel;
use std::time::Duration;

#[test]
fn cycles_wrap_before_float_conversion_across_odd_device_blocks() {
    let mut scene = AudioScene::default();
    let track = scene.track();
    let sound = scene.bind(Kernel::x().periodic_x(0.375), None);
    let mut target = scene.prepare(8.try_into().unwrap());
    track.present(sound).unwrap();
    target.render(&mut [0.; 1]);
    target.cursor = 1 << 40;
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
    let mut target = scene.prepare(RATE.try_into().unwrap());
    track.present(sound).unwrap();
    target.render(&mut [0.; 1]);
    let start = PERIOD * 1_000_000 - 32;
    target.cursor = start;
    let mut samples = [0.; 65];
    target.render(&mut samples);
    for (i, sample) in samples.into_iter().enumerate() {
        let index = (start + i as u64) % PERIOD;
        let expected = index as f32 * (1. / RATE as f32) * GAIN;
        assert_eq!(sample, expected, "sample {i}, cycle index {index}");
    }
}

#[test]
fn seconds_cross_block_boundaries_and_a_closed_producer_finishes() {
    let mut scene = AudioScene::default();
    let track = scene.track();
    let sound = scene.bind(Kernel::x(), Duration::from_millis(501));
    let mut target = scene.prepare(8.try_into().unwrap());
    track.present(sound).unwrap();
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
    let mut target = scene.prepare(512.try_into().unwrap());
    let mut block = [1.; 513];
    target.render(&mut block);
    assert_eq!(block, [0.; 513]);
    track.present(sound).unwrap();
    target.render(&mut []);
    target.render(&mut block[..127]);
    target.render(&mut block[127..]);
    assert_eq!(target.cursor(), 1026);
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
    let mut target = scene.prepare(4.try_into().unwrap());
    track.present(sound).unwrap();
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
    let mut target = scene.prepare(2.try_into().unwrap());
    a_track.present(a).unwrap();
    b_track.present(b).unwrap();
    let mut frame = [0.; 2];
    target.render_frames(&mut frame, 2, |v| v);
    assert_eq!(frame, [1., 1.]);
    b_track.present(b).unwrap();
    let mut output = [0.; 6];
    target.render_frames(&mut output, 2, |v| v);
    assert_eq!(output, [1., 1., 0.5, 0.5, 0., 0.]);
    drop(target);
    assert!(b_track.present(b).is_err());
}

#[test]
fn the_newest_sound_wins_however_many_go_unread() {
    const UNREAD: usize = 1000;
    let mut scene = AudioScene::default();
    let track = scene.track();
    let old = scene.bind(Kernel::constant(0.25), Duration::from_secs(1));
    let new = scene.bind(Kernel::constant(0.5), Duration::from_secs(1));
    let mut target = scene.prepare(8.try_into().unwrap());
    for _ in 0..UNREAD {
        track.present(old).unwrap();
    }
    track.present(new).unwrap();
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
    let mut target = scene.prepare(8.try_into().unwrap());
    let mut samples = [1.; 3];
    target.render(&mut samples);
    assert_eq!(samples, [0.; 3]);
    let mut port = Some(ramp);
    assert_eq!(send_port(&mut port, &track), Flush::Done);
    assert!(port.is_none());
    target.render(&mut samples);
    assert_eq!(samples, [0., 0.125, 0.25]);
    track.present(pulse).unwrap();
    target.render(&mut samples);
    assert_eq!(samples, [-0.5, -0.5, 0.]);
    track.present(pulse).unwrap();
    track.present(zero).unwrap();
    target.render(&mut samples);
    assert_eq!(samples, [0.; 3]);
    track.present(zero).unwrap();
    track.present(ramp).unwrap();
    target.render(&mut samples);
    assert_eq!(samples, [0., 0.125, 0.25]);
    track.present(zero).unwrap();
    target.render(&mut samples);
    assert_eq!(samples, [0.; 3]);
}

#[test]
fn two_tracks_share_a_field_but_keep_independent_origins() {
    let mut scene = AudioScene::default();
    let a = scene.track();
    let b = scene.track();
    let ramp = scene.bind(Kernel::x().periodic_x(0.5), None);
    let mut target = scene.prepare(8.try_into().unwrap());
    a.present(ramp).unwrap();
    target.render(&mut [0.; 1]);
    b.present(ramp).unwrap();
    let mut samples = [0.; 3];
    target.render(&mut samples);
    assert_eq!(samples, [0.125, 0.375, 0.625]);
    a.present(Sound::ZERO).unwrap();
    target.render(&mut samples);
    assert_eq!(samples, [0.375, 0., 0.125]);
}

#[test]
#[should_panic(expected = "sound belongs to a different audio scene")]
fn track_refuses_a_foreign_sound_before_it_reaches_the_device() {
    let mut a = AudioScene::default();
    let mut b = AudioScene::default();
    let sound = a.bind(Kernel::x(), Duration::from_secs(1));
    b.track().present(sound).unwrap();
}

#[test]
fn finite_domain_clips_a_periodic_field_across_a_mixer_block() {
    let mut scene = AudioScene::default();
    let track = scene.track();
    let cycle = Kernel::x().periodic_x(0.5);
    let sound = scene.bind(cycle, ..Duration::from_millis(32_126));
    let mut target = scene.prepare(8.try_into().unwrap());
    track.present(sound).unwrap();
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
    let mut target = scene.prepare(8.try_into().unwrap());
    track.present(sound).unwrap();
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
        let mut target = scene.with_image(image).prepare(rate.try_into().unwrap());
        track.present(sound).unwrap();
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
    let mut target = scene.prepare(8.try_into().unwrap());
    earlier.play().unwrap();
    later.play().unwrap();
    target.render(&mut [0.; 1]);
    overlay.play().unwrap();
    let mut first = [0.; 2];
    target.render(&mut first);
    assert_eq!(first, [0.1875, 0.21875]);
    overlay.play().unwrap();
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
    let mut target = scene.with_image(image).prepare(512.try_into().unwrap());
    base.play().unwrap();
    half.play().unwrap();
    fade.play().unwrap();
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
    let mut target = scene.prepare(8.try_into().unwrap());
    cue.play().unwrap();
    target.render(&mut [0.; 1]);
}

#[test]
fn sampled_rows_interpolate_across_rows_and_wrap_on_a_coprime_clock() {
    let data = vec![0., 0.5, -0.5, 1., 0., -1.];
    let mut scene = AudioScene::default();
    let track = scene.track();
    let sound = scene.bind_loop(pixelflow_core::DiscreteManifold::new(data.clone(), 3, 2));
    track.present(sound).unwrap();
    let mut target = scene.prepare(7.try_into().unwrap());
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
fn crossfade_uses_local_time_and_preserves_other_tracks() {
    let mut scene = AudioScene::default();
    let bed = scene.add(Kernel::constant(0.125), Duration::from_secs(2));
    let track = scene.crossfade_track(Duration::from_millis(20));
    let a = scene.bind(Kernel::constant(0.5), Duration::from_secs(1));
    let b = scene.bind(Kernel::constant(-0.5), Duration::from_secs(1));
    let mut target = scene.prepare(48_000.try_into().unwrap());
    bed.play().unwrap();
    track.present(a).unwrap();
    let mut lead = [0.; 17];
    target.render(&mut lead);
    assert_eq!(lead, [0.625; 17]);
    track.present(b).unwrap();
    let mut samples = [0.; 1021];
    target.render(&mut samples[..191]);
    track.present(a).unwrap();
    target.render(&mut samples[191..]);
    for (i, x) in samples.into_iter().enumerate() {
        let expected = -0.375 + i.abs_diff(960) as f32 / 960.;
        assert!((x - expected).abs() < 1e-6, "frame {i}: {x} vs {expected}");
    }
    target.render(&mut samples);
    assert!((samples[0] - (-0.375 + 61. / 960.)).abs() < 1e-6);
    assert_eq!(samples[960], 0.625);
    track.present(Sound::ZERO).unwrap();
    target.render(&mut lead);
    assert_eq!(lead, [0.125; 17]);
}

#[test]
fn alternating_loop_is_independent_of_device_pull_partition() {
    for hz in [44_100u32, 48_000, 96_000, 192_000] {
        let mut scene = AudioScene::default();
        let track = scene.track();
        let data = [-0.5, 0.5].repeat(24_000);
        let sound = scene.bind_loop(pixelflow_core::DiscreteManifold::new(data, 24_000, 2));
        let mut target = scene.prepare(hz.try_into().unwrap());
        let mut reference = vec![0_f32; 2 * hz as usize + 1025];
        for size in [128, 191, 1021] {
            track.present(sound).unwrap();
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
fn rapid_replacements_follow_the_same_sample_clock_across_pull_sizes() {
    let render = |size| {
        let mut scene = AudioScene::default();
        let track = scene.crossfade_track(Duration::from_millis(20));
        let [a, b, c, d] = [0.25, 0.5, -0.25, -0.5]
            .map(|v| scene.bind(Kernel::constant(v), Duration::from_secs(1)));
        let mut target = scene.prepare(44_100.try_into().unwrap());
        let mut out = vec![0.; 3000];
        for (sound, range) in [
            (a, 0..13),
            (b, 13..99),
            (c, 99..500),
            (d, 500..1100),
            (a, 1100..3000),
        ] {
            track.present(sound).unwrap();
            for chunk in out[range].chunks_mut(size) {
                target.render(chunk);
            }
        }
        out
    };
    let expected = render(1);
    assert_eq!(expected[13], 0.25);
    assert_eq!(expected[895], 0.5);
    assert_eq!(expected[1777], -0.5);
    assert_eq!(expected[2659], 0.25);
    for size in [63, 128, 191, 513, 1021] {
        assert_eq!(expected, render(size), "pull size {size}");
    }
}

#[test]
fn a_stop_nobody_read_still_cuts_instead_of_fading() {
    let mut scene = AudioScene::default();
    let track = scene.crossfade_track(Duration::from_millis(500));
    let a = scene.bind(Kernel::constant(0.5), Duration::from_secs(2));
    let b = scene.bind(Kernel::constant(-0.5), Duration::from_secs(2));
    let mut target = scene.prepare(8.try_into().unwrap());
    track.present(a).unwrap();
    let mut samples = [0.; 2];
    target.render(&mut samples);
    assert_eq!(samples, [0.5; 2]);
    track.present(Sound::ZERO).unwrap();
    track.present(b).unwrap();
    target.render(&mut samples);
    assert_eq!(samples, [-0.5; 2]);
}

#[test]
fn a_crossfade_blends_the_gain_of_an_overlay_with_its_field() {
    const RATE: u32 = 8;
    const FADE: f32 = 4.;
    let mut scene = AudioScene::default();
    let bed = scene.add(Kernel::constant(0.5), Duration::from_secs(4));
    let track = scene.crossfade_track(Duration::from_millis(500));
    let mut duck = |field, gain| {
        let field = Kernel::constant(field);
        let gain = Some(Kernel::constant(gain));
        scene.register(field, Duration::from_secs(2).into(), gain)
    };
    let quiet = duck(0.125, 0.);
    let loud = duck(-0.125, 0.5);
    let mut target = scene.prepare(RATE.try_into().unwrap());
    bed.play().unwrap();
    track.present(quiet).unwrap();
    let mut samples = [0.; 2];
    target.render(&mut samples);
    assert_eq!(samples, [0.125; 2]);
    track.present(loud).unwrap();
    let mut samples = [0.; 6];
    target.render(&mut samples);
    for (i, sample) in samples.into_iter().enumerate() {
        let w = (i as f32 / FADE).min(1.);
        let blend = |a: f32, b: f32| a + (b - a) * w;
        let expected = blend(0., 0.5) * 0.5 + blend(0.125, -0.125);
        assert!((sample - expected).abs() < 1e-6, "sample {i}: {sample}");
    }
}
