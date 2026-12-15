use super::super::*;
use pixelflow_core::Kernel;

#[test]
fn cycles_wrap_before_float_conversion_across_odd_device_blocks() {
    let mut scene = AudioScene::default();
    let cue = scene.add(Kernel::x().periodic_x(0.375), None);
    let mut target = scene.prepare(8.try_into().unwrap());
    cue.play().unwrap();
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
    let cue = scene.add(ramp, None);
    let mut target = scene.prepare(RATE.try_into().unwrap());
    cue.play().unwrap();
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
    let cue = scene.add(Kernel::x(), Duration::from_millis(501));
    let mut target = scene.prepare(8.try_into().unwrap());
    cue.play().unwrap();
    drop(cue);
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
    let cue = scene.add(Kernel::x(), Duration::from_secs(2));
    let mut target = scene.prepare(512.try_into().unwrap());
    let mut block = [1.; 513];
    target.render(&mut block);
    assert_eq!(block, [0.; 513]);
    cue.play().unwrap();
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
    let cue = scene.add(Kernel::x(), Duration::from_secs(2));
    let mut target = scene.prepare(4.try_into().unwrap());
    cue.play().unwrap();
    target.render(&mut [0.; 5]);
    target.render(&mut [0.; 1]);
}

#[test]
fn mixes_and_restarts_at_block_boundaries_in_stereo() {
    let mut scene = AudioScene::default();
    let a = scene.add(Kernel::constant(0.75), Duration::from_secs(1));
    let b = scene.add(Kernel::constant(0.5), Duration::from_secs(1));
    let mut target = scene.prepare(2.try_into().unwrap());
    a.play().unwrap();
    b.play().unwrap();
    let mut frame = [0.; 2];
    target.render_frames(&mut frame, 2, |v| v);
    assert_eq!(frame, [1., 1.]);
    b.play().unwrap();
    let mut output = [0.; 6];
    target.render_frames(&mut output, 2, |v| v);
    assert_eq!(output, [1., 1., 0.5, 0.5, 0., 0.]);
    drop(target);
    assert!(b.play().is_err());
}

#[test]
fn queue_overflow_is_reported() {
    let mut scene = AudioScene::default();
    let cue = scene.add(Kernel::constant(0.), Duration::from_secs(1));
    for _ in 0..PENDING_STARTS {
        cue.play().unwrap();
    }
    assert!(cue.play().is_err());
}

#[test]
fn linked_cycle_uses_the_native_device_period() {
    for rate in [44_100u32, 48_000] {
        let rate = rate.try_into().unwrap();
        let field = Kernel::x().periodic_x(16.);
        let (_, native) = pixelflow_core::Lattice::sample_x(&field, rate);
        assert_eq!(
            Some(super::cycle::samples(field.x_period().unwrap(), rate)),
            native
        );
    }
}

#[test]
#[should_panic(expected = "cannot wrap exactly")]
fn linked_cycle_rejects_a_fractional_sample() {
    super::cycle::samples(0.375, 44_100.try_into().unwrap());
}

#[test]
#[should_panic(expected = "cannot wrap exactly")]
fn linked_cycle_rejects_inexact_float_indices() {
    super::cycle::samples(512., 48_000.try_into().unwrap());
}

#[test]
fn unlimited_export_requires_a_proven_cycle() {
    let err = crate::platform::export::cue(&std::env::temp_dir(), "unwrapped", &Kernel::x(), None)
        .unwrap_err();
    assert!(err.to_string().contains("proven X period"));
}
