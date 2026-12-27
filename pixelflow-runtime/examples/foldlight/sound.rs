//! A live takeoff effect and a periodic music field.
use pixelflow_compiler::kernel;
use pixelflow_core::Kernel;
use pixelflow_runtime::audio::AudioScene;
use std::time::Duration;

pub(super) const TAKEOFF: std::ops::RangeTo<Duration> = ..Duration::from_millis(160);

pub(super) fn jump_field() -> Kernel {
    takeoff(TAKEOFF.end.as_secs_f32())
}

kernel! {
    pub fn takeoff(seconds: f32) -> f32 {
        let u = X / seconds;
        let attack = (u * 32.0).min(1.0);
        let tail = 1.0 - u;
        let lift = (u * (185.0 + u * (460.0 - 155.0 * u))).sin();
        let puff = (u * 690.0 + (u * 924.0).sin() * 2.5).sin();
        attack * tail * tail * (0.32 * lift + 0.12 * (1.0 - 8.0 * u).max(0.0) * puff)
    }
}

pub fn windows(
    scene: &mut AudioScene,
) -> Result<super::simulation::Audio, actor_scheduler::HandlerError> {
    let jump = scene.bind(jump_field(), TAKEOFF);
    let music = scene.bind(tune(), ..);
    super::simulation::Audio::new(scene, jump, music)
}

// Traditional "Au clair de la lune", melody as published in Widor's
// Vieilles chansons et rondes pour les petits enfants (1883). AABA, in C.
// Each pair is (MIDI pitch, length in quarter-second ticks).
const A: &[(u8, u8)] = &[
    (60, 1),
    (60, 1),
    (60, 1),
    (62, 1),
    (64, 2),
    (62, 2),
    (60, 1),
    (64, 1),
    (62, 1),
    (62, 1),
    (60, 4),
];
const B: &[(u8, u8)] = &[
    (62, 1),
    (62, 1),
    (62, 1),
    (62, 1),
    (57, 2),
    (57, 2),
    (62, 1),
    (60, 1),
    (59, 1),
    (57, 1),
    (55, 4),
];

kernel! {
    pub fn chime() -> f32 {
        let attack = (Y * 48.0).min(1.0);
        let release = ((1.0 - Y) * 9.0).min(1.0);
        let tone = X.sin() + 0.17 * (3.0 * X).sin() + 0.07 * (5.0 * X).sin();
        0.095 * attack * release * (1.0 - 0.72 * Y) * tone
    }
}

// Return the start and field for a nonempty span ending at `end`.
// Build right first to keep the original right-to-left f32 clock.
fn span(notes: &[(u8, u8)], end: f32) -> (f32, Kernel) {
    assert!(!notes.is_empty(), "empty note span");
    let k = Kernel::constant;
    if let &[(pitch, ticks)] = notes {
        let duration = f32::from(ticks) * 0.25;
        let start = end - duration;
        let hz = 440. * 2f32.powf((f32::from(pitch) - 69.) / 12.);
        let t = Kernel::x().sub(&k(start));
        let note = chime().at(t.mul(&k(std::f32::consts::TAU * hz)), t.div(&k(duration)));
        return (start, note);
    }
    let (left, right) = notes.split_at(notes.len() / 2);
    let (seam, later) = span(right, end);
    let (start, earlier) = span(left, seam);
    (start, Kernel::x().lt(&k(seam)).select(earlier, later))
}

fn phrase(notes: &[(u8, u8)]) -> Kernel {
    let (start, field) = span(notes, 4.);
    assert_eq!(start, 0., "phrase must fill four seconds");
    Kernel::x()
        .lt(&Kernel::constant(4.))
        .select(field, Kernel::constant(0.))
}

pub(super) fn tune() -> Kernel {
    let x = Kernel::x();
    let a = phrase(A).periodic_x(4.);
    let b = phrase(B).periodic_x(4.);
    let reprise = x.lt(&Kernel::constant(12.)).select(b, a.clone());
    let tune = x.lt(&Kernel::constant(8.)).select(a, reprise);
    tune.periodic_x(16.)
}

#[test]
fn music_wraps_across_device_blocks_and_mixes_with_jump() {
    let mut scene = AudioScene::default();
    let music = scene.window();
    let theme = scene.bind(tune(), ..);
    music.present(theme).unwrap();
    let effects = scene.window();
    let hop = scene.bind(jump_field(), TAKEOFF);
    let mut target = scene.prepare(44100.try_into().unwrap());
    let mut samples = vec![0.; 16 * 44100 + 8192];
    for part in samples.chunks_mut(127) {
        target.render(part);
    }
    let (cycle, next) = samples.split_at(16 * 44100);
    assert_eq!(&cycle[..next.len()], next);
    assert!(cycle.iter().any(|s| s.abs() > 0.05));
    assert!(cycle.iter().all(|s| s.abs() < 0.13));
    effects.present(hop).unwrap();
    let mut mixed = [0.; 4096];
    target.render(&mut mixed);
    assert!(mixed.iter().any(|s| s.abs() > 0.2));
}

#[test]
fn only_accepted_hops_emit_a_complete_jump() {
    use super::{native::KeySymbol, simulation::Simulation};

    for rate in [44_100u32, 48_000] {
        let mut scene = AudioScene::default();
        let mut sim = Simulation::new(Some(windows(&mut scene).unwrap()));
        sim.key(KeySymbol::Char('m')).unwrap();
        let mut target = scene.prepare(rate.try_into().unwrap());
        let mut silence = [1.; 128];
        sim.key(KeySymbol::Left).unwrap();
        target.render(&mut silence);
        assert_eq!(silence, [0.; 128]);
        sim.key(KeySymbol::Right).unwrap();
        let mut samples = vec![0.; rate as usize * 160 / 1000];
        target.render(&mut samples);
        assert_eq!(samples[0], 0.);
        assert!(samples.iter().any(|s| s.abs() > 0.2));
        assert!(samples.last().unwrap().abs() < 0.0001);
        sim.key(KeySymbol::Char('d')).unwrap();
        target.render(&mut silence);
        assert_eq!(silence, [0.; 128]);

        sim.key(KeySymbol::Char('r')).unwrap();
        sim.key(KeySymbol::Char('d')).unwrap();
        let mut split = vec![0.; samples.len() + 17];
        for part in split.chunks_mut(127) {
            target.render(part);
        }
        for (a, b) in samples.iter().zip(&split) {
            assert!((a - b).abs() < 1e-5, "block boundary changed {a} to {b}");
        }
        assert_eq!(&split[samples.len()..], &[0.; 17]);
    }
}

#[test]
fn balanced_phrases_match_linear_selection_through_the_silent_tail() {
    use pixelflow_core::Lattice;

    for notes in [A, B] {
        let mut end = 4.;
        let mut linear = Kernel::constant(0.);
        for note in notes.iter().rev() {
            let (start, field) = span(std::slice::from_ref(note), end);
            linear = Kernel::x().lt(&Kernel::constant(end)).select(field, linear);
            end = start;
        }
        // Sample both sides of every tick, including the end guard.
        let sample = |field: Kernel| {
            let seconds = Kernel::x().mul(&Kernel::constant(1. / 48000.));
            Lattice::index(4 * 48000 + 2).bake(&field.at(seconds, 0.))
        };
        let actual = sample(phrase(notes));
        let expected = sample(linear);
        // Balancing can reassociate the oscillator phase. Bound the peak
        // residual and check the block tolerance on every quarter-second
        // tick so a short note cannot be hidden by the rest of the phrase.
        let (actual, expected) = (actual.buffer(), expected.buffer());
        let end = 4 * 48000;
        assert_eq!(actual.len(), end + 2);
        assert_eq!(expected.len(), end + 2);
        for (i, (left, right)) in actual[..end]
            .chunks_exact(12000)
            .zip(expected[..end].chunks_exact(12000))
            .enumerate()
        {
            let mut energy = 0.0;
            for (&x, &y) in left.iter().zip(right) {
                let error = f64::from(x) - f64::from(y);
                assert!(error.abs() < 1e-4, "tick {i}: {x} versus {y}");
                energy += error * error;
            }
            let rms = (energy / 12000.).sqrt();
            assert!(rms < 1e-5, "tick {i}: RMS error {rms}");
        }
        assert_eq!(&actual[end..], &[0.; 2]);
        assert_eq!(&expected[end..], &[0.; 2]);
    }
}
