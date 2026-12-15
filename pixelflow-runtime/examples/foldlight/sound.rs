//! A live takeoff effect and a periodic music field.
use pixelflow_compiler::kernel;
use pixelflow_runtime::audio::{AudioScene, Cue};
use std::time::Duration;

pub(super) const TAKEOFF: std::ops::RangeTo<Duration> = ..Duration::from_millis(160);

pub(super) fn jump_field() -> pixelflow_core::Kernel {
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

pub fn jump(scene: &mut AudioScene) -> Cue {
    scene.add(jump_field(), TAKEOFF)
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

fn phrase(notes: &[(u8, u8)]) -> pixelflow_core::Kernel {
    use pixelflow_core::Kernel;
    let k = Kernel::constant;
    let mut field = k(0.);
    let mut end = 4.;
    for &(pitch, ticks) in notes.iter().rev() {
        let duration = f32::from(ticks) * 0.25;
        let start = end - duration;
        let hz = 440. * 2f32.powf((f32::from(pitch) - 69.) / 12.);
        let t = Kernel::x().sub(&k(start));
        let note = chime().at(t.mul(&k(std::f32::consts::TAU * hz)), t.div(&k(duration)));
        field = Kernel::x().lt(&k(end)).select(note, field);
        end = start;
    }
    assert_eq!(end, 0., "phrase must fill four seconds");
    field
}

pub(super) fn tune() -> pixelflow_core::Kernel {
    use pixelflow_core::Kernel;
    let x = Kernel::x();
    let a = phrase(A).periodic_x(4.);
    let b = phrase(B).periodic_x(4.);
    let reprise = x.lt(&Kernel::constant(12.)).select(b, a.clone());
    let tune = x.lt(&Kernel::constant(8.)).select(a, reprise);
    tune.periodic_x(16.)
}

pub fn music(scene: &mut AudioScene) -> Cue {
    scene.add(tune(), ..)
}

#[test]
fn music_wraps_across_device_blocks_and_mixes_with_jump() {
    let mut scene = AudioScene::default();
    let tune = music(&mut scene);
    let hop = jump(&mut scene);
    tune.play().unwrap();
    let mut target = scene.prepare(44100.try_into().unwrap());
    let mut samples = vec![0.; 16 * 44100 + 8192];
    for part in samples.chunks_mut(127) {
        target.render(part);
    }
    let (cycle, next) = samples.split_at(16 * 44100);
    assert_eq!(&cycle[..next.len()], next);
    assert!(cycle.iter().any(|s| s.abs() > 0.05));
    assert!(cycle.iter().all(|s| s.abs() < 0.13));
    hop.play().unwrap();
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
