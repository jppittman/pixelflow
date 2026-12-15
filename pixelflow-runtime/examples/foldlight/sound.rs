//! A short springy takeoff with a puff of air at the front.
use pixelflow_compiler::kernel;
use pixelflow_runtime::audio::{AudioScene, Cue};
use std::time::Duration;

const TAKEOFF: Duration = Duration::from_millis(160);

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

pub fn jump(scene: &mut AudioScene) -> Cue {
    scene.add(takeoff(TAKEOFF.as_secs_f32()), TAKEOFF)
}

#[test]
fn only_accepted_hops_emit_a_complete_jump() {
    use super::{KeySymbol, Simulation};

    for rate in [44_100u32, 48_000] {
        let mut scene = AudioScene::default();
        let mut sim = Simulation::new(Some(jump(&mut scene)));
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
