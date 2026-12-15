use super::super::game::*;
fn wait(g: &mut Game, n: usize) {
    for _ in 0..n {
        g.step();
    }
}

#[test]
fn shader_and_collision_agree_at_the_feet() {
    let field = pixelflow_core::Lattice::frame(1, 1)
        .compile(&super::super::art::wave(&pixelflow_core::Kernel::x()))
        .bind(&[]);
    for i in 0..COUNT {
        for dx in -12..=12 {
            let sign = field.eval_at((center(i) + dx) as f32, 0.);
            assert_eq!(sign, if i.is_multiple_of(2) { 1. } else { -1. });
        }
    }
}

#[test]
fn misses_return_to_checkpoint_and_jumps_can_reverse() {
    let mut g = Game::new(0);
    g.hop(1);
    wait(&mut g, 160);
    assert_eq!(g.anchor, 1);
    g.hop(1);
    wait(&mut g, 160);
    assert_eq!(g.anchor, 1);
    g.hop(-1);
    wait(&mut g, 160);
    assert_eq!(g.anchor, 0);
}

#[test]
fn bending_in_flight_moves_the_target_without_dragging_the_cat() {
    let mut g = Game::new(0);
    g.hop(1);
    wait(&mut g, 100);
    g.hop(1);
    g.bend = Bend::Down;
    wait(&mut g, 38);
    assert!((g.feet - 131.).abs() < 0.1);
    wait(&mut g, 100);
    assert_eq!(g.anchor, 2);
}

#[test]
fn all_rooms_are_traversable() {
    let mut g = Game::new(0);
    for room in 0..ROOMS.len() {
        for i in 0..COUNT - 1 {
            assert_eq!((g.room, g.anchor), (room, i));
            g.bend = if i % 2 == 0 { Bend::Up } else { Bend::Down };
            wait(&mut g, 50);
            g.hop(1);
            wait(&mut g, 195);
        }
    }
    assert!(g.won());
}
