//! One-way platforms in a vertically sheared world. Screen Y grows down.
use pixelflow_core::Kernel;

pub const WIDTH: usize = 480;
pub const HEIGHT: usize = 270;
pub const COUNT: usize = 7;
pub const FIRST: i32 = 48;
pub const GAP: i32 = 64;
pub const LIFT: f32 = 23.;
pub const ROOMS: [[i32; COUNT]; 3] = [
    [178, 166, 113, 148, 93, 145, 119],
    [187, 131, 86, 161, 103, 159, 104],
    [177, 116, 168, 110, 162, 107, 65],
];
const APEX: f32 = 0.32;
const RISE: f32 = 35.;
pub const STEP: f32 = 1. / 120.;

pub fn center(i: usize) -> i32 {
    FIRST + GAP * i as i32
}

// A saturated cosine has flat feet at every island. At x = FIRST + n*GAP
// the sign is exactly (-1)^n. The renderer pulls back by this displacement.
pub fn wave(x: &Kernel) -> Kernel {
    pixelflow_compiler::kernel!(
        |first: f32, frequency: f32| (((X - first) * frequency).cos() * 1.5).clamp(-1.0, 1.0)
    )(FIRST as f32, std::f32::consts::PI / GAP as f32)
    .at(x, Kernel::y())
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Bend {
    Up,
    Flat,
    Down,
}

impl Bend {
    pub fn offset(self) -> f32 {
        match self {
            Self::Up => -LIFT,
            Self::Flat => 0.,
            Self::Down => LIFT,
        }
    }
}

#[derive(Clone, Copy)]
enum Motion {
    Rest,
    Jump {
        target: usize,
        takeoff: f32,
        elapsed: f32,
    },
    Gateway(f32),
    Won,
}

/// Horizontal movement stops over the next foothold. Vertical motion
/// remains ballistic until a descending crossing of the moving surface.
pub fn flight(phase: f32) -> (f32, f32) {
    let u = phase.min(1.);
    (
        GAP as f32 * u * (1.2 - 0.2 * u),
        RISE * phase * (phase - 2.),
    )
}

#[derive(Clone, Copy)]
pub enum Trace {
    Hidden,
    Reachable,
    Miss,
}

#[derive(Clone)]
pub struct Game {
    pub room: usize,
    pub anchor: usize,
    pub x: f32,
    pub feet: f32,
    pub bend: Bend,
    pub offset: f32,
    pub time: f32,
    pub facing: f32,
    motion: Motion,
}

impl Game {
    pub fn new(room: usize) -> Self {
        Self {
            room,
            anchor: 0,
            x: center(0) as f32,
            feet: ROOMS[room][0] as f32,
            bend: Bend::Flat,
            offset: 0.,
            time: 0.,
            facing: 1.,
            motion: Motion::Rest,
        }
    }

    pub fn won(&self) -> bool {
        matches!(self.motion, Motion::Won)
    }

    fn top(&self, i: usize) -> f32 {
        self.top_at(i, self.offset)
    }

    fn top_at(&self, i: usize, offset: f32) -> f32 {
        let sign = if i.is_multiple_of(2) { 1. } else { -1. };
        ROOMS[self.room][i] as f32 + sign * offset
    }

    pub fn trace_hint(&self) -> Trace {
        if !matches!(self.motion, Motion::Rest) {
            return Trace::Hidden;
        }
        if self.top(self.anchor + 1) < self.feet - RISE {
            Trace::Miss
        } else {
            Trace::Reachable
        }
    }

    /// True exactly when the cat leaves its platform.
    pub fn hop(&mut self, direction: isize) -> bool {
        if !matches!(self.motion, Motion::Rest) {
            return false;
        }
        let Some(target) = self
            .anchor
            .checked_add_signed(direction)
            .filter(|&i| i < COUNT)
        else {
            return false;
        };
        self.facing = direction as f32;
        self.motion = Motion::Jump {
            target,
            takeoff: self.feet,
            elapsed: 0.,
        };
        true
    }

    pub fn step(&mut self) {
        self.time += STEP;
        let previous_offset = self.offset;
        match self.motion {
            Motion::Won => return,
            Motion::Gateway(left) if left <= STEP => {
                if self.room + 1 == ROOMS.len() {
                    self.motion = Motion::Won;
                } else {
                    *self = Self::new(self.room + 1);
                }
                return;
            }
            Motion::Gateway(left) => {
                self.motion = Motion::Gateway(left - STEP);
                return;
            }
            Motion::Jump { .. } | Motion::Rest => {}
        };
        let speed = STEP * 140.;
        self.offset += (self.bend.offset() - self.offset).clamp(-speed, speed);
        let Motion::Jump {
            target,
            takeoff,
            elapsed,
        } = self.motion
        else {
            self.feet = self.top(self.anchor);
            return;
        };
        let t = elapsed + STEP;
        let phase = t / APEX;
        let old = self.feet;
        let (dx, dy) = flight(phase);
        self.feet = takeoff + dy;
        self.x = center(self.anchor) as f32 + self.facing * dx;
        let top = self.top(target);
        let previous_top = self.top_at(target, previous_offset);
        if phase >= 1. && old <= previous_top && self.feet >= top {
            self.anchor = target;
            self.feet = top;
            self.motion = if target == COUNT - 1 {
                Motion::Gateway(0.6)
            } else {
                Motion::Rest
            };
            return;
        }
        if self.feet > HEIGHT as f32 + 24. {
            self.x = center(self.anchor) as f32;
            self.feet = self.top(self.anchor);
            self.motion = Motion::Rest;
            return;
        }
        self.motion = Motion::Jump {
            target,
            takeoff,
            elapsed: t,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn wait(g: &mut Game, n: usize) {
        for _ in 0..n {
            g.step();
        }
    }

    #[test]
    fn shader_and_collision_agree_at_the_feet() {
        let field = pixelflow_core::Lattice::frame(1, 1)
            .compile(&wave(&Kernel::x()))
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
}
