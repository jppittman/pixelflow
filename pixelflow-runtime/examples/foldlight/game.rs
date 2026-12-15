//! One-way platforms in a vertically sheared world. Screen Y grows down.

pub fn reference(room: usize) -> [f32; PARAMETERS] {
    let mut g = Game::new(room);
    if room > 0 {
        g.bend = Bend::Up;
        g.hop(1);
        for _ in 0..23 {
            g.step();
        }
    }
    values(
        &g,
        Lighting {
            environment: room != 1,
            occlusion: room != 2,
        },
    )
}

pub const PARAMETERS: usize = 11;

#[derive(Clone, Copy)]
pub struct Lighting {
    pub environment: bool,
    pub occlusion: bool,
}
pub const LIT: Lighting = Lighting {
    environment: true,
    occlusion: true,
};

pub fn values(g: &Game, lighting: Lighting) -> [f32; PARAMETERS] {
    let room = g.room as f32;
    let menu = if g.won() { 3. } else { room };
    [
        g.x,
        g.feet,
        g.offset,
        room,
        menu,
        g.facing,
        g.time * 2.,
        g.anchor as f32,
        match g.trace_hint() {
            Trace::Hidden => -1.,
            Trace::Reachable => 0.,
            Trace::Miss => 1.,
        },
        f32::from(lighting.environment),
        f32::from(lighting.occlusion),
    ]
}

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

    pub fn moving(&self) -> bool {
        match self.motion {
            Motion::Won => false,
            Motion::Rest => self.offset != self.bend.offset(),
            Motion::Jump { .. } | Motion::Gateway(_) => true,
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
