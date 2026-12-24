//! One application transducer for native and web.
use super::game::{Bend, Game, LIT, Lighting, STEP};
use actor_scheduler::{HandlerError, mealy::Transducer};
use pixelflow_runtime::api::public::{EngineEvent, EngineEventData, EngineEventManagement};
use pixelflow_runtime::audio::{AudioScene, Sound, Track};
use pixelflow_runtime::display::messages::Generation;
use pixelflow_runtime::input::KeySymbol;
use std::time::Instant;

pub struct Audio {
    effects: Track,
    jump: Sound,
    music: Track,
    theme: Sound,
    muted: bool,
}

impl Audio {
    pub(super) fn new(
        scene: &mut AudioScene,
        jump: Sound,
        theme: Sound,
    ) -> Result<Self, HandlerError> {
        let music = scene.track();
        music.play(theme)?;
        Ok(Self {
            effects: scene.track(),
            jump,
            music,
            theme,
            muted: false,
        })
    }

    fn toggle_music(&mut self) -> Result<(), HandlerError> {
        if self.muted {
            self.music.play(self.theme)?;
        } else {
            self.music.stop()?;
        }
        self.muted = !self.muted;
        Ok(())
    }
}

pub(super) struct Snapshot {
    pub(super) extent: [u32; 2],
    pub(super) values: [f32; super::game::PARAMETERS],
}

pub(super) struct Simulation {
    audio: Option<Audio>,
    game: Game,
    lighting: Lighting,
    last: Option<Instant>,
    pending: f32,
    previous: Option<(Generation, [f32; super::game::PARAMETERS])>,
}

impl Simulation {
    pub(super) fn new(audio: Option<Audio>) -> Self {
        Self {
            audio,
            game: Game::new(0),
            lighting: LIT,
            last: None,
            pending: 0.,
            previous: None,
        }
    }

    pub(super) fn key(&mut self, key: KeySymbol) -> Result<(), HandlerError> {
        let g = &mut self.game;
        match key {
            KeySymbol::Char('m' | 'M') => {
                if let Some(audio) = &mut self.audio {
                    audio.toggle_music()?;
                }
            }
            KeySymbol::Char('l' | 'L') => self.lighting.environment = !self.lighting.environment,
            KeySymbol::Char('o' | 'O') => self.lighting.occlusion = !self.lighting.occlusion,
            KeySymbol::Left | KeySymbol::Char('a' | 'A') => return self.hop(-1),
            KeySymbol::Right | KeySymbol::Char('d' | 'D') => return self.hop(1),
            KeySymbol::Up | KeySymbol::Char('w' | 'W') => g.bend = Bend::Up,
            KeySymbol::Down | KeySymbol::Char('s' | 'S') => g.bend = Bend::Down,
            KeySymbol::Char(' ' | 'f' | 'F') => g.bend = Bend::Flat,
            KeySymbol::Char('r' | 'R') => *g = Game::new(if g.won() { 0 } else { g.room }),
            _ => {}
        }
        Ok(())
    }
    fn hop(&mut self, direction: isize) -> Result<(), HandlerError> {
        if !self.game.hop(direction) {
            return Ok(());
        }
        if let Some(audio) = &self.audio {
            audio.effects.play(audio.jump)?;
        }
        Ok(())
    }
    fn advance(&mut self, time: Instant) {
        if let Some(last) = self.last.replace(time) {
            self.pending += time.saturating_duration_since(last).as_secs_f32().min(0.1);
        }
        while self.pending >= STEP && self.game.moving() {
            self.game.step();
            self.pending -= STEP;
        }
    }
}

impl Transducer for Simulation {
    type Input = EngineEvent;
    type Output = Option<Snapshot>;
    fn step(&mut self, event: Self::Input) -> Result<Self::Output, HandlerError> {
        match event {
            EngineEvent::Management(EngineEventManagement::KeyDown { key, .. }) => self.key(key)?,
            EngineEvent::Data(EngineEventData::RequestFrame {
                timestamp, target, ..
            }) => {
                if self.game.moving() {
                    self.advance(timestamp);
                }
                if !self.game.moving() {
                    self.last = None;
                    self.pending = 0.;
                }
                let values = super::game::values(&self.game, self.lighting);
                let frame = (target.generation, values);
                if self.previous.replace(frame) == Some(frame) && !self.game.moving() {
                    return Ok(None);
                }
                let surface = target.surface;
                return Ok(Some(Snapshot {
                    extent: [surface.frame_width, surface.frame_height],
                    values,
                }));
            }
            _ => {}
        }
        Ok(None)
    }
}
