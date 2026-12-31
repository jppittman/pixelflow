//! Decode a collapsed batch, then interpret occurrences with a pure state step.
use super::{
    Id, Surface,
    fields::{self, Reply},
};
use pixelflow_core::lattice::manifold::archive::{Archive, Loader};
use pixelflow_core::{
    DiscreteArgument, DiscreteParam, Lattice, RecordKernel, RecordManifold, UniformBlock,
};
use std::collections::BTreeMap;

/// A device's stable pointer or touch identity.
pub type Pointer = u64;

/// What a spatial sample offers before press history is considered.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hit {
    /// Leave the event available to the underlying application.
    Pass,
    /// Consume the event without requesting an action.
    Block,
    /// A button that can be pressed and released.
    Button(Id),
    /// The normalized value requested at this point on a control.
    Slider(Id, f32),
}

impl Hit {
    fn decode(tag: f32, id: f32, value: f32) -> Self {
        match (tag, id, value) {
            (fields::PASS, 0., 0.) => return Self::Pass,
            (fields::BLOCK, 0., 0.) => return Self::Block,
            _ => {}
        }
        let key = Id::new(id as u16);
        assert_eq!(id, key.scalar(), "invalid control identity");
        match (tag, value) {
            (fields::CHOOSE, 0.) => Self::Button(key),
            (fields::ADJUST, u) if (0.0..=1.0).contains(&u) => Self::Slider(key, u),
            _ => panic!("invalid menu answer ({tag}, {id}, {value})"),
        }
    }
    fn id(self) -> Option<Id> {
        match self {
            Self::Button(id) | Self::Slider(id, _) => Some(id),
            Self::Pass | Self::Block => None,
        }
    }
}

/// A reusable input projection compiled for a fixed number of pointers.
/// Supply each new batch in the coordinate system of the presented surface.
pub struct Picker {
    grid: Lattice,
    axes: [Option<DiscreteParam>; 2],
    program: RecordManifold<Reply>,
}

impl Surface {
    /// Compile once per active batch size. Skip empty batches.
    #[must_use]
    pub fn pointers(&self, count: usize) -> Picker {
        Picker::new(&self.reply, count)
    }

    /// Record the input projection beside an authored surface. The pointer
    /// coordinates and any open tables are supplied by the running application.
    ///
    /// # Panics
    /// Rejects an empty batch or an input projection that cannot compile.
    pub fn export_pointers(&self, count: usize, archive: &mut Archive) {
        drop(Picker::prepare(&self.reply, count, |grid, field| {
            field.export_line(grid, archive)
        }));
    }

    /// Bind a recorded projection to this surface's live input identities.
    ///
    /// # Panics
    /// Rejects a different batch size or a different hit expression.
    #[must_use]
    pub fn link_pointers(&self, count: usize, loader: &mut Loader<'_>) -> Picker {
        Picker::prepare(&self.reply, count, |grid, field| {
            field.link_line(grid, loader)
        })
    }

    /// Observe the value map of a captured slider, even outside its clip.
    /// Compile on capture and release the program on up or cancellation.
    #[must_use]
    pub fn captured(&self, id: Id, count: usize) -> Picker {
        let drag = self
            .controls
            .iter()
            .find(|c| c.id == id)
            .and_then(|c| c.drag.as_ref())
            .expect("capture needs a slider in the presented menu");
        Picker::new(drag, count)
    }
}

impl Picker {
    fn new(field: &RecordKernel<Reply>, count: usize) -> Self {
        crate::render::scene::check_source("a pointer projection");
        Self::prepare(field, count, |grid, reply| grid.compile(reply))
    }

    fn prepare(
        field: &RecordKernel<Reply>,
        count: usize,
        prepare: impl FnOnce(&Lattice, &RecordKernel<Reply>) -> RecordManifold<Reply>,
    ) -> Self {
        assert!(count > 0, "empty pointer batch");
        let grid = Lattice::index(count);
        let axes = [
            DiscreteParam::new(grid.extent),
            DiscreteParam::new(grid.extent),
        ];
        let program = prepare(&grid, &field.at(axes[0].nearest(), axes[1].nearest()));
        Self {
            grid,
            axes: axes.map(|axis| program.requires(axis).then_some(axis)),
            program,
        }
    }

    /// Uniforms live in the input projection. Rebind animated geometry from
    /// the same model snapshot as the presented color program.
    #[must_use]
    pub fn block(&self) -> UniformBlock {
        self.program.block()
    }

    /// Use a block prepared by this picker.
    pub fn bind(&mut self, block: &UniformBlock) {
        self.program = self.program.with_uniforms(block);
    }

    /// Does the input projection read this open scene table?
    #[must_use]
    pub fn requires(&self, table: DiscreteParam) -> bool {
        self.program.requires(table)
    }

    /// Collapse the reply columns in input order.
    #[must_use]
    pub fn sample(&self, points: &[[f32; 2]]) -> Vec<Hit> {
        self.sample_with_inputs(points, &[])
    }

    /// Supply the same open scene tables as the presented frame for
    /// masks and coordinate maps. Include each required table exactly once.
    #[must_use]
    pub fn sample_with_inputs(&self, points: &[[f32; 2]], tables: &[DiscreteArgument]) -> Vec<Hit> {
        assert_eq!(points.len(), self.grid.len(), "wrong pointer batch length");
        assert!(
            points.iter().flatten().all(|v| v.is_finite()),
            "nonfinite pointer position"
        );
        let inputs = self
            .axes
            .iter()
            .enumerate()
            .filter_map(|(i, axis)| {
                let param = (*axis)?;
                let values = points.iter().map(|p| p[i]).collect::<Vec<_>>();
                Some(param.snapshot(values.into()))
            })
            .chain(tables.iter().cloned())
            .collect::<Vec<_>>();
        let table = self.grid.collapse(&self.program.with_inputs(&inputs));
        let tags = table.project(Reply::TAG);
        let ids = table.project(Reply::ID);
        let values = table.project(Reply::VALUE);
        (0..points.len())
            .map(|i| Hit::decode(tags.buffer()[i], ids.buffer()[i], values.buffer()[i]))
            .collect()
    }
}

/// One semantic request. Applications decide what an identity means.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action {
    /// Commit a discrete choice.
    Activate(Id),
    /// Set a continuous value in [0, 1].
    Set(Id, f32),
    /// Change a focused value by one application-defined step.
    Nudge(Id, Direction),
    /// Dismiss the current menu.
    Cancel,
}

/// Direction for focus travel or a discrete adjustment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Forward,
    Backward,
}

/// Keyboard, gamepad or accessible navigation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    Focus(Direction),
    Adjust(Direction),
    Submit,
    Cancel,
    Shortcut(char),
}

/// Pointer occurrence. A cancelled contact needs no spatial observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Down,
    Move,
    Up,
}

/// A time-ordered occurrence. Supply a captured slider's answer on move
/// and up. Buttons use the ordinary visible hit on release.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Input {
    Pointer(Pointer, Phase, Hit),
    Cancel(Pointer),
    Key(Key),
    Blur,
}

/// Interaction history owned by the application. Replace it on a modal
/// scope change so presses cannot cross screens.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct State {
    focus: Option<Id>,
    pressed: BTreeMap<Pointer, Hit>,
    hover: BTreeMap<Pointer, Id>,
}

impl State {
    /// Current keyboard target.
    #[must_use]
    pub fn focus(&self) -> Option<Id> {
        self.focus
    }
    /// Is any live pointer over this control? Up and Cancel both end hover.
    /// A mouse move can resume it even when no buttons are pressed.
    #[must_use]
    pub fn hovered(&self, id: Id) -> bool {
        self.hover.values().any(|&key| key == id)
    }
    /// Is any pointer holding this control?
    #[must_use]
    pub fn pressed(&self, id: Id) -> bool {
        self.pressed.values().any(|h| h.id() == Some(id))
    }
    /// Select a slider's unbounded field for the next observation.
    #[must_use]
    pub fn capture(&self, pointer: Pointer) -> Option<Id> {
        match self.pressed.get(&pointer) {
            Some(Hit::Slider(id, _)) => Some(*id),
            _ => None,
        }
    }

    /// Consume this snapshot and return the next one with any request.
    /// A release activates only the same button. Different fingers have
    /// independent presses and captures. Send `Blur` on a change of scope.
    /// A hit must come from the presented menu or a live capture.
    #[must_use]
    pub fn step(mut self, menu: &Surface, event: Input) -> (Self, Option<Action>) {
        let action = match event {
            Input::Blur => return (Self::default(), None),
            Input::Cancel(pointer) => {
                self.pressed.remove(&pointer);
                self.hover.remove(&pointer);
                None
            }
            Input::Key(key) => self.key(menu, key),
            Input::Pointer(pointer, phase, hit) => {
                if let Some(id) = hit.id() {
                    let control = menu
                        .controls
                        .iter()
                        .find(|c| c.id == id)
                        .expect("pointer answer outside the current menu");
                    assert_eq!(
                        control.drag.is_some(),
                        matches!(hit, Hit::Slider(_, _)),
                        "pointer answer changed control type"
                    );
                    if let Hit::Slider(_, u) = hit {
                        assert!((0.0..=1.0).contains(&u), "invalid slider value");
                    }
                }
                self.pointer(pointer, phase, hit)
            }
        };
        (self, action)
    }

    fn pointer(&mut self, pointer: Pointer, phase: Phase, hit: Hit) -> Option<Action> {
        self.hover.remove(&pointer);
        if phase != Phase::Up
            && let Some(id) = hit.id()
        {
            self.hover.insert(pointer, id);
        }
        if phase == Phase::Down {
            assert!(
                !self.pressed.contains_key(&pointer),
                "duplicate pointer down"
            );
            self.focus = hit.id();
            self.pressed.insert(pointer, hit);
            return match hit {
                Hit::Slider(id, u) => Some(Action::Set(id, u)),
                _ => None,
            };
        }
        let pressed = self.pressed.get(&pointer).copied()?;
        if phase == Phase::Up {
            self.pressed.remove(&pointer);
        }
        match (pressed, hit) {
            (Hit::Button(id), Hit::Button(over)) if id == over && phase == Phase::Up => {
                Some(Action::Activate(id))
            }
            (Hit::Slider(id, _), Hit::Slider(over, u)) if id == over => Some(Action::Set(id, u)),
            (Hit::Slider(id, _), _) => panic!("expected a captured sample for {id:?}"),
            _ => None,
        }
    }

    fn key(&mut self, menu: &Surface, key: Key) -> Option<Action> {
        let controls = &menu.controls;
        let index = controls.iter().position(|c| Some(c.id) == self.focus);
        match key {
            Key::Cancel => Some(Action::Cancel),
            Key::Shortcut(k) => {
                let control = controls.iter().find(|c| c.shortcuts.contains(&k))?;
                self.focus = Some(control.id);
                Some(Action::Activate(control.id))
            }
            Key::Focus(direction) => {
                let n = controls.len();
                if n == 0 {
                    self.focus = None;
                    return None;
                }
                let next = match direction {
                    Direction::Forward => index.map_or(0, |i| (i + 1) % n),
                    Direction::Backward => index.map_or(n - 1, |i| (i + n - 1) % n),
                };
                self.focus = Some(controls[next].id);
                None
            }
            Key::Submit => {
                let control = &controls[index?];
                control
                    .drag
                    .is_none()
                    .then_some(Action::Activate(control.id))
            }
            Key::Adjust(direction) => {
                let control = &controls[index?];
                control
                    .drag
                    .as_ref()
                    .map(|_| Action::Nudge(control.id, direction))
            }
        }
    }
}
