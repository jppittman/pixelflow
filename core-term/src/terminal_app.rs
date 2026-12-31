use crate::ansi::{AnsiCommand, AnsiSink};
use crate::color::Color;
use crate::config::{ColorScheme, Config};
use crate::glyph::Glyph;
use crate::io::Resize;
use crate::io::event_monitor_actor::{PtyWriterHandle, WriterControl};
use crate::messages::{TerminalAppHandle, TerminalData};
use crate::term::action::{Selection, SelectionReport};
use crate::term::{EmulatorAction, EmulatorInput, TerminalEmulator, UserInputAction};
use actor_scheduler::spsc::{SpscReceiver, spsc_channel};
use actor_scheduler::{
    Handler, HandlerError, MailboxBuilder, Message, RunQueue, SchedulerParams, Seat, Stateful,
    TrySendError,
};
use pixelflow_core::{CellGridMetrics, CellGridShape, GridCell};
use pixelflow_graphics::render::cell_grid::{CellGridTables, CellGridView};
use pixelflow_graphics::render::scene::{Scene, constant_platform_scene};
use pixelflow_runtime::display::messages::{FrameTarget, Generation};
use pixelflow_runtime::geometry::{LogicalPoint, LogicalSize, PhysicalSize};

mod effects;

use effects::{AppWiring, Effect, Effects};

/// Feeds a PTY batch to the emulator: text as runs, commands one at a time,
/// keeping every action the commands ask for so none is lost.
struct EmulatorSink<'a> {
    emulator: &'a mut TerminalEmulator,
    actions: &'a mut Vec<EmulatorAction>,
}

impl AnsiSink for EmulatorSink<'_> {
    fn text(&mut self, run: &str) {
        self.emulator.print_text(run);
    }

    fn command(&mut self, command: AnsiCommand) {
        if let Some(action) = self.emulator.interpret_input(EmulatorInput::Ansi(command)) {
            self.actions.push(action);
        }
    }
}

use pixelflow_graphics::fonts::GlyphAtlas;
use pixelflow_graphics::fonts::loader::{LoadedFont, MmapSource};
use pixelflow_runtime::api::private::EngineData;
use pixelflow_runtime::api::public::EngineHandle;
use pixelflow_runtime::api::public::{AppData, AppManagement};
use pixelflow_runtime::input::MouseButton;
use pixelflow_runtime::{EngineEvent, EngineEventControl, EngineEventData, EngineEventManagement};
use std::collections::VecDeque;
use std::sync::Arc;

/// Font filename (looked up in multiple locations)
const FONT_FILENAME: &str = "NotoSansMono-Regular.ttf";

/// Atlas slots before the first growth (ASCII plus headroom).
const ATLAS_CAPACITY: usize = 128;

/// Scrollback navigation scales wheel delta by this many lines per unit,
/// since a raw 1:1 mapping feels sluggish for keyboard-free scrolling.
const SCROLL_LINES_PER_UNIT: i32 = 3;

/// Find the font file, trying multiple locations:
/// 1. macOS app bundle Resources directory (for bundled app)
/// 2. Workspace-relative path (for cargo run from workspace root)
/// 3. Crate-relative path (for tests)
fn find_font_path() -> std::path::PathBuf {
    // Try bundle Resources directory first (macOS app bundle)
    if let Ok(exe_path) = std::env::current_exe() {
        // exe is at CoreTerm.app/Contents/MacOS/CoreTerm
        // Resources is at CoreTerm.app/Contents/Resources/
        let bundle_font = exe_path
            .parent()
            .and_then(|macos_dir| macos_dir.parent())
            .map(|contents_dir| contents_dir.join("Resources").join(FONT_FILENAME));

        if let Some(path) = bundle_font
            && path.exists()
        {
            log::info!("Using bundled font: {}", path.display());
            return path;
        }
    }

    let workspace_path =
        std::path::PathBuf::from(format!("pixelflow-graphics/assets/{}", FONT_FILENAME));
    if workspace_path.exists() {
        log::info!("Using workspace font: {}", workspace_path.display());
        return workspace_path;
    }

    let crate_path =
        std::path::PathBuf::from(format!("../pixelflow-graphics/assets/{}", FONT_FILENAME));
    if crate_path.exists() {
        log::info!("Using crate-relative font: {}", crate_path.display());
        return crate_path;
    }

    // Return workspace path and let MmapSource::open fail with a good error
    workspace_path
}

/// How many messages each producer can have waiting in the terminal's data lane.
const DATA_CAPACITY: usize = 128;

/// How many data messages the terminal takes before it looks for a key press again.
const DATA_BURST: usize = 10;

/// The terminal's rules, which no message changes. What a message does change
/// is the [`TerminalApp`] that comes with it.
struct TerminalActor {
    config: Config,
}

/// The state of the terminal: its screen, and what it needs to draw it.
pub struct TerminalApp {
    pub emulator: TerminalEmulator,
    /// The default colors, which blank cells and the border are drawn in.
    colors: ColorScheme,
    /// Memory-mapped font file.
    loaded_font: Arc<LoadedFont<MmapSource>>,
    /// The slot of each character in the coverage table the scene samples.
    atlas: GlyphAtlas,
    /// Monotonic counter incremented whenever `atlas` is rebuilt (font size or
    /// display density change). An atlas that grows keeps the coordinates of
    /// its slots, so growth does not bump this generation.
    atlas_generation: u64,
    /// Persistent packed cell buffer patched in place for dirty rows via
    /// copy-on-write (`Arc::make_mut`).
    cell_buffer: Option<CachedCellBuffer>,
    /// Reuses the grid program until a frame, grid or atlas extent changes.
    scene: CellGridView,
    /// The solid-background scene and the device-pixel frame it was compiled
    /// for. Only ever drawn before anything has been presented (see
    /// [`TerminalApp::build_scene`]); cached because a `Scene` is a compiled
    /// kernel and compiling one per frame request would be absurd for four
    /// constants.
    background: Option<(PhysicalSize, Scene)>,
    /// Whether any scene has been submitted yet. Synchronized output holds
    /// the last frame, which only exists once this is true; before that, the
    /// solid background is the only honest thing to show.
    has_presented: bool,
    /// What the current message has asked of the engine and the PTY writer.
    effects: Effects,
    /// Returns the word that held the last message's effects, emptied.
    emptied: SpscReceiver<Effects>,
    /// Currently pressed mouse button, tracked for motion reporting.
    /// Set on MouseClick, cleared on MouseRelease.
    pressed_mouse_button: Option<pixelflow_runtime::input::MouseButton>,
    /// Last character cell `(col, row)` reported via mouse tracking, used to
    /// deduplicate intra-cell motion events in DEC modes 1002 and 1003.
    last_mouse_cell: Option<(usize, usize)>,
    /// Actions a PTY batch asked for, performed once the batch is applied.
    /// Kept between batches so a steady stream of replies allocates nothing.
    pty_actions: Vec<EmulatorAction>,
    /// Selection reads asked of the engine and not yet answered, oldest
    /// first, with what each answer is for. The engine answers every read
    /// once, in order per selection.
    clipboard_reads: VecDeque<(Selection, ClipboardRead)>,
    /// Device pixels per point of the current display (backing scale).
    /// The scene stays in point space; this is only a density hint for the
    /// atlas so its tiles match the platform's sample lattice.
    density: f32,
    /// The actual render target in device pixels, separate from logical cell layout.
    frame_px: Option<PhysicalSize>,
    last_drawable: Generation,
}

/// Persistent packed cell buffer reused across incremental frames via
/// copy-on-write (`Arc::make_mut`). Valid while the grid dimensions and
/// atlas generation match. An atlas that grows keeps the origins of its
/// slots, so growth does not invalidate it.
struct CachedCellBuffer {
    cells: Arc<Vec<f32>>,
    cols: usize,
    rows: usize,
    atlas_generation: u64,
}

/// Per-frame context for packing terminal rows into grid cells
/// cell slots, holding precomputed default colors and atlas/font handles.
struct RowPacker<'a> {
    atlas: &'a mut GlyphAtlas,
    font: &'a pixelflow_graphics::fonts::Font<'a>,
    blank: (f32, f32),
    default_fg_rgb: [f32; 3],
    default_bg_rgb: [f32; 3],
}

impl RowPacker<'_> {
    fn cell(&mut self, glyph: &Glyph) -> GridCell {
        let color = |value: Color, default: [f32; 3]| {
            let [r, g, b] = if value == Color::Default {
                default
            } else {
                let (r, g, b, _) = value.to_f32_rgba();
                [r, g, b]
            };
            [r, g, b, 1.]
        };
        let (origin, fg, bg) = match glyph {
            Glyph::Single(cc) | Glyph::WidePrimary(cc) => {
                (self.atlas.uv(self.font, cc.c), cc.attr.fg, cc.attr.bg)
            }
            Glyph::WideSpacer => (self.blank, Color::Default, Color::Default),
        };
        GridCell {
            origin,
            foreground: color(fg, self.default_fg_rgb),
            background: color(bg, self.default_bg_rgb),
        }
    }
}

/// What a selection read is for.
enum ClipboardRead {
    /// Paste the content into the program.
    Paste,
    /// Answer the program's OSC 52 query with it.
    Report(SelectionReport),
}

/// Parameters for constructing a TerminalApp.
pub struct TerminalAppParams {
    /// Terminal emulator instance.
    pub emulator: TerminalEmulator,
    /// Handle to the PTY writer actor (Data = bytes, Control = resize).
    pub pty_writer: PtyWriterHandle,
    /// Application configuration.
    pub config: Config,
    /// Unregistered engine handle (app will call register()).
    pub unregistered_engine: pixelflow_runtime::UnregisteredEngineHandle,
    /// Window configuration for registration.
    pub window_config: pixelflow_runtime::WindowConfig,
}

impl TerminalApp {
    /// End a message: the state for the next one, and what this one asks for.
    fn finish(mut self: Box<Self>) -> (Box<Self>, Effects) {
        let empty = self.emptied.try_recv().unwrap_or_default();
        let effects = std::mem::replace(&mut self.effects, empty);
        (self, effects)
    }

    /// Send bytes to the shell via the PTY writer's data lane.
    fn write_pty(&mut self, bytes: Vec<u8>) {
        self.effects.push_back(Effect::Writer(Message::Data(bytes)));
    }

    /// Reports a mouse event to the program, in whatever encoding it asked for.
    ///
    /// Motion events (DEC modes 1002 and 1003) are only reported when the
    /// pointer moves to a different character cell, matching xterm behavior.
    fn report_mouse(&mut self, position: LogicalPoint, kind: crate::term::MouseEventKind) {
        let (col, row) = self.emulator.cell_at(position);
        if matches!(kind, crate::term::MouseEventKind::Motion(_))
            && self.last_mouse_cell == Some((col, row))
        {
            return;
        }
        let params = crate::term::MouseEncodingParams { col, row, kind };
        if let Some(bytes) = self.emulator.encode_mouse_event(params) {
            self.last_mouse_cell = Some((col, row));
            self.write_pty(bytes);
        }
    }

    /// Asks the engine for a selection's content, remembering what it is for.
    fn read_selection(&mut self, selection: Selection, purpose: ClipboardRead) {
        self.clipboard_reads.push_back((selection, purpose));
        self.request_engine(AppManagement::RequestPaste(selection));
    }

    /// Asks the engine for something the terminal cannot do itself.
    fn request_engine(&mut self, request: AppManagement) {
        self.effects
            .push_back(Effect::Engine(Message::Management(request)));
    }

    /// Shuts the application down: asks the engine to quit and the PTY writer to stop.
    fn request_quit(&mut self) {
        self.request_engine(AppManagement::Quit);
        self.close();
    }

    /// Stops the PTY writer. It owns the PTY, so that hangs up the child shell.
    fn close(&mut self) {
        self.effects.push_back(Effect::Writer(Message::Shutdown));
    }

    /// Resize the PTY via the writer's control lane (preempts queued writes).
    fn resize_pty(&mut self, cols: u16, rows: u16) {
        self.effects
            .push_back(Effect::Writer(Message::Control(WriterControl::Resize(
                Resize { cols, rows },
            ))));
    }

    /// Creates a headless `TerminalApp` for benchmarks in `core-term/benches/`.
    #[doc(hidden)]
    #[must_use]
    pub fn new_for_bench(
        emulator: TerminalEmulator,
        config: Config,
        font_path: std::path::PathBuf,
    ) -> Self {
        Self::new(emulator, &config, font_path)
    }

    fn new(emulator: TerminalEmulator, config: &Config, font_path: std::path::PathBuf) -> Self {
        let source = MmapSource::open(&font_path).unwrap_or_else(|e| {
            panic!("Failed to open font file at {}: {}", font_path.display(), e)
        });

        let loaded_font = Arc::new(LoadedFont::new(source).unwrap_or_else(|| {
            // `expect("Failed to parse font")` discarded the path and the
            // size — and cost a CI round-trip with a bespoke diagnostic
            // harness to learn that the "font" was a 131-byte Git LFS
            // pointer. The parse returns no error of its own, so what the
            // file actually IS is the only signal available; report it.
            let size = std::fs::metadata(&font_path).map(|m| m.len());
            let lfs_pointer = std::fs::read(&font_path)
                .is_ok_and(|b| b.starts_with(b"version https://git-lfs.github.com/spec/v1"));
            panic!(
                "Failed to parse font at {} ({}){}",
                font_path.display(),
                match size {
                    Ok(n) => format!("{n} bytes"),
                    Err(e) => format!("size unknown: {e}"),
                },
                if lfs_pointer {
                    " — this file is a Git LFS pointer, not a font. Run \
                     `git lfs pull` (or check out with LFS enabled)."
                } else {
                    ""
                }
            )
        }));

        // The terminal has no turn yet, so this thread can afford to compute the ASCII
        // tiles. Density 1.0 until the platform reports the real backing scale
        // via WindowCreated.
        let cell_height = config.appearance.cell_height_px as f32;
        let mut atlas = GlyphAtlas::new(cell_height, 1.0, ATLAS_CAPACITY);
        atlas.warm(&loaded_font.font(), ' '..='~');
        let (_unwired, emptied) = spsc_channel(1);

        Self {
            emulator,
            colors: config.colors.clone(),
            loaded_font,
            atlas,
            atlas_generation: 0,
            cell_buffer: None,
            scene: CellGridView::default(),
            background: None,
            has_presented: false,
            frame_px: None,
            last_drawable: Generation::NONE,
            effects: Effects::new(),
            emptied,
            pressed_mouse_button: None,
            last_mouse_cell: None,
            pty_actions: Vec::new(),
            clipboard_reads: VecDeque::new(),
            density: 1.0,
        }
    }

    /// Adopt a new display density (device pixels per point). The atlas
    /// rebuild and the scene-program recompile both happen lazily in
    /// `build_scene`, which sizes them from the snapshot's actual cell
    /// geometry.
    fn set_density(&mut self, scale: f64) {
        assert!(
            scale.is_finite() && scale > 0.0,
            "invalid display scale: {scale}"
        );
        self.density = scale as f32;
    }

    /// Start a new atlas when the old one's parameters no longer match the cell
    /// geometry the emulator is actually using — first frame after a density
    /// change, or a snapshot cell height that differs from the config the
    /// startup atlas was sized from. The atlas is bound to one (font, size,
    /// density); following the snapshot here is what keeps that binding
    /// honest. The frame that draws a tile computes it, so nothing is sampled
    /// here.
    fn ensure_atlas(&mut self, cell_height: f32) {
        if self.atlas.size_pt() == cell_height && self.atlas.density() == self.density {
            return;
        }
        self.atlas = GlyphAtlas::new(cell_height, self.density, ATLAS_CAPACITY);
        self.atlas_generation += 1;
    }

    /// No frame exists before the first window event or at zero extent.
    fn device_frame(&self) -> Option<PhysicalSize> {
        self.frame_px.filter(|s| !s.is_empty())
    }

    /// A solid `rgba` over the whole frame, compiled once per frame size.
    ///
    /// `None` when no window has been sized yet: there is nothing to present
    /// into.
    fn background_scene(&mut self, rgba: [f32; 4]) -> Option<Scene> {
        let frame = self.device_frame()?;
        let hit = self.background.as_ref().filter(|(at, _)| *at == frame);
        if hit.is_none() {
            self.background = Some((frame, constant_platform_scene(rgba, frame.as_array())));
        }
        self.background.as_ref().map(|(_, scene)| scene.clone())
    }

    /// Build the frame scene: the JIT cell-grid program over the glyph
    /// atlas and this snapshot's per-cell data.
    ///
    /// The per-frame work is filling one flat `f32` buffer (10 floats per
    /// cell); the compiled program is reused until an EXTENT changes — the
    /// grid's dimensions, the atlas's, or the window's. A change of *metric*
    /// (font size, display scale, tile size) rewrites the uniform block and
    /// keeps the program, so only a window resize or an atlas growth is a
    /// recompile — four channel kernels, sized independently of the grid.
    /// `None` means nothing has changed since the last frame. An engine that
    /// asked for one is answered with [`AppData::Skipped`] rather than a scene.
    pub fn build_scene(&mut self) -> Option<Scene> {
        self.scene_for(self.last_drawable)
    }

    fn scene_for(&mut self, generation: Generation) -> Option<Scene> {
        let (dbg_r, dbg_g, dbg_b, dbg_a) = self.colors.background.to_f32_rgba();

        // Get terminal snapshot
        let snapshot = match self.emulator.get_render_snapshot() {
            Some(s) => s,
            None => {
                // Synchronized output (DECSET 2026): the application asked us
                // to hold the last frame until its batch ends, so painting
                // anything here — the background included — is exactly what
                // the mode forbids. Skip, and the engine keeps what is shown.
                // Any mutations made during the batch set per-line dirt that
                // survives (only a delivered snapshot clears it), so the
                // batch-end frame renders; a batch with no mutations leaves
                // the held frame, which is correct, not stale.
                if self.has_presented {
                    return None;
                }
                // Nothing was ever presented: there is no frame to hold, so
                // paint the default background over the whole frame. Four
                // constant channel kernels compiled at the frame's own shape
                // — a packed scene like every other, cached because its
                // extents are what it was compiled for.
                return self.background_scene([dbg_r, dbg_g, dbg_b, dbg_a]);
            }
        };

        let (cols, rows) = snapshot.dimensions;
        let cell_width = snapshot.cell_width_px as f32;
        let cell_height = snapshot.cell_height_px as f32;

        // This is the only place the answer is available: `get_render_snapshot`
        // stamps each line's dirt and then calls `mark_all_clean`, so the flags
        // live in the snapshot and nowhere else once it returns.
        //
        // Per-line dirt is sufficient for the *content* half of the question —
        // the snapshot dirties the rows a moved/restyled cursor left and
        // entered (`last_cursor_mark` in the emulator) and selection changes
        // mark their lines (`screen.rs`), so those are not separate cases. It
        // says nothing about *geometry*, which is why the grid shape is checked
        // separately below rather than trusted to come with a dirty line.
        let nothing_drawn_changed = !snapshot.lines.iter().any(|line| line.is_dirty);
        let border = [dbg_r, dbg_g, dbg_b, dbg_a];
        let [frame_w, frame_h] = self.device_frame().map_or_else(
            || {
                [
                    (cols as f32 * cell_width * self.density).round() as u32,
                    (rows as f32 * cell_height * self.density).round() as u32,
                ]
            },
            PhysicalSize::as_array,
        );
        self.ensure_atlas(cell_height);
        let metrics = CellGridMetrics {
            cell_w: cell_width,
            cell_h: cell_height,
            density: self.density,
            scale: self.density,
            tile_w: self.atlas.tile_px() as u32,
            tile_h: self.atlas.tile_px() as u32,
        };
        let shape = |atlas: &GlyphAtlas| CellGridShape {
            cols: cols as u32,
            rows: rows as u32,
            frame_w,
            frame_h,
            atlas_width: atlas.width() as u32,
            atlas_height: atlas.height() as u32,
        };
        if generation == self.last_drawable
            && nothing_drawn_changed
            && self.scene.matches(shape(&self.atlas), metrics, border)
        {
            return None;
        }

        // Precompute default colors once before the row loop.
        let (dfg_r, dfg_g, dfg_b, _) = self.colors.foreground.to_f32_rgba();
        let default_fg_rgb = [dfg_r, dfg_g, dfg_b];
        let default_bg_rgb = [dbg_r, dbg_g, dbg_b];

        // Fill or patch the cell buffer FIRST: a slot for a previously unseen
        // glyph may grow the atlas, and the program must be compiled against
        // the atlas extents the frame actually binds.
        let font = self.loaded_font.font();
        let blank = self.atlas.blank_uv();
        let mut packer = RowPacker {
            atlas: &mut self.atlas,
            font: &font,
            blank,
            default_fg_rgb,
            default_bg_rgb,
        };
        let row_stride = shape(packer.atlas).cells_row_width() as usize;
        let cache_valid = self.cell_buffer.as_ref().is_some_and(|cached| {
            cached.cols == cols
                && cached.rows == rows
                && cached.atlas_generation == self.atlas_generation
        });

        if !cache_valid {
            self.cell_buffer = Some(CachedCellBuffer {
                cells: Arc::new(vec![0.; shape(packer.atlas).cells_len()]),
                cols,
                rows,
                atlas_generation: self.atlas_generation,
            });
        }
        let cache = self.cell_buffer.as_mut().expect("initialized cell buffer");
        if !cache_valid || !nothing_drawn_changed {
            let storage = Arc::make_mut(&mut cache.cells);
            for (row, line) in storage
                .chunks_exact_mut(row_stride)
                .zip(&snapshot.lines[..rows])
            {
                if !cache_valid || line.is_dirty {
                    GridCell::write_row(
                        row,
                        line.cells[..cols].iter().map(|glyph| packer.cell(glyph)),
                    );
                }
            }
        }
        // New glyphs may have grown the atlas while preparing these rows.
        Some(
            self.scene
                .frame(
                    shape(&self.atlas),
                    metrics,
                    border,
                    CellGridTables {
                        cells: Arc::clone(&cache.cells),
                        atlas: self.atlas.table().into(),
                    },
                )
                .into(),
        )
    }

    /// Send a frame the engine did not ask for, if there is a new one to show.
    fn send_frame(&mut self) {
        if let Some(scene) = self.build_scene() {
            self.deliver_frame(AppData::RenderSurface(scene));
        }
    }

    /// Answer the engine's frame request.
    ///
    /// Either with a scene, or — when nothing has changed — with
    /// [`AppData::Skipped`], which returns the vsync token without waking the
    /// coordinator. An idle terminal can skip repeated frames.
    fn answer_frame(&mut self, target: FrameTarget) {
        let surface = target.surface;
        let extent = surface.physical;
        // A newer layout control can overtake a queued data request.
        if self.device_frame().is_some_and(|current| current != extent) {
            self.deliver_frame(AppData::Skipped);
            return;
        }
        self.frame_px = Some(extent);
        self.set_density(surface.scale);
        let data = self
            .scene_for(target.generation)
            .map_or(AppData::Skipped, |scene| AppData::RenderFrame {
                scene,
                target,
            });
        self.deliver_frame(data);
    }

    fn deliver_frame(&mut self, data: AppData) {
        let generation = match &data {
            AppData::RenderFrame { target, .. } => Some(target.generation),
            AppData::RenderSurface(_) => Some(self.last_drawable),
            AppData::Skipped => None,
        };
        if let Some(generation) = generation {
            self.has_presented = true;
            self.last_drawable = generation;
        }
        self.effects
            .push_back(Effect::Engine(Message::Data(EngineData::FromApp(data))));
    }
}

impl TerminalActor {
    /// Hands a user action to the emulator and carries out what it asks for.
    fn interpret_user_input(&self, app: &mut TerminalApp, input: UserInputAction) {
        if let Some(action) = app.emulator.interpret_input(EmulatorInput::User(input)) {
            self.perform(app, action);
        }
    }

    /// Carries out what the emulator asked of the world outside it.
    fn perform(&self, app: &mut TerminalApp, action: EmulatorAction) {
        match action {
            EmulatorAction::WritePty(bytes) => app.write_pty(bytes),
            EmulatorAction::ResizePty { cols, rows } => app.resize_pty(cols, rows),
            EmulatorAction::RequestRedraw => app.send_frame(),
            EmulatorAction::Quit => app.request_quit(),
            EmulatorAction::SetTitle(title) => app.request_engine(AppManagement::SetTitle(title)),
            EmulatorAction::RingBell => app.request_engine(AppManagement::Bell),
            EmulatorAction::Copy { selection, text } => {
                app.request_engine(AppManagement::Copy { selection, text })
            }
            // The text comes back as `EngineEventManagement::Paste`.
            EmulatorAction::RequestClipboardContent(selection) => {
                app.read_selection(selection, ClipboardRead::Paste)
            }
            EmulatorAction::ReportSelection { selection, report } => {
                if !self.config.behavior.allow_clipboard_read {
                    log::debug!("OSC 52: clipboard reads are disabled; not answering");
                    return;
                }
                app.read_selection(selection, ClipboardRead::Report(report))
            }
            EmulatorAction::ToggleFullscreen => app.request_engine(AppManagement::ToggleFullscreen),
        }
    }

    /// Delivers a selection's content to the read that asked for it. Content
    /// nothing asked for is a paste.
    fn selection_read(&self, app: &mut TerminalApp, (selection, text): (Selection, String)) {
        let purpose = app
            .clipboard_reads
            .iter()
            .position(|(asked, _)| *asked == selection)
            .and_then(|index| app.clipboard_reads.remove(index))
            .map(|(_, purpose)| purpose);
        match purpose {
            Some(ClipboardRead::Report(report)) => app.write_pty(report.reply(&text)),
            Some(ClipboardRead::Paste) | None if text.is_empty() => {}
            Some(ClipboardRead::Paste) | None => {
                self.interpret_user_input(app, UserInputAction::PasteText(text))
            }
        }
    }

    fn on_data(&self, app: &mut TerminalApp, data: TerminalData) {
        match data {
            TerminalData::Engine(EngineEventData::RequestFrame { target, .. }) => {
                app.answer_frame(target);
            }
            TerminalData::Pty(mut batch) => {
                // Drawing is left to the next vsync frame request; only the
                // actions (replies to the shell, title, bell, ...) run now.
                let mut actions = std::mem::take(&mut app.pty_actions);
                batch.drain_into(&mut EmulatorSink {
                    emulator: &mut app.emulator,
                    actions: &mut actions,
                });
                for action in actions.drain(..) {
                    self.perform(app, action);
                }
                app.pty_actions = actions;
            }
            TerminalData::ChildExited => {
                log::info!("PTY child exited, shutting down");
                app.request_quit();
            }
        }
    }

    fn on_control(&self, app: &mut TerminalApp, ctrl: EngineEventControl) {
        match ctrl {
            EngineEventControl::WindowCreated {
                id,
                logical,
                physical,
                scale,
            } => {
                log::info!(
                    "[TERM] Window created: id={}, {}x{} points ({}x{} px), scale={}",
                    id.0,
                    logical.width(),
                    logical.height(),
                    physical.width(),
                    physical.height(),
                    scale
                );
                app.set_density(scale);
                app.frame_px = Some(physical);

                // Window is now ready - send initial frame to start VSync loop
                app.send_frame();
            }
            EngineEventControl::Resized {
                id: _,
                logical,
                physical,
            } => {
                app.frame_px = Some(physical);
                use crate::term::{ControlEvent, EmulatorInput};

                let input = EmulatorInput::Control(ControlEvent::Resize { size: logical });

                if let Some(action) = app.emulator.interpret_input(input) {
                    self.perform(app, action);
                }

                // PTY layout is ordered. Scene compilation waits for display demand.
            }
            EngineEventControl::CloseRequested => {
                // The engine is already running its shutdown cascade (vsync,
                // rasterizer, driver, itself). Our job is local cleanup.
                app.close();
            }
            EngineEventControl::ScaleChanged { id, scale } => {
                // The scene stays in point space (grid, cell metrics, mouse
                // math are all unchanged); only the glyph cache cares, since
                // its baked lattices must match the new sample density.
                log::info!("[TERM] Scale changed: id={}, scale={}", id.0, scale);
                app.set_density(scale);
                app.send_frame();
            }
        }
    }

    fn on_management(&self, app: &mut TerminalApp, mgmt: EngineEventManagement) {
        match mgmt {
            EngineEventManagement::KeyDown { key, mods, text } => {
                // A bound chord is the terminal's own command; anything else
                // is typing for the program.
                let input = crate::keys::map_key_event_to_action(key, mods, &self.config)
                    .unwrap_or(UserInputAction::KeyInput {
                        symbol: key,
                        modifiers: mods,
                        text: text.map(std::borrow::Cow::Owned),
                    });
                self.interpret_user_input(app, input);
            }
            EngineEventManagement::MouseClick { button, position } => {
                app.pressed_mouse_button = Some(button);
                if app.emulator.is_mouse_tracking_active() {
                    app.report_mouse(position, crate::term::MouseEventKind::Press(button));
                    return;
                }
                match button {
                    MouseButton::Left => {
                        self.interpret_user_input(app, UserInputAction::StartSelection { position })
                    }
                    MouseButton::Middle => {
                        self.interpret_user_input(app, UserInputAction::RequestPrimaryPaste)
                    }
                    _ => {}
                }
            }
            EngineEventManagement::MouseRelease { button, position } => {
                app.pressed_mouse_button = None;
                if app.emulator.is_mouse_tracking_active() {
                    app.report_mouse(position, crate::term::MouseEventKind::Release(button));
                    return;
                }
                if button == MouseButton::Left {
                    self.interpret_user_input(app, UserInputAction::ApplySelectionClear);
                }
            }
            EngineEventManagement::MouseMove { position, mods: _ } => {
                // any-event mode (1003) reports all motion; button-event mode
                // (1002) only motion while a button is held.
                if app.emulator.reports_all_motion() {
                    app.report_mouse(
                        position,
                        crate::term::MouseEventKind::Motion(app.pressed_mouse_button),
                    );
                    return;
                }
                if app.emulator.reports_button_motion() {
                    if let Some(button) = app.pressed_mouse_button {
                        app.report_mouse(
                            position,
                            crate::term::MouseEventKind::Motion(Some(button)),
                        );
                    } else {
                        app.last_mouse_cell = None;
                    }
                    return;
                }
                app.last_mouse_cell = None;
                if app.emulator.is_mouse_tracking_active() {
                    return;
                }
                if app.pressed_mouse_button == Some(MouseButton::Left) {
                    self.interpret_user_input(app, UserInputAction::ExtendSelection { position });
                }
            }
            EngineEventManagement::MouseScroll {
                position,
                dx: _,
                dy,
                mods: _,
            } => {
                log::trace!("Mouse scroll: delta dy={}", dy);
                // When mouse tracking is active, report scroll as button press events
                if app.emulator.is_mouse_tracking_active() && dy != 0.0 {
                    let (col, row) = app.emulator.cell_at(position);
                    let kind = if dy < 0.0 {
                        crate::term::MouseEventKind::ScrollUp
                    } else {
                        crate::term::MouseEventKind::ScrollDown
                    };
                    if let Some(bytes) = app
                        .emulator
                        .encode_mouse_event(crate::term::MouseEncodingParams { col, row, kind })
                    {
                        app.write_pty(bytes);
                    }
                } else {
                    // Scrollback navigation: negative dy scrolls up (into history),
                    // positive dy scrolls down (toward live screen)
                    let scroll_lines = -(dy as i32) * SCROLL_LINES_PER_UNIT;
                    if app.emulator.scroll_viewport(scroll_lines) {
                        // Viewport changed, send frame immediately for responsive scrolling
                        app.send_frame();
                    }
                }
            }
            EngineEventManagement::FocusGained => {
                self.interpret_user_input(app, UserInputAction::FocusGained);
            }
            EngineEventManagement::FocusLost => {
                self.interpret_user_input(app, UserInputAction::FocusLost);
            }
            EngineEventManagement::Paste { selection, text } => {
                self.selection_read(app, (selection, text));
            }
            // The terminal opens no audio sink, so it never asks.
            EngineEventManagement::AudioDevices(_) => {}
        }
    }
}

impl
    Handler<
        (Box<TerminalApp>, TerminalData),
        (Box<TerminalApp>, EngineEventControl),
        (Box<TerminalApp>, EngineEventManagement),
    > for TerminalActor
{
    type Out = (Box<TerminalApp>, Effects);

    fn handle_data(
        &self,
        (mut app, data): (Box<TerminalApp>, TerminalData),
    ) -> Result<Self::Out, HandlerError> {
        self.on_data(&mut app, data);
        Ok(app.finish())
    }

    fn handle_control(
        &self,
        (mut app, ctrl): (Box<TerminalApp>, EngineEventControl),
    ) -> Result<Self::Out, HandlerError> {
        self.on_control(&mut app, ctrl);
        Ok(app.finish())
    }

    fn handle_management(
        &self,
        (mut app, mgmt): (Box<TerminalApp>, EngineEventManagement),
    ) -> Result<Self::Out, HandlerError> {
        self.on_management(&mut app, mgmt);
        Ok(app.finish())
    }
}

/// The terminal as the engine's application. An event the terminal has no room for goes back to
/// the engine, which offers it again.
struct TerminalAppAdapter(TerminalAppHandle);

impl actor_scheduler::mealy::PortTarget<EngineEvent> for TerminalAppAdapter {
    fn try_deliver(&self, event: EngineEvent) -> Result<(), TrySendError<EngineEvent>> {
        let msg = match event {
            EngineEvent::Data(d) => Message::Data(TerminalData::Engine(d)),
            EngineEvent::Control(c) => Message::Control(c),
            EngineEvent::Management(m) => Message::Management(m),
        };
        let event = |refused| match refused {
            Message::Data(TerminalData::Engine(d)) => EngineEvent::Data(d),
            Message::Control(c) => EngineEvent::Control(c),
            Message::Management(m) => EngineEvent::Management(m),
            Message::Data(_) | Message::Shutdown => {
                unreachable!("only engine events were offered")
            }
        };
        self.0.try_deliver(msg).map_err(|error| match error {
            TrySendError::Full(refused) => TrySendError::Full(event(refused)),
            TrySendError::Disconnected(refused) => TrySendError::Disconnected(event(refused)),
        })
    }
}

/// A running terminal, and the PTY's ways to it.
pub struct TerminalAppHandles {
    /// Dropping it stops the terminal.
    pub seat: Seat,
    /// For the PTY parser, which sends what the shell printed.
    pub parser: TerminalAppHandle,
    /// For the PTY reader, which sends the child's exit.
    pub reader: TerminalAppHandle,
}

type Mailbox = MailboxBuilder<TerminalData, EngineEventControl, EngineEventManagement>;

/// A place for the terminal on the shared queue, which the engine and the PTY
/// need a way to before the terminal can be built.
fn mailbox() -> Mailbox {
    MailboxBuilder::new(
        RunQueue::shared().place(),
        DATA_CAPACITY,
        SchedulerParams {
            default_data_burst_limit: DATA_BURST,
            ..SchedulerParams::DEFAULT
        },
    )
}

/// Registers the terminal with the engine, asks for its window, and starts it
/// on the shared run queue.
pub fn spawn_terminal_app(params: TerminalAppParams) -> TerminalAppHandles {
    let mut builder = mailbox();
    let parser = builder.add_producer();
    let reader = builder.add_producer();
    let adapter_handle = builder.add_producer(); // For TerminalAppAdapter (engine→app)

    // Register with the engine, which then creates the window.
    use pixelflow_runtime::{ColorSpace, WindowDescriptor};

    let window_descriptor = WindowDescriptor {
        size: LogicalSize::new(params.window_config.width, params.window_config.height),
        title: params.window_config.title.clone(),
        resizable: true,
        // Terminal palettes (xterm's, 24-bit SGR) are authored in sRGB.
        color_space: ColorSpace::Srgb,
    };

    let engine_tx = params
        .unregistered_engine
        .register(TerminalAppAdapter(adapter_handle), window_descriptor)
        .expect("Failed to register app with engine");

    log::info!("[TERM] App registered with engine, window creation requested");

    let seat = TerminalAppParamsRegistered {
        emulator: params.emulator,
        pty_writer: params.pty_writer,
        config: params.config,
        engine_tx,
        font_path: find_font_path(),
    }
    .start(builder);

    TerminalAppHandles {
        seat,
        parser,
        reader,
    }
}

/// Parameters after registration (internal use).
struct TerminalAppParamsRegistered {
    emulator: TerminalEmulator,
    pty_writer: PtyWriterHandle,
    config: Config,
    engine_tx: EngineHandle,
    /// The font file to memory-map.
    font_path: std::path::PathBuf,
}

impl TerminalAppParamsRegistered {
    /// Put the terminal in its mailbox.
    fn start(self, mailbox: Mailbox) -> Seat {
        let mut app = TerminalApp::new(self.emulator, &self.config, self.font_path);
        let (wiring, emptied) = AppWiring::new(self.engine_tx, self.pty_writer);
        app.emptied = emptied;
        let actor = TerminalActor {
            config: self.config,
        };
        mailbox.start(Stateful::new(actor, Box::new(app)), wiring)
    }
}

#[cfg(test)]
mod tile_bench;

#[cfg(test)]
mod tests {
    use super::effects::Life;
    use super::*;
    use crate::term::TerminalEmulator;
    use actor_scheduler::mealy::{Flush, Wiring};
    use actor_scheduler::{
        Actor, ActorScheduler, ActorStatus, HandlerError, HandlerResult, SystemStatus,
    };
    use pixelflow_runtime::input::{KeySymbol, Modifiers};
    use pixelflow_runtime::{EngineEventControl, EngineEventManagement, WindowId};
    use std::time::{Duration, Instant};

    /// Test double for the PTY writer actor: records what the app sends.
    #[derive(Default)]
    struct WriterProbe {
        data: Vec<Vec<u8>>,
        resizes: Vec<Resize>,
    }

    impl Actor<Vec<u8>, WriterControl, !> for WriterProbe {
        fn handle_data(&mut self, bytes: Vec<u8>) -> HandlerResult {
            self.data.push(bytes);
            Ok(())
        }
        fn handle_control(&mut self, msg: WriterControl) -> HandlerResult {
            let WriterControl::Resize(resize) = msg;
            self.resizes.push(resize);
            Ok(())
        }
        fn handle_management(&mut self, msg: !) -> HandlerResult {
            msg
        }
        fn handle_os(&mut self, _status: SystemStatus) -> Result<ActorStatus, HandlerError> {
            Ok(ActorStatus::Idle)
        }
    }

    type WriterScheduler = ActorScheduler<Vec<u8>, WriterControl, !>;

    /// Drain everything the app has sent to the writer so far.
    fn drain_writer(rx: &mut WriterScheduler, probe: &mut WriterProbe) {
        for _ in 0..4 {
            if rx.poll_once(probe) {
                break;
            }
        }
    }

    /// The committed fallback font. The app's own font is LFS-tracked, and a
    /// checkout without git-lfs holds a pointer there, not a font; the
    /// fallback is exempt from LFS so these tests always run.
    fn test_font_path() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../pixelflow-graphics/assets/DejaVuSansMono-Fallback.ttf")
    }

    /// The terminal without its mailbox: each message runs, and its effects are
    /// delivered, before the call returns.
    struct TestApp {
        actor: TerminalActor,
        app: Option<Box<TerminalApp>>,
        wiring: AppWiring,
    }

    impl TestApp {
        fn new(params: TerminalAppParamsRegistered) -> Self {
            let mut app = TerminalApp::new(params.emulator, &params.config, params.font_path);
            let (wiring, emptied) = AppWiring::new(params.engine_tx, params.pty_writer);
            app.emptied = emptied;
            Self {
                actor: TerminalActor {
                    config: params.config,
                },
                app: Some(Box::new(app)),
                wiring,
            }
        }

        fn take(&mut self) -> Box<TerminalApp> {
            self.app.take().expect("the last message returned the app")
        }

        fn settle(&mut self, (app, mut effects): (Box<TerminalApp>, Effects)) {
            self.app = Some(app);
            assert_eq!(self.wiring.flush(&mut effects), Flush::Done);
        }

        /// Deliver what was asked for outside a message.
        fn flush(&mut self) {
            let turn = self.take().finish();
            self.settle(turn);
        }

        fn handle_data(&mut self, data: TerminalData) -> HandlerResult {
            let app = self.take();
            let turn = self.actor.handle_data((app, data))?;
            self.settle(turn);
            Ok(())
        }

        fn handle_control(&mut self, ctrl: EngineEventControl) -> HandlerResult {
            let app = self.take();
            let turn = self.actor.handle_control((app, ctrl))?;
            self.settle(turn);
            Ok(())
        }

        fn handle_management(&mut self, mgmt: EngineEventManagement) -> HandlerResult {
            let app = self.take();
            let turn = self.actor.handle_management((app, mgmt))?;
            self.settle(turn);
            Ok(())
        }
    }

    impl std::ops::Deref for TestApp {
        type Target = TerminalApp;
        fn deref(&self) -> &TerminalApp {
            self.app
                .as_ref()
                .expect("the last message returned the app")
        }
    }

    impl std::ops::DerefMut for TestApp {
        fn deref_mut(&mut self) -> &mut TerminalApp {
            self.app
                .as_mut()
                .expect("the last message returned the app")
        }
    }

    // Helper to create a test instance
    // Returns scheduler to keep doorbell channel alive during test
    fn create_test_app() -> (
        TestApp,
        WriterScheduler,
        pixelflow_runtime::api::private::EngineActorHandle,
        pixelflow_runtime::api::private::EngineActorScheduler,
    ) {
        create_test_app_with(Config::default())
    }

    #[test]
    fn an_event_the_terminal_has_no_room_for_goes_back_to_the_engine() {
        use actor_scheduler::mealy::PortTarget;

        let (handle, _terminal) =
            ActorScheduler::<TerminalData, EngineEventControl, EngineEventManagement>::new(1, 1);
        let port = TerminalAppAdapter(handle);
        let refused = loop {
            let event = EngineEvent::Management(EngineEventManagement::FocusGained);
            if let Err(refused) = port.try_deliver(event) {
                break refused;
            }
        };
        assert!(matches!(
            refused,
            TrySendError::Full(EngineEvent::Management(EngineEventManagement::FocusGained))
        ));
    }

    fn create_test_app_with(
        config: Config,
    ) -> (
        TestApp,
        WriterScheduler,
        pixelflow_runtime::api::private::EngineActorHandle,
        pixelflow_runtime::api::private::EngineActorScheduler,
    ) {
        let emulator = TerminalEmulator::new(80, 24);
        let (pty_writer, writer_rx) = ActorScheduler::<Vec<u8>, WriterControl, !>::new(64, 128);

        // Create engine handles with ActorBuilder (SPSC - each producer is unique)
        let mut engine_builder = actor_scheduler::ActorBuilder::<
            pixelflow_runtime::api::private::EngineData,
            pixelflow_runtime::api::private::EngineControl,
            pixelflow_runtime::api::public::AppManagement,
        >::new(10, None);
        let engine_tx = engine_builder.add_producer(); // For test inspection
        let engine_tx_for_test = engine_builder.add_producer(); // For EngineHandle
        let engine_scheduler =
            engine_builder.build_with_burst(10, actor_scheduler::ShutdownMode::default());

        let params = TerminalAppParamsRegistered {
            emulator,
            pty_writer,
            config,
            engine_tx: EngineHandle::new_for_test(engine_tx_for_test),
            font_path: test_font_path(),
        };
        let app = TestApp::new(params);

        (app, writer_rx, engine_tx, engine_scheduler)
    }

    #[test]
    fn it_should_resize_the_emulator_and_forward_a_pty_resize_on_control_resize() {
        let (mut app, mut writer_rx, _, _scheduler) = create_test_app();

        // Initial size is 80x24
        let snapshot_initial = app.emulator.get_render_snapshot().expect("Snapshot");
        assert_eq!(snapshot_initial.dimensions, (80, 24));

        // Send resize event
        // Default config: cell width 10, height 16.
        // Resize to 1000x800 -> 100x50 cells.
        let resize_event = EngineEventControl::Resized {
            id: WindowId(0),
            logical: LogicalSize::new(1000, 800),
            physical: PhysicalSize::new(1000, 800),
        };
        app.handle_control(resize_event)
            .expect("handle_control should succeed");

        // Verify resize via snapshot
        let snapshot_new = app.emulator.get_render_snapshot().expect("Snapshot");
        assert_eq!(
            snapshot_new.dimensions,
            (100, 50),
            "Emulator should have resized to 100x50"
        );

        // Verify the resize went out on the writer's control lane
        let mut probe = WriterProbe::default();
        drain_writer(&mut writer_rx, &mut probe);
        assert_eq!(
            probe.resizes,
            vec![Resize {
                cols: 100,
                rows: 50
            }],
            "PTY resize command should match new dimensions"
        );
    }

    /// Engine double that discards every message, so the app's frame sends
    /// never block. Runs on its own thread like the real engine actor.
    struct EngineDiscard;

    impl
        Actor<
            pixelflow_runtime::api::private::EngineData,
            pixelflow_runtime::api::private::EngineControl,
            pixelflow_runtime::api::public::AppManagement,
        > for EngineDiscard
    {
        fn handle_data(
            &mut self,
            _msg: pixelflow_runtime::api::private::EngineData,
        ) -> HandlerResult {
            Ok(())
        }
        fn handle_control(
            &mut self,
            _msg: pixelflow_runtime::api::private::EngineControl,
        ) -> HandlerResult {
            Ok(())
        }
        fn handle_management(
            &mut self,
            _msg: pixelflow_runtime::api::public::AppManagement,
        ) -> HandlerResult {
            Ok(())
        }
        fn handle_os(&mut self, _hint: SystemStatus) -> Result<ActorStatus, HandlerError> {
            Ok(ActorStatus::Idle)
        }
    }

    /// End-to-end regression for "can't Ctrl-C out of `yes`": real PTY troupe,
    /// real TerminalApp actor on a real scheduler, production-shaped producer
    /// set and burst limits. Floods the pipeline with `yes` output, then
    /// injects the exact KeyDown the X11 mapper produces for Ctrl+C and
    /// asserts the child dies (i.e. 0x03 reached the PTY line discipline).
    #[test]
    fn ctrl_c_interrupts_yes_flood() {
        use crate::io::event_monitor_actor::PtyTroupe;
        use crate::io::pty::{NixPty, PtyChannel, PtyConfig};

        let pty = NixPty::spawn_with_config(&PtyConfig {
            command_executable: "/bin/sh",
            args: &["-c", "yes"],
            initial_cols: 80,
            initial_rows: 24,
            working_directory: None,
        })
        .expect("spawn pty running yes");
        let child = pty.child_pid();

        let mut troupe = PtyTroupe::new(pty).expect("pty troupe");
        let pty_writer = troupe.writer_handle();

        // Engine double on its own thread (real engine drains fast; so does this).
        let mut engine_builder = actor_scheduler::ActorBuilder::<
            pixelflow_runtime::api::private::EngineData,
            pixelflow_runtime::api::private::EngineControl,
            pixelflow_runtime::api::public::AppManagement,
        >::new(1024, None);
        let engine_tx = engine_builder.add_producer();
        let mut engine_rx = engine_builder.build();
        let engine_thread = std::thread::spawn(move || {
            engine_rx.run(&mut EngineDiscard);
        });

        // The app as spawn_terminal_app starts it, on the shared queue.
        let mut builder = mailbox();
        let key_tx = builder.add_producer(); // stands in for the engine adapter
        let parser_handle = builder.add_producer();
        let reader_handle = builder.add_producer();
        let seat = TerminalAppParamsRegistered {
            emulator: TerminalEmulator::new(80, 24),
            pty_writer,
            config: Config::default(),
            engine_tx: EngineHandle::new_for_test(engine_tx),
            font_path: test_font_path(),
        }
        .start(builder);

        let troupe_handle = troupe
            .spawn(parser_handle, reader_handle)
            .expect("spawn pty troupe");

        // Engine-adapter stand-in on its own thread (the handle is single-owner):
        // hammers the adapter shard with RequestFrame at ~155Hz so the app is
        // doing full-grid send_frame work, then injects Ctrl+C after 2s of
        // flood WHILE the frame pressure keeps running — just like production,
        // where vsync doesn't pause because a key was pressed.
        //
        // The KeyDown is exactly what platform/linux/events.rs reports for
        // Ctrl+C: XLookupString applies the control translation, so text and
        // symbol are both ETX.
        let stop_vsync = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let vsync_stop = stop_vsync.clone();
        let adapter_thread = std::thread::spawn(move || {
            use pixelflow_runtime::api::public::EngineEventData;
            let interval = Duration::from_micros(6450);
            let key_at = Instant::now() + Duration::from_secs(2);
            let mut key_sent = false;
            while !vsync_stop.load(std::sync::atomic::Ordering::Relaxed) {
                let now = Instant::now();
                key_tx
                    .send(Message::Data(TerminalData::Engine(
                        EngineEventData::RequestFrame {
                            target: pixelflow_runtime::display::messages::FrameTarget {
                                surface:
                                    pixelflow_runtime::display::messages::Surface::from_logical(
                                        pixelflow_runtime::display::messages::WindowId::PRIMARY,
                                        LogicalSize::new(800, 600),
                                        1.,
                                    ),
                                generation: pixelflow_runtime::display::messages::Generation::NONE
                                    .next(),
                            },
                            timestamp: now,
                            target_timestamp: now + interval,
                            refresh_interval: interval,
                        },
                    )))
                    .expect("send RequestFrame");
                if !key_sent && Instant::now() >= key_at {
                    key_tx
                        .send(Message::Management(EngineEventManagement::KeyDown {
                            key: pixelflow_runtime::input::KeySymbol::Char('c'),
                            mods: pixelflow_runtime::input::Modifiers::CONTROL,
                            text: Some("\u{3}".to_string()),
                        }))
                        .expect("send ctrl-c keydown");
                    key_sent = true;
                }
                std::thread::sleep(interval);
            }
        });

        // The line discipline should SIGINT the foreground job promptly.
        // (Key is injected ~2s in; allow generous slack on loaded CI.)
        let deadline = Instant::now() + Duration::from_secs(15);
        let mut dead = false;
        while Instant::now() < deadline {
            use nix::sys::wait::{WaitPidFlag, WaitStatus, waitpid};
            match waitpid(child, Some(WaitPidFlag::WNOHANG)) {
                Ok(WaitStatus::StillAlive) => std::thread::sleep(Duration::from_millis(50)),
                _ => {
                    dead = true;
                    break;
                }
            }
        }

        // Cleanup regardless of outcome so a failure doesn't leak `yes`.
        if !dead {
            let _killed = nix::sys::signal::kill(child, nix::sys::signal::Signal::SIGKILL);
        }
        stop_vsync.store(true, std::sync::atomic::Ordering::Relaxed);
        adapter_thread.join().expect("adapter thread");
        drop(troupe_handle); // shuts down reader/writer, joins them, evicts the parser
        drop(seat);
        engine_thread.join().expect("engine thread");

        assert!(
            dead,
            "Ctrl+C did not interrupt `yes` within 10s — input path is wedged"
        );
    }

    #[test]
    fn it_should_write_the_typed_character_to_the_pty_on_keydown() {
        let (mut app, mut writer_rx, _, _scheduler) = create_test_app();

        // Simulate KeyDown
        let key_event = EngineEventManagement::KeyDown {
            key: KeySymbol::Char('a'),
            mods: Modifiers::empty(),
            text: Some("a".to_string()),
        };

        app.handle_management(key_event)
            .expect("handle_management should succeed");

        // We expect 'a' on the writer's data lane
        let mut probe = WriterProbe::default();
        drain_writer(&mut writer_rx, &mut probe);
        assert_eq!(probe.data, vec![vec![b'a']]);
    }

    /// Test double for the engine actor: records the scenes the app renders
    /// and the requests it makes.
    #[derive(Default)]
    struct EngineProbe {
        scenes: Vec<Scene>,
        requests: Vec<pixelflow_runtime::api::public::AppManagement>,
    }

    impl
        Actor<
            EngineData,
            pixelflow_runtime::api::private::EngineControl,
            pixelflow_runtime::api::public::AppManagement,
        > for EngineProbe
    {
        fn handle_data(&mut self, msg: EngineData) -> HandlerResult {
            if let EngineData::FromApp(
                AppData::RenderSurface(scene) | AppData::RenderFrame { scene, .. },
            ) = msg
            {
                self.scenes.push(scene);
            }
            Ok(())
        }
        fn handle_control(
            &mut self,
            _msg: pixelflow_runtime::api::private::EngineControl,
        ) -> HandlerResult {
            Ok(())
        }
        fn handle_management(
            &mut self,
            msg: pixelflow_runtime::api::public::AppManagement,
        ) -> HandlerResult {
            self.requests.push(msg);
            Ok(())
        }
        fn handle_os(&mut self, _status: SystemStatus) -> Result<ActorStatus, HandlerError> {
            Ok(ActorStatus::Idle)
        }
    }

    /// Drain the frame(s) the app has sent to the engine so far.
    fn drain_engine(
        rx: &mut pixelflow_runtime::api::private::EngineActorScheduler,
        probe: &mut EngineProbe,
    ) {
        for _ in 0..4 {
            if rx.poll_once(probe) {
                break;
            }
        }
    }

    fn request_frame([w, h]: [u32; 2]) -> TerminalData {
        let now = std::time::Instant::now();
        TerminalData::Engine(EngineEventData::RequestFrame {
            target: pixelflow_runtime::display::messages::FrameTarget {
                surface: pixelflow_runtime::display::messages::Surface::from_logical(
                    pixelflow_runtime::display::messages::WindowId::PRIMARY,
                    LogicalSize::new(w, h),
                    1.,
                ),
                generation: pixelflow_runtime::display::messages::Generation::NONE.next(),
            },
            timestamp: now,
            target_timestamp: now,
            refresh_interval: std::time::Duration::from_millis(16),
        })
    }

    type EngineScheduler = pixelflow_runtime::api::private::EngineActorScheduler;

    /// The real terminal and the real PTY actors around a child, with this
    /// thread as the engine.
    struct Running {
        /// The engine's way to the terminal.
        events: TerminalAppHandle,
        engine: EngineScheduler,
        troupe: crate::io::event_monitor_actor::PtyTroupeHandle,
        seat: Seat,
    }

    const PATIENCE: Duration = Duration::from_secs(10);

    fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
        let deadline = Instant::now() + PATIENCE;
        while !done() {
            assert!(Instant::now() < deadline, "timed out waiting for: {what}");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    impl Running {
        fn around(script: &str) -> Self {
            use crate::io::event_monitor_actor::PtyTroupe;
            use crate::io::pty::{NixPty, PtyConfig};
            let pty = NixPty::spawn_with_config(&PtyConfig {
                command_executable: "/bin/sh",
                args: &["-c", script],
                initial_cols: 80,
                initial_rows: 24,
                working_directory: None,
            })
            .expect("pty");
            let mut troupe = PtyTroupe::new(pty).expect("pty troupe");
            let (engine_tx, engine) = pixelflow_runtime::api::private::create_engine_actor(None);
            let mut builder = mailbox();
            let events = builder.add_producer();
            let parser = builder.add_producer();
            let reader = builder.add_producer();
            let seat = TerminalAppParamsRegistered {
                emulator: TerminalEmulator::new(80, 24),
                pty_writer: troupe.writer_handle(),
                config: Config::default(),
                engine_tx: EngineHandle::new_for_test(engine_tx),
                font_path: test_font_path(),
            }
            .start(builder);
            Self {
                events,
                engine,
                troupe: troupe.spawn(parser, reader).expect("spawn"),
                seat,
            }
        }

        fn wait_for_quit(&mut self) {
            let mut probe = EngineProbe::default();
            wait_until("the terminal to ask the engine to quit", || {
                self.engine.poll_once(&mut probe);
                matches!(probe.requests.last(), Some(AppManagement::Quit))
            });
        }

        /// Shut down as `main` does, and check that nothing stayed on the queue.
        fn shut_down(mut self) {
            drop(self.troupe);
            drop(self.seat);
            wait_until("the terminal's mailbox to leave", || {
                self.events.send(Message::Management(FOCUS)).is_err()
            });
            wait_until("the terminal's handle to the engine to go", || {
                self.engine.poll_once(&mut EngineDiscard)
            });
        }
    }

    const FOCUS: EngineEventManagement = EngineEventManagement::FocusGained;

    #[test]
    fn a_child_that_exits_quits_the_engine_and_leaves_no_mailbox() {
        let mut running = Running::around("printf bye");
        running.wait_for_quit();
        running.shut_down();
    }

    #[test]
    fn a_closed_window_hangs_up_the_child_and_leaves_no_mailbox() {
        let mut running = Running::around("exec cat");
        running
            .events
            .send(Message::Control(EngineEventControl::CloseRequested))
            .expect("close");
        // Closing stops the writer, which owns the PTY. The child is hung up,
        // and its exit comes back through the reader.
        running.wait_for_quit();
        running.shut_down();
    }

    #[test]
    fn a_terminal_that_panics_stops_the_parser_and_the_reader_loudly() {
        let running = Running::around("yes");
        running
            .events
            .send(Message::Control(EngineEventControl::ScaleChanged {
                id: WindowId(0),
                scale: f64::NAN,
            }))
            .expect("a scale the terminal refuses");
        wait_until("the engine to find the terminal gone", || {
            running.events.send(Message::Management(FOCUS)).is_err()
        });
        wait_until("the reader to find the parser gone", || {
            running.troupe.has_stopped()
        });
        let stopped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop(running.troupe);
        }));
        assert!(stopped.is_err(), "the reader's panic reaches the caller");
    }

    #[test]
    fn an_engine_that_is_behind_holds_the_terminal_back_and_misses_nothing() {
        // Tiny enough that one batch of output overfills every lane.
        let mut engine_builder = actor_scheduler::ActorBuilder::new(2, None);
        let engine_tx = engine_builder.add_producer();
        let mut engine: EngineScheduler = engine_builder.build();
        let (pty_writer, mut writer) = ActorScheduler::new(64, 128);
        let mut builder = mailbox();
        let events = builder.add_producer();
        let _seat = TerminalAppParamsRegistered {
            emulator: TerminalEmulator::new(80, 24),
            pty_writer,
            config: Config::default(),
            engine_tx: EngineHandle::new_for_test(engine_tx),
            font_path: test_font_path(),
        }
        .start(builder);

        const TITLES: usize = 2000;
        let output: String = (0..TITLES).map(|n| format!("\x1b]2;{n}\x07")).collect();
        events
            .send(Message::Data(pty(output.as_bytes())))
            .expect("shell output");
        events
            .send(Message::Data(pty(b"\x1b[6n")))
            .expect("a report the shell waits for");

        let mut probe = WriterProbe::default();
        let mut seen = EngineProbe::default();
        wait_until("the terminal to answer the shell", || {
            engine.poll_once(&mut seen);
            writer.poll_once(&mut probe);
            !probe.data.is_empty()
        });
        drain_engine(&mut engine, &mut seen);

        assert_eq!(probe.data, [b"\x1b[1;1R".to_vec()]);
        let titles = seen.requests.iter().map(|request| match request {
            AppManagement::SetTitle(title) => title.parse::<usize>().expect("a number"),
            other => panic!("only titles were asked for, not {other:?}"),
        });
        assert!(titles.eq(0..TITLES), "every title arrives, in order");
    }

    #[test]
    fn redraws_during_held_output_tell_the_engine_nothing_until_it_asks() {
        let (mut app, _writer, _tx, _engine) = create_test_app();
        app.handle_data(request_frame([800, 600]))
            .expect("a frame to hold");
        let output = format!("\x1b[?2026h{}", "\x1b[?1049h\x1b[?1049l".repeat(600));
        let state = app.take();
        let (state, effects) = app
            .actor
            .handle_data((state, pty(output.as_bytes())))
            .expect("held output");
        assert_eq!(effects.len(), 0, "nothing new can be shown");

        let (_state, mut effects) = app
            .actor
            .handle_data((state, request_frame([800, 600])))
            .expect("frame request");
        assert!(matches!(
            effects.make_contiguous(),
            [Effect::Engine(Message::Data(EngineData::FromApp(
                AppData::Skipped
            )))]
        ));
    }

    #[test]
    fn a_full_writer_holds_back_every_effect_after_the_one_it_refused() {
        // Two writes fill the lane; the bell comes after the third.
        let (pty_writer, mut writer) = ActorScheduler::new(1, 2);
        let mut engine_builder = actor_scheduler::ActorBuilder::new(10, None);
        let engine_tx = EngineHandle::new_for_test(engine_builder.add_producer());
        let mut engine: EngineScheduler = engine_builder.build();
        let (mut wiring, mut emptied) = AppWiring::new(engine_tx, pty_writer);
        let write = |byte: u8| Effect::Writer(Message::Data(vec![byte]));
        let mut effects = Effects::from([
            write(1),
            write(2),
            write(3),
            Effect::Engine(Message::Management(AppManagement::Bell)),
        ]);

        let mut heard = EngineProbe::default();
        assert_eq!(wiring.flush(&mut effects), Flush::Blocked);
        assert_eq!(effects.len(), 2, "the refused write and the bell remain");
        engine.poll_once(&mut heard);
        assert!(heard.requests.is_empty(), "the bell waits its turn");

        let mut written = WriterProbe::default();
        writer.poll_once(&mut written);
        assert_eq!(wiring.flush(&mut effects), Flush::Done);
        writer.poll_once(&mut written);
        writer.poll_once(&mut written);
        engine.poll_once(&mut heard);
        assert_eq!(written.data, [vec![1], vec![2], vec![3]]);
        assert!(matches!(heard.requests.as_slice(), [AppManagement::Bell]));

        let word = emptied.try_recv().expect("the word comes back");
        assert!(word.is_empty() && word.capacity() >= 4);
    }

    #[test]
    fn resize_burst_defers_the_scene_until_a_matching_request() {
        let (mut app, _writer, _tx, mut engine) = create_test_app();
        for w in [700, 720, 750] {
            app.handle_control(EngineEventControl::Resized {
                id: WindowId(0),
                logical: LogicalSize::new(w, 480),
                physical: PhysicalSize::new(w, 480),
            })
            .expect("resize");
        }
        let mut probe = EngineProbe::default();
        app.handle_data(request_frame([700, 480]))
            .expect("obsolete request");
        drain_engine(&mut engine, &mut probe);
        assert!(probe.scenes.is_empty());
        app.handle_data(request_frame([750, 480]))
            .expect("latest request");
        drain_engine(&mut engine, &mut probe);
        assert_eq!(probe.scenes.len(), 1);
    }

    #[test]
    fn scene_paints_default_background_and_recompiles_on_resize() {
        // The app compiles its kernel for the PLATFORM's pixel format, so
        // the frame must be that format too — a hardcoded one was correct
        // only while rendering converted per pixel.
        use pixelflow_graphics::render::color::PlatformPixel;
        use pixelflow_graphics::render::frame::Frame;

        let (mut app, _writer_rx, _tx, mut engine_scheduler) = create_test_app();
        let (r, g, b, _) = app.colors.background.to_f32_rgba();
        let close = |got: u8, want: f32| (got as f32 - want * 255.0).abs() <= 2.0;

        // A blank 80x24 screen is spaces on the default background: the JIT
        // cell-grid scene the app sends the engine must rasterize to that
        // color. Drive it through the actor's real entry point — a
        // RequestFrame data message — rather than the private scene-builder.
        app.handle_data(request_frame([800, 600]))
            .expect("request frame");
        let mut probe = EngineProbe::default();
        drain_engine(&mut engine_scheduler, &mut probe);
        let scene = probe.scenes.pop().expect("app sent a frame");
        let mut frame = Frame::<PlatformPixel>::new(16, 16);
        scene.render(&mut frame);
        let px = frame.data[8 * 16 + 8];
        assert!(
            close(px.r(), r) && close(px.g(), g) && close(px.b(), b),
            "blank scene pixel {:?} != default background ({r}, {g}, {b})",
            (px.r(), px.g(), px.b()),
        );

        // A resize is a recompile: the cell buffer the next frame builds is
        // always sized to the CURRENT terminal snapshot, so a program whose
        // geometry failed to move with it would panic on the length
        // mismatch the moment the next frame binds it. Rendering
        // successfully after the resize is itself the proof.
        let resize = EngineEventControl::Resized {
            id: WindowId(0),
            logical: LogicalSize::new(500, 320),
            physical: PhysicalSize::new(500, 320),
        };
        app.handle_control(resize).expect("resize");
        app.handle_data(request_frame([500, 320]))
            .expect("request frame after resize");
        let mut probe = EngineProbe::default();
        drain_engine(&mut engine_scheduler, &mut probe);
        let scene = probe.scenes.pop().expect("app sent a post-resize frame");
        let mut frame = Frame::<PlatformPixel>::new(16, 16);
        scene.render(&mut frame);
        let px = frame.data[8 * 16 + 8];
        assert!(
            close(px.r(), r) && close(px.g(), g) && close(px.b(), b),
            "post-resize scene pixel {:?} != default background ({r}, {g}, {b})",
            (px.r(), px.g(), px.b()),
        );
    }

    /// PTY output, as the parser actor delivers it.
    fn pty(bytes: &[u8]) -> TerminalData {
        use crate::ansi::{AnsiParser, AnsiProcessor};
        TerminalData::Pty(AnsiProcessor::new().process_bytes(bytes))
    }

    #[test]
    fn a_device_status_request_from_the_shell_is_answered_on_the_pty() {
        let (mut app, mut writer_rx, _tx, _engine) = create_test_app();

        app.handle_data(pty(b"\x1b[6n")).expect("pty data");

        let mut probe = WriterProbe::default();
        drain_writer(&mut writer_rx, &mut probe);
        assert_eq!(probe.data, vec![b"\x1b[1;1R".to_vec()]);
    }

    #[test]
    fn a_bell_from_the_shell_rings_the_engine_bell() {
        let (mut app, _writer_rx, _tx, mut engine) = create_test_app();

        app.handle_data(pty(b"\x07")).expect("pty data");

        let mut probe = EngineProbe::default();
        drain_engine(&mut engine, &mut probe);
        assert!(matches!(
            probe.requests.as_slice(),
            [pixelflow_runtime::api::public::AppManagement::Bell]
        ));
    }

    #[test]
    fn a_title_from_the_shell_sets_the_window_title() {
        let (mut app, _writer_rx, _tx, mut engine) = create_test_app();

        app.handle_data(pty(b"\x1b]2;build: ok\x07"))
            .expect("pty data");

        let mut probe = EngineProbe::default();
        drain_engine(&mut engine, &mut probe);
        assert!(matches!(
            probe.requests.as_slice(),
            [pixelflow_runtime::api::public::AppManagement::SetTitle(title)] if title == "build: ok"
        ));
    }

    #[test]
    fn the_paste_binding_asks_the_engine_for_the_clipboard() {
        use pixelflow_runtime::input::{KeySymbol, Modifiers};
        let (mut app, _writer_rx, _tx, mut engine) = create_test_app();

        // As X11 reports Ctrl+Shift+V: the shifted keysym, and what it typed.
        app.handle_management(EngineEventManagement::KeyDown {
            key: KeySymbol::Char('V'),
            mods: Modifiers::CONTROL | Modifiers::SHIFT,
            text: Some("\u{16}".to_string()),
        })
        .expect("key down");

        let mut probe = EngineProbe::default();
        drain_engine(&mut engine, &mut probe);
        assert!(matches!(
            probe.requests.as_slice(),
            [pixelflow_runtime::api::public::AppManagement::RequestPaste(
                pixelflow_runtime::input::Selection::Clipboard
            )]
        ));
    }

    #[test]
    fn pasted_text_reaches_the_shell_bracketed_when_it_asked() {
        let (mut app, mut writer_rx, _tx, _engine) = create_test_app();

        app.handle_data(pty(b"\x1b[?2004h")).expect("pty data");
        app.handle_management(clipboard_answer(Selection::Clipboard, "ls\n"))
            .expect("paste");

        let mut probe = WriterProbe::default();
        drain_writer(&mut writer_rx, &mut probe);
        assert_eq!(probe.data, vec![b"\x1b[200~ls\n\x1b[201~".to_vec()]);
    }

    fn clipboard_answer(selection: Selection, text: &str) -> EngineEventManagement {
        EngineEventManagement::Paste {
            selection,
            text: text.to_string(),
        }
    }

    #[test]
    fn an_osc_52_query_is_answered_with_the_clipboard() {
        let (mut app, mut writer_rx, _tx, mut engine) = create_test_app();

        app.handle_data(pty(b"\x1b]52;c;?\x07")).expect("pty data");
        let mut requests = EngineProbe::default();
        drain_engine(&mut engine, &mut requests);
        assert!(matches!(
            requests.requests.as_slice(),
            [AppManagement::RequestPaste(Selection::Clipboard)]
        ));

        app.handle_management(clipboard_answer(Selection::Clipboard, "hi"))
            .expect("clipboard answer");
        let mut probe = WriterProbe::default();
        drain_writer(&mut writer_rx, &mut probe);
        assert_eq!(probe.data, vec![b"\x1b]52;c;aGk=\x1b\\".to_vec()]);
    }

    #[test]
    fn an_osc_52_query_goes_unanswered_when_clipboard_reads_are_off() {
        let mut config = Config::default();
        config.behavior.allow_clipboard_read = false;
        let (mut app, mut writer_rx, _tx, mut engine) = create_test_app_with(config);

        app.handle_data(pty(b"\x1b]52;c;?\x07")).expect("pty data");

        let mut requests = EngineProbe::default();
        drain_engine(&mut engine, &mut requests);
        assert!(
            requests.requests.is_empty(),
            "the clipboard must not be read"
        );
        let mut probe = WriterProbe::default();
        drain_writer(&mut writer_rx, &mut probe);
        assert!(probe.data.is_empty());
    }

    #[test]
    fn each_clipboard_answer_goes_to_the_read_that_asked_for_it() {
        let (mut app, mut writer_rx, _tx, _engine) = create_test_app();

        // A query of the primary selection, then a clipboard query and a
        // clipboard paste. The primary owner answers last.
        app.handle_data(pty(b"\x1b]52;p;?\x1b\\\x1b]52;c;?\x07"))
            .expect("pty data");
        app.handle_management(EngineEventManagement::KeyDown {
            key: pixelflow_runtime::input::KeySymbol::Char('V'),
            mods: pixelflow_runtime::input::Modifiers::CONTROL
                | pixelflow_runtime::input::Modifiers::SHIFT,
            text: None,
        })
        .expect("paste binding");
        for (selection, text) in [
            (Selection::Clipboard, "first"),
            (Selection::Clipboard, "second"),
            (Selection::Primary, "third"),
        ] {
            app.handle_management(clipboard_answer(selection, text))
                .expect("clipboard answer");
        }

        let mut probe = WriterProbe::default();
        drain_writer(&mut writer_rx, &mut probe);
        assert_eq!(
            probe.data,
            vec![
                b"\x1b]52;c;Zmlyc3Q=\x1b\\".to_vec(),
                b"second".to_vec(),
                b"\x1b]52;p;dGhpcmQ=\x1b\\".to_vec(),
            ]
        );
    }

    #[test]
    fn an_empty_clipboard_pastes_nothing() {
        let (mut app, mut writer_rx, _tx, _engine) = create_test_app();

        app.handle_data(pty(b"\x1b[?2004h")).expect("pty data");
        app.handle_management(clipboard_answer(Selection::Clipboard, ""))
            .expect("paste");

        let mut probe = WriterProbe::default();
        drain_writer(&mut writer_rx, &mut probe);
        assert!(probe.data.is_empty(), "no bracketed empty paste");
    }

    #[test]
    fn focus_changes_reach_the_shell_once_it_asks_for_them() {
        let (mut app, mut writer_rx, _tx, _engine) = create_test_app();

        app.handle_management(EngineEventManagement::FocusLost)
            .expect("focus lost");
        app.handle_data(pty(b"\x1b[?1004h")).expect("pty data");
        app.handle_management(EngineEventManagement::FocusGained)
            .expect("focus gained");

        let mut probe = WriterProbe::default();
        drain_writer(&mut writer_rx, &mut probe);
        assert_eq!(probe.data, vec![b"\x1b[I".to_vec()]);
    }

    #[test]
    fn the_zoom_binding_resizes_the_pty_and_the_next_frame_draws_at_the_new_size() {
        use pixelflow_runtime::input::{KeySymbol, Modifiers};
        let (mut app, mut writer_rx, _tx, mut engine) = create_test_app();
        app.handle_control(EngineEventControl::Resized {
            id: WindowId(0),
            logical: LogicalSize::new(800, 480),
            physical: PhysicalSize::new(800, 480),
        })
        .expect("resize");

        // As X11 reports Ctrl+Shift+=: the shifted keysym.
        app.handle_management(EngineEventManagement::KeyDown {
            key: KeySymbol::Char('+'),
            mods: Modifiers::CONTROL | Modifiers::SHIFT,
            text: None,
        })
        .expect("key down");

        let mut probe = WriterProbe::default();
        drain_writer(&mut writer_rx, &mut probe);
        let [initial, zoomed] = probe.resizes.as_slice() else {
            panic!(
                "expected the window resize and the zoom, got {:?}",
                probe.resizes
            );
        };
        assert!(zoomed.cols < initial.cols && zoomed.rows < initial.rows);

        // The cell buffer is sized to the zoomed grid; a program still
        // compiled for the old one would panic binding it.
        app.handle_data(request_frame([800, 480]))
            .expect("frame after zoom");
        let mut engine_probe = EngineProbe::default();
        drain_engine(&mut engine, &mut engine_probe);
        assert!(!engine_probe.scenes.is_empty(), "a zoomed frame was drawn");
    }

    #[test]
    fn a_mouse_drag_selects_and_becomes_the_primary_selection() {
        let (mut app, _writer_rx, _tx, mut engine) = create_test_app();
        app.handle_data(pty(b"hello world")).expect("pty data");

        // Default cells are 10x16 points: drag across "hello" on row 0.
        for event in [
            EngineEventManagement::MouseClick {
                button: MouseButton::Left,
                position: LogicalPoint::new(1, 1),
            },
            EngineEventManagement::MouseMove {
                position: LogicalPoint::new(41, 1),
                mods: Default::default(),
            },
            EngineEventManagement::MouseRelease {
                button: MouseButton::Left,
                position: LogicalPoint::new(41, 1),
            },
        ] {
            app.handle_management(event).expect("mouse");
        }

        let mut probe = EngineProbe::default();
        drain_engine(&mut engine, &mut probe);
        assert!(
            probe.requests.iter().any(|request| matches!(
                request,
                pixelflow_runtime::api::public::AppManagement::Copy {
                    selection: pixelflow_runtime::input::Selection::Primary,
                    text,
                } if text == "hello"
            )),
            "requests: {:?}",
            probe.requests
        );
    }

    #[test]
    fn a_middle_click_pastes_the_primary_selection_and_f11_toggles_fullscreen() {
        use pixelflow_runtime::input::{KeySymbol, Modifiers};
        let (mut app, _writer_rx, _tx, mut engine) = create_test_app();

        app.handle_management(EngineEventManagement::MouseClick {
            button: MouseButton::Middle,
            position: LogicalPoint::new(5, 5),
        })
        .expect("middle click");
        app.handle_management(EngineEventManagement::KeyDown {
            key: KeySymbol::F11,
            mods: Modifiers::empty(),
            text: None,
        })
        .expect("f11");

        let mut probe = EngineProbe::default();
        drain_engine(&mut engine, &mut probe);
        assert!(
            matches!(
                probe.requests.as_slice(),
                [
                    pixelflow_runtime::api::public::AppManagement::RequestPaste(
                        pixelflow_runtime::input::Selection::Primary
                    ),
                    pixelflow_runtime::api::public::AppManagement::ToggleFullscreen,
                ]
            ),
            "requests: {:?}",
            probe.requests
        );
    }

    /// Asserts that `incremental` (which patches only dirty rows in its cached
    /// cell buffer) produces the exact same `Option<Scene>` presence and
    /// bit-for-bit identical `Vec<f32>` cell buffer as `full` (whose cache is
    /// cleared before every build so it always repacks all rows).
    fn assert_incremental_matches_full(
        incremental: &mut TerminalApp,
        full: &mut TerminalApp,
        step: &str,
    ) {
        full.cell_buffer = None;
        let inc_scene = incremental.build_scene();
        let full_scene = full.build_scene();
        assert_eq!(
            inc_scene.is_some(),
            full_scene.is_some(),
            "build_scene Some/None mismatch at step: {step}"
        );
        if inc_scene.is_none() {
            return;
        }
        let inc_cells = &incremental
            .cell_buffer
            .as_ref()
            .expect("incremental cell_buffer populated")
            .cells;
        let full_cells = &full
            .cell_buffer
            .as_ref()
            .expect("full cell_buffer populated")
            .cells;
        assert_eq!(
            inc_cells.as_slice(),
            full_cells.as_slice(),
            "incremental cell buffer diverged from full rebuild at step: {step}"
        );
    }

    #[test]
    fn incremental_dirty_row_updates_match_full_rebuild_for_typing_cursor_selection_and_scrollback()
    {
        let (mut inc, _w1, _tx1, _e1) = create_test_app();
        let (mut full, _w2, _tx2, _e2) = create_test_app();

        // Initial blank frame.
        assert_incremental_matches_full(&mut inc, &mut full, "initial");

        // Interactive typing: single-row edit, SGR colors, wide CJK glyph (WidePrimary + WideSpacer).
        for (label, bytes) in [
            ("type ascii", b"hello world" as &[u8]),
            ("sgr colored text", b"\x1b[31;44mred on blue\x1b[0m"),
            ("wide glyph", " 中A".as_bytes()),
            ("second row", b"\r\nline two"),
            ("cursor motion up and edit", b"\x1b[1;1HZ"),
            ("cursor motion only", b"\x1b[3;5H"),
        ] {
            inc.handle_data(pty(bytes)).expect("inc pty");
            full.handle_data(pty(bytes)).expect("full pty");
            assert_incremental_matches_full(&mut inc, &mut full, label);
        }

        // Clean frame with no changes skips on both.
        assert_incremental_matches_full(&mut inc, &mut full, "clean frame");

        // Selection: start, extend, and clear.
        for (label, event) in [
            (
                "selection start",
                EngineEventManagement::MouseClick {
                    button: MouseButton::Left,
                    position: LogicalPoint::new(1, 1),
                },
            ),
            (
                "selection extend",
                EngineEventManagement::MouseMove {
                    position: LogicalPoint::new(41, 1),
                    mods: Default::default(),
                },
            ),
            (
                "selection release",
                EngineEventManagement::MouseRelease {
                    button: MouseButton::Left,
                    position: LogicalPoint::new(41, 1),
                },
            ),
        ] {
            inc.handle_management(event.clone()).expect("inc mouse");
            full.handle_management(event).expect("full mouse");
            assert_incremental_matches_full(&mut inc, &mut full, label);
        }

        // Scrollback: emit enough lines to push content into scrollback, then scroll up and back down.
        let mut flood = Vec::new();
        for i in 0..40 {
            flood.extend_from_slice(format!("scroll line {i}\r\n").as_bytes());
        }
        inc.handle_data(pty(&flood)).expect("inc flood");
        full.handle_data(pty(&flood)).expect("full flood");
        assert_incremental_matches_full(&mut inc, &mut full, "after scrollback flood");

        assert!(inc.emulator.scroll_viewport(5));
        assert!(full.emulator.scroll_viewport(5));
        assert_incremental_matches_full(&mut inc, &mut full, "scrolled up into history");

        assert!(inc.emulator.scroll_viewport(-5));
        assert!(full.emulator.scroll_viewport(-5));
        assert_incremental_matches_full(&mut inc, &mut full, "scrolled back to live screen");
    }

    #[test]
    fn incremental_cell_buffer_invalidates_and_matches_full_rebuild_on_resize_and_dpi_change() {
        let (mut inc, _w1, _tx1, _e1) = create_test_app();
        let (mut full, _w2, _tx2, _e2) = create_test_app();

        inc.handle_data(pty(b"row zero\r\nrow one"))
            .expect("inc pty");
        full.handle_data(pty(b"row zero\r\nrow one"))
            .expect("full pty");
        assert_incremental_matches_full(&mut inc, &mut full, "initial content");

        // Resize changes grid dimensions, invalidating the cached buffer.
        let resize = EngineEventControl::Resized {
            id: WindowId(0),
            logical: LogicalSize::new(500, 320),
            physical: PhysicalSize::new(500, 320),
        };
        inc.handle_control(resize.clone()).expect("inc resize");
        full.handle_control(resize).expect("full resize");
        // Compare the next dirty edit against the resized grid.
        inc.handle_data(pty(b" after resize")).expect("inc pty");
        full.handle_data(pty(b" after resize")).expect("full pty");
        assert_incremental_matches_full(&mut inc, &mut full, "after resize");

        // DPI scale change bumps atlas_generation and invalidates the cached buffer
        // even when no terminal rows are dirty.
        let gen_before = inc.atlas_generation;
        inc.set_density(2.0);
        full.set_density(2.0);
        assert_incremental_matches_full(&mut inc, &mut full, "after dpi change");
        assert_eq!(
            inc.atlas_generation,
            gen_before + 1,
            "atlas_generation must increment when DPI scale rebuilds the atlas"
        );
        assert_eq!(
            inc.cell_buffer.as_ref().unwrap().atlas_generation,
            inc.atlas_generation
        );
    }

    #[test]
    fn a_new_density_starts_an_atlas_with_no_glyph_in_it() {
        let (mut app, _writer_rx, _tx, _engine) = create_test_app();
        app.set_density(2.0);
        let height = app.atlas.size_pt();
        app.ensure_atlas(height);
        let (x, y) = app.atlas.blank_uv();
        let pitch = app.atlas.tile_px() as f32 + 2.0;
        // The last character that startup warms gets the first free slot.
        let app: &mut TerminalApp = &mut app;
        let origin = app.atlas.uv(&app.loaded_font.font(), '~');
        assert_eq!(origin, (x + pitch, y));
    }

    #[test]
    fn consecutive_single_row_edits_reuse_arc_when_prior_frame_dropped_and_cow_when_held() {
        let (mut app, _writer_rx, _tx, _engine) = create_test_app();

        // First frame populates the cache.
        app.handle_data(pty(b"hello")).expect("pty 0");
        let frame0 = app.build_scene().expect("frame 0");
        let ptr0 = Arc::clone(&app.cell_buffer.as_ref().unwrap().cells);
        drop(frame0);
        // Drop our local clone after capturing ptr0? Keep a raw pointer instead so
        // `cached.cells` has strong_count == 1 when the next build_scene runs.
        let raw_ptr0 = Arc::as_ptr(&ptr0);
        drop(ptr0);

        // Second single-row edit with previous frame dropped: must reuse the exact same Arc allocation.
        app.handle_data(pty(b"\x1b[1;1HX")).expect("pty 1");
        let frame1 = app.build_scene().expect("frame 1");
        let ptr1 = Arc::clone(&app.cell_buffer.as_ref().unwrap().cells);
        assert_eq!(
            Arc::as_ptr(&ptr1),
            raw_ptr0,
            "single-row edit with dropped previous frame must reuse Arc<Vec<f32>> in place"
        );
        let raw_ptr1 = Arc::as_ptr(&ptr1);
        let snapshot1 = (*ptr1).clone();

        // Third single-row edit while `frame1` (and `ptr1`) are STILL HELD:
        // Arc::make_mut must clone-on-write so the in-flight frame stays immutable.
        app.handle_data(pty(b"\x1b[1;1HY")).expect("pty 2");
        let frame2 = app.build_scene().expect("frame 2");
        let ptr2 = Arc::clone(&app.cell_buffer.as_ref().unwrap().cells);
        assert!(
            !Arc::ptr_eq(&ptr1, &ptr2),
            "edit while prior frame is still held must CoW into a fresh Arc"
        );
        assert_eq!(
            *ptr1, snapshot1,
            "in-flight frame's cell buffer must remain unmodified after CoW"
        );
        assert_ne!(
            *ptr2, snapshot1,
            "new frame's cell buffer must reflect the edited row"
        );

        // Drop all references to frame1 and frame2, then do another edit:
        // must reuse ptr2's Arc allocation in place (Arc::ptr_eq).
        let raw_ptr2 = Arc::as_ptr(&ptr2);
        drop(ptr1);
        drop(frame1);
        drop(ptr2);
        drop(frame2);
        assert_ne!(raw_ptr1, raw_ptr2);

        app.handle_data(pty(b"\x1b[1;1HZ")).expect("pty 3");
        let frame3 = app.build_scene().expect("frame 3");
        let ptr3 = Arc::clone(&app.cell_buffer.as_ref().unwrap().cells);
        assert_eq!(
            Arc::as_ptr(&ptr3),
            raw_ptr2,
            "subsequent single-row edit after prior frame drops must reuse Arc<Vec<f32>>"
        );
        drop(ptr3);
        drop(frame3);
    }
    #[test]
    fn it_should_deduplicate_mode_1003_hover_motion_within_the_same_cell() {
        let (mut app, mut writer_rx, _, _scheduler) = create_test_app();
        // Enable DEC mode 1003 (any-event motion) + SGR mode 1006.
        app.handle_data(pty(b"\x1b[?1003h\x1b[?1006h"))
            .expect("enable mode 1003 + 1006");

        // Default cell size is 10x16: (10..20, 16..32) all map to cell (1, 1).
        for (x, y) in [(10, 16), (11, 16), (15, 24), (19, 31)] {
            app.handle_management(EngineEventManagement::MouseMove {
                position: LogicalPoint::new(x, y),
                mods: Modifiers::empty(),
            })
            .expect("hover in cell (1, 1)");
        }

        // Move into cell (2, 1) and wiggle inside it.
        for (x, y) in [(20, 16), (25, 20)] {
            app.handle_management(EngineEventManagement::MouseMove {
                position: LogicalPoint::new(x, y),
                mods: Modifiers::empty(),
            })
            .expect("hover in cell (2, 1)");
        }

        // Return to cell (1, 1) — cell changed, so it must report again.
        app.handle_management(EngineEventManagement::MouseMove {
            position: LogicalPoint::new(12, 18),
            mods: Modifiers::empty(),
        })
        .expect("hover back in cell (1, 1)");

        let mut probe = WriterProbe::default();
        drain_writer(&mut writer_rx, &mut probe);
        assert_eq!(
            probe.data,
            vec![
                b"\x1b[<35;2;2M".to_vec(),
                b"\x1b[<35;3;2M".to_vec(),
                b"\x1b[<35;2;2M".to_vec(),
            ]
        );
    }

    #[test]
    fn it_should_deduplicate_mode_1002_drag_motion_and_reset_when_inactive() {
        let (mut app, mut writer_rx, _, _scheduler) = create_test_app();
        // Enable DEC mode 1002 (button-event motion) + SGR mode 1006.
        app.handle_data(pty(b"\x1b[?1002h\x1b[?1006h"))
            .expect("enable mode 1002 + 1006");

        // Press at cell (1, 1), wiggle inside (1, 1) (suppressed), drag to (2, 1),
        // wiggle inside (2, 1) (suppressed), release at (2, 1), and click again at (2, 1).
        for event in [
            EngineEventManagement::MouseClick {
                button: MouseButton::Left,
                position: LogicalPoint::new(10, 16),
            },
            EngineEventManagement::MouseMove {
                position: LogicalPoint::new(15, 20),
                mods: Modifiers::empty(),
            },
            EngineEventManagement::MouseMove {
                position: LogicalPoint::new(20, 16),
                mods: Modifiers::empty(),
            },
            EngineEventManagement::MouseMove {
                position: LogicalPoint::new(25, 20),
                mods: Modifiers::empty(),
            },
            EngineEventManagement::MouseRelease {
                button: MouseButton::Left,
                position: LogicalPoint::new(25, 20),
            },
            EngineEventManagement::MouseClick {
                button: MouseButton::Left,
                position: LogicalPoint::new(25, 20),
            },
            EngineEventManagement::MouseRelease {
                button: MouseButton::Left,
                position: LogicalPoint::new(25, 20),
            },
        ] {
            app.handle_management(event).expect("mouse event");
        }

        // Disable mode 1002, move while inactive (clears last_mouse_cell), then
        // re-enable mode 1003 and move at the same cell (2, 1): must report.
        app.handle_data(pty(b"\x1b[?1002l"))
            .expect("disable mode 1002");
        app.handle_management(EngineEventManagement::MouseMove {
            position: LogicalPoint::new(25, 20),
            mods: Modifiers::empty(),
        })
        .expect("idle move");
        app.handle_data(pty(b"\x1b[?1003h"))
            .expect("enable mode 1003");
        app.handle_management(EngineEventManagement::MouseMove {
            position: LogicalPoint::new(25, 20),
            mods: Modifiers::empty(),
        })
        .expect("first hover in new session");

        let mut probe = WriterProbe::default();
        drain_writer(&mut writer_rx, &mut probe);
        assert_eq!(
            probe.data,
            vec![
                b"\x1b[<0;2;2M".to_vec(),
                b"\x1b[<32;3;2M".to_vec(),
                b"\x1b[<0;3;2m".to_vec(),
                b"\x1b[<0;3;2M".to_vec(),
                b"\x1b[<0;3;2m".to_vec(),
                b"\x1b[<35;3;2M".to_vec(),
            ]
        );
    }

    #[test]
    fn clean_frame_resizes_even_when_grid_dimensions_hold() {
        use pixelflow_graphics::render::{Frame, color::PlatformPixel};
        let (mut app, _writer_rx, _tx, _engine) = create_test_app();
        app.frame_px = Some(PhysicalSize::new(800, 480));
        drop(app.build_scene().expect("initial frame"));
        assert!(app.build_scene().is_none());
        app.frame_px = Some(PhysicalSize::new(801, 480));
        let resized = app.build_scene().expect("new frame extent");
        resized.render(&mut Frame::<PlatformPixel>::new(801, 480));
        assert!(app.build_scene().is_none());
    }

    #[test]
    fn device_frame_preserves_exact_physical_bounds_across_scales() {
        let (mut app, _writer_rx, _tx, _engine) = create_test_app();
        assert_eq!(app.device_frame(), None);

        // Fractional DPI (1.25x, 1.5x) and integer DPI (1.0x, 2.0x):
        // physical sizes that are not exact multiples of scale must be
        // preserved verbatim without re-deriving logical * scale.
        for (scale, physical) in [
            (1.0, PhysicalSize::new(800, 600)),
            (1.25, PhysicalSize::new(1001, 751)),
            (1.5, PhysicalSize::new(1201, 901)),
            (2.0, PhysicalSize::new(1600, 1200)),
        ] {
            let logical = physical.to_logical(scale);
            app.handle_control(EngineEventControl::WindowCreated {
                id: WindowId::PRIMARY,
                logical,
                physical,
                scale,
            })
            .expect("window created");
            assert_eq!(
                app.device_frame(),
                Some(physical),
                "scale={scale}: device_frame must return exact physical size"
            );
        }
    }

    #[test]
    fn hidpi_2x_window_renders_full_grid_without_clipping() {
        use pixelflow_graphics::render::{Frame, color::PlatformPixel};
        let (mut app, _writer_rx, _tx, mut engine) = create_test_app();

        // 80x24 grid with 10x16 logical cells = 800x384 logical, 1600x768 physical at 2.0x.
        let logical = LogicalSize::new(800, 384);
        let physical = logical.to_physical(2.0);
        assert_eq!((physical.width(), physical.height()), (1600, 768));

        app.handle_control(EngineEventControl::WindowCreated {
            id: WindowId::PRIMARY,
            logical,
            physical,
            scale: 2.0,
        })
        .expect("window created");

        // Drain the initial blank frame.
        let mut probe = EngineProbe::default();
        drain_engine(&mut engine, &mut probe);
        probe.scenes.clear();

        // Write a bright foreground block glyph at bottom-right cell (row 24, col 80, 1-based).
        app.handle_data(pty(b"\x1b[24;80H\x1b[97m#"))
            .expect("write bottom-right cell");

        let now = std::time::Instant::now();
        app.handle_data(TerminalData::Engine(EngineEventData::RequestFrame {
            target: FrameTarget {
                surface: pixelflow_runtime::display::messages::Surface {
                    id: WindowId::PRIMARY,
                    logical,
                    physical,
                    scale: 2.0,
                },
                generation: Generation::NONE.next(),
            },
            timestamp: now,
            target_timestamp: now,
            refresh_interval: std::time::Duration::from_millis(16),
        }))
        .expect("request frame");

        drain_engine(&mut engine, &mut probe);
        let scene = probe.scenes.pop().expect("rendered 2x scene");
        let mut frame = Frame::<PlatformPixel>::new(physical.width(), physical.height());
        scene.render(&mut frame);

        // Background color sample at top-left empty cell (0, 0) -> physical (2, 2).
        let bg = frame.data[2 * frame.pitch() + 2];
        // Bottom-right cell (79, 23) occupies physical x in [1580..1600), y in [736..768).
        // If clipped to logical 800x384, this entire region would be empty/background.
        let mut non_bg_pixels = 0usize;
        for y in 736..768 {
            for x in 1580..1600 {
                if frame.data[y * frame.pitch() + x] != bg {
                    non_bg_pixels += 1;
                }
            }
        }
        assert!(
            non_bg_pixels > 0,
            "bottom-right cell at 2x physical bounds [1580..1600, 736..768) must not be clipped"
        );
    }

    #[test]
    fn hidpi_pointer_events_target_correct_cells_for_selection_and_mouse_tracking() {
        let (mut app, mut writer_rx, _tx, mut engine) = create_test_app();
        app.handle_data(pty(b"0123456789")).expect("pty data");

        // Logical x=10..19 -> cell col 1 ('1'); logical x=40..49 -> cell col 4 ('4').
        let start = LogicalPoint::new(10, 0);
        let end = LogicalPoint::new(40, 0);
        for event in [
            EngineEventManagement::MouseClick {
                button: MouseButton::Left,
                position: start,
            },
            EngineEventManagement::MouseMove {
                position: end,
                mods: Modifiers::empty(),
            },
            EngineEventManagement::MouseRelease {
                button: MouseButton::Left,
                position: end,
            },
        ] {
            app.handle_management(event).expect("mouse drag");
        }

        let mut engine_probe = EngineProbe::default();
        drain_engine(&mut engine, &mut engine_probe);
        assert!(
            engine_probe.requests.iter().any(|r| matches!(
                r,
                AppManagement::Copy {
                    selection: Selection::Primary,
                    text,
                } if text == "1234"
            )),
            "expected '1234' selected via logical pointer coordinates, got {:?}",
            engine_probe.requests
        );

        // Enable SGR mouse tracking and test cell (3, 2) at logical (30, 32).
        app.handle_data(pty(b"\x1b[?1000h\x1b[?1006h"))
            .expect("enable mouse tracking");
        let click = LogicalPoint::new(30, 32);
        app.handle_management(EngineEventManagement::MouseClick {
            button: MouseButton::Left,
            position: click,
        })
        .expect("mouse click");

        let mut writer_probe = WriterProbe::default();
        drain_writer(&mut writer_rx, &mut writer_probe);
        // SGR coordinates are 1-based: col 3 -> 4, row 2 -> 3.
        assert_eq!(writer_probe.data, vec![b"\x1b[<0;4;3M".to_vec()]);
    }

    #[test]
    fn clamped_origin_drag_extends_selection_to_column_zero_and_reports_sgr_origin() {
        let (mut app, mut writer_rx, _tx, mut engine) = create_test_app();
        app.handle_data(pty(b"0123456789")).expect("pty data");

        // Platform drivers clamp negative pointer coordinates to LogicalPoint::new(0, 0)
        // at the driver boundary (covered by driver event tests in pixelflow-runtime).
        // Verify that dragging from col 4 ('4') to the clamped origin selects through col 0.
        for event in [
            EngineEventManagement::MouseClick {
                button: MouseButton::Left,
                position: LogicalPoint::new(45, 5),
            },
            EngineEventManagement::MouseMove {
                position: LogicalPoint::new(0, 0),
                mods: Modifiers::empty(),
            },
            EngineEventManagement::MouseRelease {
                button: MouseButton::Left,
                position: LogicalPoint::new(0, 0),
            },
        ] {
            app.handle_management(event).expect("drag past edge");
        }

        let mut engine_probe = EngineProbe::default();
        drain_engine(&mut engine, &mut engine_probe);
        assert!(
            engine_probe.requests.iter().any(|r| matches!(
                r,
                AppManagement::Copy {
                    selection: Selection::Primary,
                    text,
                } if text == "01234"
            )),
            "dragging past the left edge must extend selection to column 0 ('01234'), got {:?}",
            engine_probe.requests
        );

        // With SGR button-event mouse tracking enabled, a drag clamped to (0, 0)
        // reports column 1, row 1 (1-based) rather than saturating to the far right.
        app.handle_data(pty(b"\x1b[?1002h\x1b[?1006h"))
            .expect("enable button-event mouse tracking");
        app.handle_management(EngineEventManagement::MouseClick {
            button: MouseButton::Left,
            position: LogicalPoint::new(45, 5),
        })
        .expect("press");
        app.handle_management(EngineEventManagement::MouseMove {
            position: LogicalPoint::new(0, 0),
            mods: Modifiers::empty(),
        })
        .expect("drag to clamped origin");

        let mut writer_probe = WriterProbe::default();
        drain_writer(&mut writer_rx, &mut writer_probe);
        assert_eq!(
            writer_probe.data,
            vec![b"\x1b[<0;5;1M".to_vec(), b"\x1b[<32;1;1M".to_vec()]
        );
    }

    #[test]
    #[should_panic(expected = "the PTY writer is gone while the engine runs")]
    fn it_should_stop_when_input_cannot_reach_a_pty_writer_that_should_be_running() {
        let (mut app, writer_rx, _tx, _engine) = create_test_app();
        drop(writer_rx);

        app.write_pty(b"typed".to_vec());
        app.flush();
    }

    /// `main` drops the PTY troupe when the engine troupe returns, which can
    /// be before this app has read its `CloseRequested`.
    #[test]
    fn it_should_begin_closing_when_input_finds_both_the_engine_and_the_writer_shut_down() {
        let (mut app, writer_rx, tx, engine) = create_test_app();
        drop(tx);
        drop(engine);
        drop(writer_rx);
        assert_eq!(app.wiring.life(), Life::Running, "no close was announced");

        app.handle_management(EngineEventManagement::KeyDown {
            key: KeySymbol::Char('a'),
            mods: Modifiers::empty(),
            text: Some("a".to_string()),
        })
        .expect("a key typed as the window closes is not a failure");

        assert_eq!(app.wiring.life(), Life::Closing);
        app.resize_pty(100, 50);
        app.flush();
    }

    #[test]
    #[should_panic(expected = "the PTY writer is gone while the engine runs")]
    fn it_should_stop_when_a_control_lane_resize_cannot_reach_the_pty_writer() {
        let (mut app, writer_rx, _tx, _engine) = create_test_app();
        drop(writer_rx);

        // Default cells are 10x16, so this is a change of grid and a PTY resize.
        app.handle_control(EngineEventControl::Resized {
            id: WindowId(0),
            logical: LogicalSize::new(1000, 800),
            physical: PhysicalSize::new(1000, 800),
        })
        .expect("unreachable: the send panics first");
    }

    #[test]
    fn it_should_let_sends_to_a_stopped_writer_go_once_the_close_was_announced() {
        let (mut app, mut writer_rx, _tx, _engine) = create_test_app();

        app.handle_control(EngineEventControl::CloseRequested)
            .expect("close handled");
        assert_eq!(app.wiring.life(), Life::Closing);
        let mut probe = WriterProbe::default();
        assert!(
            (0..4).any(|_| writer_rx.poll_once(&mut probe)),
            "closing shuts the PTY writer down"
        );
        drop(writer_rx);
        // The writer is gone now; a second announcement must not ask again.
        app.handle_control(EngineEventControl::CloseRequested)
            .expect("a repeated close is handled");

        app.write_pty(b"typed while closing".to_vec());
        app.resize_pty(100, 50);
        app.flush();
    }

    #[test]
    fn it_should_begin_closing_when_it_finds_the_engine_has_shut_down() {
        let (mut app, _writer_rx, tx, engine) = create_test_app();
        drop(tx);
        drop(engine);

        app.request_engine(AppManagement::Bell);
        app.flush();

        assert_eq!(
            app.wiring.life(),
            Life::Closing,
            "a disconnected engine is how the app learns the terminal is closing"
        );
    }
}
