//! The engine routes platform observations to the application and consumes its replies.
//! The platform owns pacing and frame credits. The coordinator owns render scheduling.
//! EngineHandler delivers each returned word and manages application registration.

use crate::api::private::{EngineControl, EngineData};
use crate::api::public::{
    AppData, AppManagement, EngineEvent, EngineEventControl, EngineEventData,
    EngineEventManagement, WindowId,
};
use crate::coordinator_node::CoordinatorData;
use crate::display::messages::{DisplayControl, DisplayEvent, DisplayMgmt};
use crate::vsync_actor::VsyncCommand;
use actor_scheduler::HandlerError;
use actor_scheduler::mealy::Transducer;

/// One optional slot per downstream edge. Default (all `None`, `quit: false`) is the silent
/// step — most inputs move state without telling any peer.
#[derive(Default)]
pub(crate) struct EngineOut {
    pub(crate) app: Option<EngineEvent>,
    pub(crate) driver_control: Option<DisplayControl>,
    pub(crate) driver_mgmt: Option<DisplayMgmt>,

    /// → the render coordinator's data lane (`coordinator_node.rs`). Replaces the old
    /// `renderer`/`driver_data`/`vsync_data` ports outright: this type relays a decision, the
    /// coordinator makes it and owns the ports those decisions used to ride.
    pub(crate) coordinator: Option<CoordinatorData>,
    /// Run the shutdown cascade: the green host (vsync + the coordinator node it also runs),
    /// the renderer forwarder, app-drop, driver, self.
    pub(crate) quit: bool,
}

/// Pure engine mediator: the app/driver/vsync relay decisions, with no actor handle or channel
/// in it. No self-port — retries of a dropped `RequestWindow` are the coordinator's own concern
/// now, not this type's.
pub(crate) struct EngineCore;

impl EngineCore {
    pub(crate) fn new() -> Self {
        Self
    }

    fn step_app_data(&mut self, app_data: AppData, out: &mut EngineOut) {
        match app_data {
            AppData::RenderFrame { target, scene } => {
                out.driver_control = Some(DisplayControl::Pacing(VsyncCommand::ReturnToken));
                out.coordinator = Some(CoordinatorData::SubmitFor(target.generation, scene));
            }
            AppData::RenderSurface(scene) => {
                log::debug!("Engine: Received RenderSurface from app");
                // The app has provided its compute graph, so permit VSync to request another
                // frame without waiting for rasterization to finish.
                out.driver_control = Some(DisplayControl::Pacing(VsyncCommand::ReturnToken));
                out.coordinator = Some(CoordinatorData::Submit(scene));
            }
            AppData::Skipped => {
                // App says nothing to render - return token anyway
                out.driver_control = Some(DisplayControl::Pacing(VsyncCommand::ReturnToken));
            }
        }
    }

    fn step_driver_event(&mut self, event: DisplayEvent, out: &mut EngineOut) {
        match event {
            // Geometry is observable before a frame pool is needed.
            DisplayEvent::WindowCreated { surface } => {
                log::debug!(
                    "Relaying WindowCreated: id={}, {}x{}, scale={}",
                    surface.id.0,
                    surface.width_px,
                    surface.height_px,
                    surface.scale
                );

                out.coordinator = Some(CoordinatorData::Advance);
                out.app = Some(EngineEvent::Control(EngineEventControl::WindowCreated {
                    id: surface.id,
                    width_px: surface.width_px,
                    height_px: surface.height_px,
                    frame_extent: [surface.frame_width, surface.frame_height],
                    scale: surface.scale,
                }));
            }
            DisplayEvent::Resized { surface } => {
                log::debug!(
                    "Relaying Resized: id={}, {}x{}",
                    surface.id.0,
                    surface.width_px,
                    surface.height_px
                );

                out.coordinator = Some(CoordinatorData::Resized([
                    surface.frame_width,
                    surface.frame_height,
                ]));
                out.app = Some(EngineEvent::Control(EngineEventControl::Resized {
                    id: surface.id,
                    width_px: surface.width_px,
                    height_px: surface.height_px,
                    frame_extent: [surface.frame_width, surface.frame_height],
                }));
            }
            DisplayEvent::Key {
                symbol,
                modifiers,
                text,
                ..
            } => {
                out.app = Some(EngineEvent::Management(EngineEventManagement::KeyDown {
                    key: symbol,
                    mods: modifiers,
                    text,
                }));
            }
            DisplayEvent::MouseButtonPress { button, x, y, .. } => {
                out.app = Some(EngineEvent::Management(EngineEventManagement::MouseClick {
                    x: x as u32,
                    y: y as u32,
                    button,
                }));
            }
            DisplayEvent::MouseButtonRelease { button, x, y, .. } => {
                out.app = Some(EngineEvent::Management(
                    EngineEventManagement::MouseRelease {
                        x: x as u32,
                        y: y as u32,
                        button,
                    },
                ));
            }
            DisplayEvent::MouseMove {
                x, y, modifiers, ..
            } => {
                out.app = Some(EngineEvent::Management(EngineEventManagement::MouseMove {
                    x: x as u32,
                    y: y as u32,
                    mods: modifiers,
                }));
            }
            DisplayEvent::MouseScroll {
                dx,
                dy,
                x,
                y,
                modifiers,
                ..
            } => {
                out.app = Some(EngineEvent::Management(
                    EngineEventManagement::MouseScroll {
                        x: x as u32,
                        y: y as u32,
                        dx,
                        dy,
                        mods: modifiers,
                    },
                ));
            }
            DisplayEvent::CloseRequested { .. } => {
                log::debug!("Close requested");
                // Notify the app, then the shell drops the handle as part of the shutdown
                // cascade `quit` triggers — cleanup goes in the app's Drop impl.
                out.app = Some(EngineEvent::Control(EngineEventControl::CloseRequested));
                out.quit = true;
            }
            DisplayEvent::FocusGained { .. } => {
                out.app = Some(EngineEvent::Management(EngineEventManagement::FocusGained));
            }
            DisplayEvent::FocusLost { .. } => {
                out.app = Some(EngineEvent::Management(EngineEventManagement::FocusLost));
            }
            DisplayEvent::PasteData { selection, text } => {
                out.app = Some(EngineEvent::Management(EngineEventManagement::Paste {
                    selection,
                    text,
                }));
            }
            DisplayEvent::ScaleChanged { id, scale } => {
                log::debug!("Relaying ScaleChanged: id={}, scale={}", id.0, scale);
                out.app = Some(EngineEvent::Control(EngineEventControl::ScaleChanged {
                    id,
                    scale,
                }));
            }
            DisplayEvent::AudioDevices { devices } => {
                out.app = Some(EngineEvent::Management(
                    EngineEventManagement::AudioDevices(devices),
                ));
            }
            DisplayEvent::SinkCreated { surface } => {
                log::debug!(
                    "SinkCreated: id={}, frames={}, channels={}, rate={}",
                    surface.id.0,
                    surface.frame_width,
                    surface.frame_height,
                    surface.scale
                );
            }
        }
    }
}

pub(crate) enum EngineInput {
    Event(EngineData),
    Command(EngineControl),
    Application(AppManagement),
}
impl Transducer for EngineCore {
    type Input = EngineInput;
    type Output = EngineOut;
    fn step(&mut self, input: Self::Input) -> Result<Self::Output, HandlerError> {
        match input {
            EngineInput::Event(msg) => self.data(msg),
            EngineInput::Command(msg) => self.control(msg),
            EngineInput::Application(msg) => self.management(msg),
        }
    }
}
impl EngineCore {
    fn data(&mut self, data: EngineData) -> Result<EngineOut, HandlerError> {
        let mut out = EngineOut::default();
        match data {
            EngineData::FromApp(app_data) => self.step_app_data(app_data, &mut out),
            EngineData::FromDriver(event) => self.step_driver_event(event, &mut out),
            EngineData::VSync {
                target,
                timestamp,
                target_timestamp,
                refresh_interval,
            } => {
                // The platform consumed a frame credit before issuing this request.
                out.app = Some(EngineEvent::Data(EngineEventData::RequestFrame {
                    target,
                    timestamp,
                    target_timestamp,
                    refresh_interval,
                }));

                // The tick is also what retries a request the coordinator dropped in transit.
                out.coordinator = Some(CoordinatorData::Advance);
            }
            EngineData::WindowGranted(window) => {
                out.coordinator = Some(CoordinatorData::Granted(window));
            }
        }
        Ok(out)
    }

    fn control(&mut self, ctrl: EngineControl) -> Result<EngineOut, HandlerError> {
        let mut out = EngineOut::default();
        match ctrl {
            EngineControl::Quit => out.quit = true,
            EngineControl::UpdateRefreshRate(rr) => {
                out.driver_control =
                    Some(DisplayControl::Pacing(VsyncCommand::UpdateRefreshRate(rr)));
            }
            // Handle-carrying: the shell intercepts this before the core ever sees it, since a
            // pure core has no field to hold the handle in. Only the type split arriving with
            // the port/wiring phase removes this arm.
            EngineControl::GreenReady(..) => {
                unreachable!("handled by the engine shell")
            }
        }
        Ok(out)
    }

    fn management(&mut self, mgmt: AppManagement) -> Result<EngineOut, HandlerError> {
        let mut out = EngineOut::default();
        match mgmt {
            // Handle-carrying / bootstrap messages: the shell intercepts these before the core
            // ever sees them, since a pure core has no field to hold a handle or an `Arc<dyn
            // Application>` in. Only the type split arriving with the port/wiring phase removes
            // these arms.
            AppManagement::Configure(_) => {
                unreachable!("handled by the engine shell")
            }
            AppManagement::RegisterApp(_) | AppManagement::RegisterMachine(_) => {
                unreachable!("handled by the engine shell")
            }
            AppManagement::SetTitle(title) => {
                out.driver_control = Some(DisplayControl::SetTitle {
                    id: WindowId::PRIMARY,
                    title,
                });
            }
            AppManagement::ResizeRequest(width, height) => {
                out.driver_control = Some(DisplayControl::SetSize {
                    id: WindowId::PRIMARY,
                    width,
                    height,
                });
            }
            AppManagement::Copy { selection, text } => {
                out.driver_control = Some(DisplayControl::Copy { selection, text });
            }
            AppManagement::RequestPaste(selection) => {
                out.driver_control = Some(DisplayControl::RequestPaste { selection });
            }
            AppManagement::ToggleFullscreen => {
                out.driver_control = Some(DisplayControl::ToggleFullscreen {
                    id: WindowId::PRIMARY,
                });
            }
            AppManagement::Bell => {
                out.driver_control = Some(DisplayControl::Bell);
            }
            AppManagement::SetCursorIcon(icon) => {
                out.driver_control = Some(DisplayControl::SetCursor {
                    id: WindowId::PRIMARY,
                    cursor: icon,
                });
            }
            AppManagement::CreateWindow(descriptor) => {
                // Engine assigns the window ID (for now, just use PRIMARY for single window)
                let id = WindowId::PRIMARY;
                log::info!(
                    "Relaying CreateWindow request: assigning id={}, {}x{} \"{}\"",
                    id.0,
                    descriptor.width,
                    descriptor.height,
                    descriptor.title
                );
                out.driver_mgmt = Some(DisplayMgmt::Create {
                    settings: descriptor,
                });
            }
            AppManagement::CreateSink(settings) => {
                out.driver_mgmt = Some(DisplayMgmt::CreateSink { settings });
            }
            AppManagement::RequestAudioDevices => {
                out.driver_mgmt = Some(DisplayMgmt::RequestAudioDevices);
            }
            AppManagement::DestroySink(id) => {
                out.driver_mgmt = Some(DisplayMgmt::Destroy { id });
            }
            AppManagement::Quit => out.quit = true,
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    //! `EngineCore` in isolation — no handles, no threads, no scheduler. Mirrors
    //! `vsync_actor.rs`'s `mod tests` for `VsyncCore` and `coordinator_node.rs`'s `mod tests`
    //! for `CoordinatorCore`.
    //!
    //! What used to live here and doesn't any more: everything about the render protocol itself
    //! (request/render/present, resize races, `holds_buffer`) — that is `CoordinatorCore`'s
    //! contract now, pinned in `coordinator_node.rs`. What is left is the relay: does the right
    //! input produce the right `CoordinatorData` on the `coordinator` port.

    use super::*;
    use crate::api::public::{AudioDevice, SinkDescriptor};
    use crate::display::messages::{Generation, Surface, Window, WindowMeta};
    use crate::input::{Modifiers, MouseButton};
    use std::time::{Duration, Instant};

    /// The lattice the fixture scene is compiled for. These tests never bake
    /// it — they assert which port fired, not what reached a buffer — so it
    /// only has to be a legal frame; the windows they grant are this size.
    const FIXTURE_FRAME: [u32; 2] = [100, 100];

    /// A constant black scene — these tests care about which port fires, not what is drawn.
    fn manifold() -> pixelflow_graphics::render::scene::Scene {
        crate::testing::black_scene(FIXTURE_FRAME)
    }

    fn surface(width_px: u32, height_px: u32) -> Surface {
        Surface {
            id: WindowId(1),
            width_px,
            height_px,
            frame_width: width_px,
            frame_height: height_px,
            scale: 1.0,
        }
    }

    fn window(meta_size: (u32, u32)) -> Window {
        Window::rejoin(
            crate::testing::frame(meta_size.0, meta_size.1),
            WindowMeta {
                id: WindowId(1),
                width_px: meta_size.0,
                height_px: meta_size.1,
                scale: 1.0,
                generation: Generation::NONE,
            },
        )
    }

    #[test]
    fn a_vsync_tick_requests_a_frame_from_the_app_and_nudges_the_coordinator() {
        let mut core = EngineCore::new();
        let out = core
            .step(EngineInput::Event(EngineData::VSync {
                target: crate::display::messages::FrameTarget {
                    surface: crate::display::messages::Surface {
                        id: crate::display::messages::WindowId::PRIMARY,
                        width_px: 800,
                        height_px: 600,
                        frame_width: 800,
                        frame_height: 600,
                        scale: 1.,
                    },
                    generation: crate::display::messages::Generation::NONE.next(),
                },
                timestamp: Instant::now(),
                target_timestamp: Instant::now(),
                refresh_interval: Duration::from_millis(16),
            }))
            .unwrap();

        assert!(
            matches!(
                out.app,
                Some(EngineEvent::Data(EngineEventData::RequestFrame { .. }))
            ),
            "every tick must ask the app for a frame"
        );
        assert!(
            matches!(out.coordinator, Some(CoordinatorData::Advance)),
            "every tick must also nudge the coordinator, in case a request was lost in transit"
        );
    }

    #[test]
    fn render_surface_returns_the_vsync_token_and_submits_to_the_coordinator() {
        let mut core = EngineCore::new();
        let out = core
            .step(EngineInput::Event(EngineData::FromApp(
                AppData::RenderSurface(manifold()),
            )))
            .unwrap();

        assert!(
            matches!(
                out.driver_control,
                Some(DisplayControl::Pacing(VsyncCommand::ReturnToken))
            ),
            "submitting a scene must release the token so vsync can ask again"
        );
        assert!(
            matches!(out.coordinator, Some(CoordinatorData::Submit(_))),
            "a new scene must be forwarded to the coordinator"
        );
    }

    #[test]
    fn a_paste_request_names_its_selection_to_the_driver() {
        let mut core = EngineCore::new();
        let out = core
            .step(EngineInput::Application(AppManagement::RequestPaste(
                crate::input::Selection::Primary,
            )))
            .unwrap();

        assert!(matches!(
            out.driver_control,
            Some(DisplayControl::RequestPaste {
                selection: crate::input::Selection::Primary
            })
        ));
    }

    #[test]
    fn a_paste_answer_reaches_the_app_with_its_selection() {
        let mut core = EngineCore::new();
        let out = core
            .step(EngineInput::Event(EngineData::FromDriver(
                DisplayEvent::PasteData {
                    selection: crate::input::Selection::Primary,
                    text: "picked".to_string(),
                },
            )))
            .unwrap();

        match out.app {
            Some(EngineEvent::Management(EngineEventManagement::Paste { selection, text })) => {
                assert_eq!(selection, crate::input::Selection::Primary);
                assert_eq!(text, "picked");
            }
            other => panic!("expected the paste answer, got {other:?}"),
        }
    }

    #[test]
    fn a_fullscreen_request_toggles_the_primary_window() {
        let mut core = EngineCore::new();
        let out = core
            .step(EngineInput::Application(AppManagement::ToggleFullscreen))
            .unwrap();

        assert!(matches!(
            out.driver_control,
            Some(DisplayControl::ToggleFullscreen {
                id: WindowId::PRIMARY
            })
        ));
    }

    #[test]
    fn audio_sinks_open_and_close_by_message() {
        const HEADPHONES: WindowId = WindowId(2);
        let mut core = EngineCore::new();
        let out = core
            .step(EngineInput::Application(AppManagement::RequestAudioDevices))
            .unwrap();
        assert!(matches!(
            out.driver_mgmt,
            Some(DisplayMgmt::RequestAudioDevices)
        ));
        let offered = AudioDevice {
            name: "hw:1".into(),
            label: "Headphones".into(),
        };
        let out = core
            .step(EngineInput::Event(EngineData::FromDriver(
                DisplayEvent::AudioDevices {
                    devices: vec![offered.clone()],
                },
            )))
            .unwrap();
        let Some(EngineEvent::Management(EngineEventManagement::AudioDevices(devices))) = out.app
        else {
            panic!("the application was not told its devices");
        };
        assert_eq!(devices, [offered]);
        assert_eq!(devices[0].label(), "Headphones");
        assert!(!format!("{devices:?}").contains("hw:1"));

        let scene = std::sync::Arc::new(crate::audio::AudioScene::default());
        let out = core
            .step(EngineInput::Application(AppManagement::CreateSink(
                SinkDescriptor {
                    id: HEADPHONES,
                    device: devices.first().cloned(),
                    scene: scene.clone(),
                },
            )))
            .unwrap();
        let Some(DisplayMgmt::CreateSink { settings }) = out.driver_mgmt else {
            panic!("the driver was not asked to open the sink");
        };
        assert_eq!(settings.id, HEADPHONES);
        assert_eq!(settings.device.as_ref(), devices.first());
        assert!(std::sync::Arc::ptr_eq(&settings.scene, &scene));

        let out = core
            .step(EngineInput::Application(AppManagement::DestroySink(
                HEADPHONES,
            )))
            .unwrap();
        assert!(matches!(
            out.driver_mgmt,
            Some(DisplayMgmt::Destroy { id: HEADPHONES })
        ));
    }

    #[test]
    fn an_app_bell_rings_the_driver_bell() {
        let mut core = EngineCore::new();
        let out = core
            .step(EngineInput::Application(AppManagement::Bell))
            .unwrap();

        assert!(matches!(out.driver_control, Some(DisplayControl::Bell)));
    }

    #[test]
    fn skipped_frame_returns_the_token_without_touching_the_coordinator() {
        let mut core = EngineCore::new();
        let out = core
            .step(EngineInput::Event(EngineData::FromApp(AppData::Skipped)))
            .unwrap();

        assert!(matches!(
            out.driver_control,
            Some(DisplayControl::Pacing(VsyncCommand::ReturnToken))
        ));
        assert!(
            out.coordinator.is_none(),
            "nothing to draw, so the coordinator has nothing to hear about"
        );
    }

    #[test]
    fn window_granted_relays_to_the_coordinator() {
        let mut core = EngineCore::new();
        let out = core
            .step(EngineInput::Event(EngineData::WindowGranted(window((
                100, 100,
            )))))
            .unwrap();

        assert!(
            matches!(out.coordinator, Some(CoordinatorData::Granted(_))),
            "a granted window must be forwarded to the coordinator"
        );
    }

    #[test]
    fn frame_extent_follows_the_driver_even_when_only_density_changes() {
        let mut core = EngineCore::new();
        let retina = Surface {
            frame_width: 1920,
            frame_height: 1080,
            scale: 2.,
            ..surface(960, 540)
        };
        let created = core
            .step(EngineInput::Event(EngineData::FromDriver(
                DisplayEvent::WindowCreated { surface: retina },
            )))
            .unwrap();
        assert!(matches!(
            created.app,
            Some(EngineEvent::Control(EngineEventControl::WindowCreated {
                width_px: 960,
                height_px: 540,
                frame_extent: [1920, 1080],
                ..
            }))
        ));
        let resized = core
            .step(EngineInput::Event(EngineData::FromDriver(
                DisplayEvent::Resized {
                    surface: surface(960, 540),
                },
            )))
            .unwrap();
        assert!(matches!(
            resized.app,
            Some(EngineEvent::Control(EngineEventControl::Resized {
                width_px: 960,
                height_px: 540,
                frame_extent: [960, 540],
                ..
            }))
        ));
    }

    #[test]
    fn window_created_and_resized_nudge_the_coordinator_to_advance() {
        let mut core = EngineCore::new();

        let out = core
            .step(EngineInput::Event(EngineData::FromDriver(
                DisplayEvent::WindowCreated {
                    surface: surface(100, 100),
                },
            )))
            .unwrap();
        assert!(matches!(out.coordinator, Some(CoordinatorData::Advance)));

        let out = core
            .step(EngineInput::Event(EngineData::FromDriver(
                DisplayEvent::Resized {
                    surface: surface(200, 200),
                },
            )))
            .unwrap();
        assert!(matches!(
            out.coordinator,
            Some(CoordinatorData::Resized([200, 200]))
        ));
    }

    #[test]
    fn quit_control_sets_quit() {
        let mut core = EngineCore::new();
        let out = core
            .step(EngineInput::Command(EngineControl::Quit))
            .unwrap();
        assert!(
            out.quit,
            "EngineControl::Quit must trigger the shutdown cascade"
        );
    }

    #[test]
    fn set_title_emits_driver_control() {
        let mut core = EngineCore::new();
        let out = core
            .step(EngineInput::Application(AppManagement::SetTitle(
                "hello".into(),
            )))
            .unwrap();
        assert!(
            matches!(out.driver_control, Some(DisplayControl::SetTitle { .. })),
            "SetTitle must relay to the driver's control port"
        );
    }

    #[test]
    fn close_requested_sets_quit_and_notifies_the_app() {
        let mut core = EngineCore::new();
        let out = core
            .step(EngineInput::Event(EngineData::FromDriver(
                DisplayEvent::CloseRequested {
                    id: WindowId::PRIMARY,
                },
            )))
            .unwrap();

        assert!(
            out.quit,
            "a close request must trigger the shutdown cascade"
        );
        assert!(
            matches!(
                out.app,
                Some(EngineEvent::Control(EngineEventControl::CloseRequested))
            ),
            "the app must be told the window is closing"
        );
    }

    #[test]
    fn mouse_button_press_and_release_forward_typed_buttons_unchanged() {
        let mut core = EngineCore::new();

        for button in [
            MouseButton::Left,
            MouseButton::Middle,
            MouseButton::Right,
            MouseButton::Back,
            MouseButton::Forward,
            MouseButton::Auxiliary(0),
            MouseButton::Auxiliary(255),
        ] {
            let press_out = core
                .step(EngineInput::Event(EngineData::FromDriver(
                    DisplayEvent::MouseButtonPress {
                        id: WindowId::PRIMARY,
                        button,
                        x: 12,
                        y: 34,
                        modifiers: Modifiers::empty(),
                    },
                )))
                .unwrap();
            assert!(matches!(
                press_out.app,
                Some(EngineEvent::Management(EngineEventManagement::MouseClick {
                    x: 12,
                    y: 34,
                    button: got,
                })) if got == button
            ));

            let release_out = core
                .step(EngineInput::Event(EngineData::FromDriver(
                    DisplayEvent::MouseButtonRelease {
                        id: WindowId::PRIMARY,
                        button,
                        x: 12,
                        y: 34,
                        modifiers: Modifiers::empty(),
                    },
                )))
                .unwrap();
            assert!(matches!(
                release_out.app,
                Some(EngineEvent::Management(
                    EngineEventManagement::MouseRelease {
                        x: 12,
                        y: 34,
                        button: got,
                    }
                )) if got == button
            ));
        }
    }
}
