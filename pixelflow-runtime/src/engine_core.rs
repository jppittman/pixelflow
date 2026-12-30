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
use crate::geometry::LogicalSize;
use crate::vsync_actor::VsyncCommand;
use actor_scheduler::{Handler, HandlerError};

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
    /// Run the shutdown cascade: the run queue (which holds the coordinator),
    /// the renderer forwarder, app-drop, driver, self.
    pub(crate) quit: bool,
}

/// Pure engine mediator: the app/driver/vsync relay decisions, with no actor handle or channel
/// in it. No self-port — retries of a dropped `RequestWindow` are the coordinator's own concern
/// now, not this type's.
pub(crate) struct EngineCore;

impl EngineCore {
    fn step_app_data(&self, app_data: AppData, out: &mut EngineOut) {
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

    fn step_driver_event(&self, event: DisplayEvent, out: &mut EngineOut) {
        match event {
            // Geometry is observable before a frame pool is needed.
            DisplayEvent::WindowCreated { surface } => {
                log::debug!(
                    "Relaying WindowCreated: id={}, {}x{} logical, {}x{} physical, scale={}",
                    surface.id.0,
                    surface.logical.width,
                    surface.logical.height,
                    surface.physical.width,
                    surface.physical.height,
                    surface.scale
                );

                out.coordinator = Some(CoordinatorData::Advance);
                out.app = Some(EngineEvent::Control(EngineEventControl::WindowCreated {
                    id: surface.id,
                    logical: surface.logical,
                    physical: surface.physical,
                    scale: surface.scale,
                }));
            }
            DisplayEvent::Resized { surface } => {
                log::debug!(
                    "Relaying Resized: id={}, {}x{} logical, {}x{} physical",
                    surface.id.0,
                    surface.logical.width,
                    surface.logical.height,
                    surface.physical.width,
                    surface.physical.height
                );

                out.coordinator = Some(CoordinatorData::Resized(surface.physical.as_array()));
                out.app = Some(EngineEvent::Control(EngineEventControl::Resized {
                    id: surface.id,
                    logical: surface.logical,
                    physical: surface.physical,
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
            DisplayEvent::MouseButtonPress {
                button, position, ..
            } => {
                out.app = Some(EngineEvent::Management(EngineEventManagement::MouseClick {
                    position,
                    button,
                }));
            }
            DisplayEvent::MouseButtonRelease {
                button, position, ..
            } => {
                out.app = Some(EngineEvent::Management(
                    EngineEventManagement::MouseRelease { position, button },
                ));
            }
            DisplayEvent::MouseMove {
                position,
                modifiers,
                ..
            } => {
                out.app = Some(EngineEvent::Management(EngineEventManagement::MouseMove {
                    position,
                    mods: modifiers,
                }));
            }
            DisplayEvent::MouseScroll {
                dx,
                dy,
                position,
                modifiers,
                ..
            } => {
                out.app = Some(EngineEvent::Management(
                    EngineEventManagement::MouseScroll {
                        position,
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
            DisplayEvent::SinkCreated { id, format } => {
                log::debug!(
                    "SinkCreated: id={}, frames={}, channels={}, rate={}",
                    id.0,
                    format.frames,
                    format.channels,
                    format.sample_rate
                );
            }
        }
    }
}

impl Handler<EngineData, EngineControl, AppManagement> for EngineCore {
    type Out = EngineOut;

    fn handle_data(&self, data: EngineData) -> Result<EngineOut, HandlerError> {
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

    fn handle_control(&self, ctrl: EngineControl) -> Result<EngineOut, HandlerError> {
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

    fn handle_management(&self, mgmt: AppManagement) -> Result<EngineOut, HandlerError> {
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
                    size: LogicalSize::new(width, height),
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
    use crate::geometry::{LogicalPoint, PhysicalSize};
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
            logical: LogicalSize::new(width_px, height_px),
            physical: PhysicalSize::new(width_px, height_px),
            scale: 1.0,
        }
    }

    fn window(meta_size: (u32, u32)) -> Window {
        Window::rejoin(
            crate::testing::frame(meta_size.0, meta_size.1),
            WindowMeta {
                id: WindowId(1),
                logical: LogicalSize::new(meta_size.0, meta_size.1),
                scale: 1.0,
                generation: Generation::NONE,
            },
        )
    }

    #[test]
    fn a_vsync_tick_requests_a_frame_from_the_app_and_nudges_the_coordinator() {
        let core = EngineCore;
        let out = core
            .handle_data(EngineData::VSync {
                target: crate::display::messages::FrameTarget {
                    surface: crate::display::messages::Surface {
                        id: crate::display::messages::WindowId::PRIMARY,
                        logical: LogicalSize::new(800, 600),
                        physical: PhysicalSize::new(800, 600),
                        scale: 1.,
                    },
                    generation: crate::display::messages::Generation::NONE.next(),
                },
                timestamp: Instant::now(),
                target_timestamp: Instant::now(),
                refresh_interval: Duration::from_millis(16),
            })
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
        let core = EngineCore;
        let out = core
            .handle_data(EngineData::FromApp(AppData::RenderSurface(manifold())))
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
        let core = EngineCore;
        let out = core
            .handle_management(AppManagement::RequestPaste(
                crate::input::Selection::Primary,
            ))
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
        let core = EngineCore;
        let out = core
            .handle_data(EngineData::FromDriver(DisplayEvent::PasteData {
                selection: crate::input::Selection::Primary,
                text: "picked".to_string(),
            }))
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
        let core = EngineCore;
        let out = core
            .handle_management(AppManagement::ToggleFullscreen)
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
        let core = EngineCore;
        let out = core
            .handle_management(AppManagement::RequestAudioDevices)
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
            .handle_data(EngineData::FromDriver(DisplayEvent::AudioDevices {
                devices: vec![offered.clone()],
            }))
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
            .handle_management(AppManagement::CreateSink(SinkDescriptor {
                id: HEADPHONES,
                device: devices.first().cloned(),
                scene: scene.clone(),
            }))
            .unwrap();
        let Some(DisplayMgmt::CreateSink { settings }) = out.driver_mgmt else {
            panic!("the driver was not asked to open the sink");
        };
        assert_eq!(settings.id, HEADPHONES);
        assert_eq!(settings.device.as_ref(), devices.first());
        assert!(std::sync::Arc::ptr_eq(&settings.scene, &scene));

        let out = core
            .handle_management(AppManagement::DestroySink(HEADPHONES))
            .unwrap();
        assert!(matches!(
            out.driver_mgmt,
            Some(DisplayMgmt::Destroy { id: HEADPHONES })
        ));
    }

    #[test]
    fn an_app_bell_rings_the_driver_bell() {
        let core = EngineCore;
        let out = core.handle_management(AppManagement::Bell).unwrap();

        assert!(matches!(out.driver_control, Some(DisplayControl::Bell)));
    }

    #[test]
    fn skipped_frame_returns_the_token_without_touching_the_coordinator() {
        let core = EngineCore;
        let out = core
            .handle_data(EngineData::FromApp(AppData::Skipped))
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
        let core = EngineCore;
        let out = core
            .handle_data(EngineData::WindowGranted(window((100, 100))))
            .unwrap();

        assert!(
            matches!(out.coordinator, Some(CoordinatorData::Granted(_))),
            "a granted window must be forwarded to the coordinator"
        );
    }

    #[test]
    fn frame_extent_follows_the_driver_even_when_only_density_changes() {
        let core = EngineCore;
        let retina = Surface {
            physical: PhysicalSize::new(1920, 1080),
            scale: 2.,
            ..surface(960, 540)
        };
        let created = core
            .handle_data(EngineData::FromDriver(DisplayEvent::WindowCreated {
                surface: retina,
            }))
            .unwrap();
        assert!(matches!(
            created.app,
            Some(EngineEvent::Control(EngineEventControl::WindowCreated {
                logical: LogicalSize {
                    width: 960,
                    height: 540,
                },
                physical: PhysicalSize {
                    width: 1920,
                    height: 1080,
                },
                ..
            }))
        ));
        let resized = core
            .handle_data(EngineData::FromDriver(DisplayEvent::Resized {
                surface: surface(960, 540),
            }))
            .unwrap();
        assert!(matches!(
            resized.app,
            Some(EngineEvent::Control(EngineEventControl::Resized {
                logical: LogicalSize {
                    width: 960,
                    height: 540,
                },
                physical: PhysicalSize {
                    width: 960,
                    height: 540,
                },
                ..
            }))
        ));
    }

    #[test]
    fn window_created_and_resized_nudge_the_coordinator_to_advance() {
        let core = EngineCore;

        let out = core
            .handle_data(EngineData::FromDriver(DisplayEvent::WindowCreated {
                surface: surface(100, 100),
            }))
            .unwrap();
        assert!(matches!(out.coordinator, Some(CoordinatorData::Advance)));

        let out = core
            .handle_data(EngineData::FromDriver(DisplayEvent::Resized {
                surface: surface(200, 200),
            }))
            .unwrap();
        assert!(matches!(
            out.coordinator,
            Some(CoordinatorData::Resized([200, 200]))
        ));
    }

    #[test]
    fn quit_control_sets_quit() {
        let core = EngineCore;
        let out = core.handle_control(EngineControl::Quit).unwrap();
        assert!(
            out.quit,
            "EngineControl::Quit must trigger the shutdown cascade"
        );
    }

    #[test]
    fn set_title_emits_driver_control() {
        let core = EngineCore;
        let out = core
            .handle_management(AppManagement::SetTitle("hello".into()))
            .unwrap();
        assert!(
            matches!(out.driver_control, Some(DisplayControl::SetTitle { .. })),
            "SetTitle must relay to the driver's control port"
        );
    }

    #[test]
    fn close_requested_sets_quit_and_notifies_the_app() {
        let core = EngineCore;
        let out = core
            .handle_data(EngineData::FromDriver(DisplayEvent::CloseRequested {
                id: WindowId::PRIMARY,
            }))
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
        let core = EngineCore;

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
                .handle_data(EngineData::FromDriver(DisplayEvent::MouseButtonPress {
                    id: WindowId::PRIMARY,
                    button,
                    position: LogicalPoint { x: 12, y: 34 },
                    modifiers: Modifiers::empty(),
                }))
                .unwrap();
            assert!(matches!(
                press_out.app,
                Some(EngineEvent::Management(EngineEventManagement::MouseClick {
                    position: LogicalPoint { x: 12, y: 34 },
                    button: got,
                })) if got == button
            ));

            let release_out = core
                .handle_data(EngineData::FromDriver(DisplayEvent::MouseButtonRelease {
                    id: WindowId::PRIMARY,
                    button,
                    position: LogicalPoint { x: 12, y: 34 },
                    modifiers: Modifiers::empty(),
                }))
                .unwrap();
            assert!(matches!(
                release_out.app,
                Some(EngineEvent::Management(
                    EngineEventManagement::MouseRelease {
                        position: LogicalPoint { x: 12, y: 34 },
                        button: got,
                    }
                )) if got == button
            ));
        }
    }

    #[test]
    fn sink_created_with_audio_format_does_not_emit_window_events() {
        let core = EngineCore;
        let format = crate::display::messages::AudioFormat::new(
            128,
            2,
            std::num::NonZeroU32::new(48_000).expect("non-zero sample rate"),
        );
        let out = core
            .handle_data(EngineData::FromDriver(DisplayEvent::SinkCreated {
                id: WindowId(2),
                format,
            }))
            .unwrap();
        assert!(out.app.is_none());
        assert!(out.coordinator.is_none());
        assert!(out.driver_control.is_none());
        assert!(out.driver_mgmt.is_none());
        assert!(!out.quit);
    }
}
