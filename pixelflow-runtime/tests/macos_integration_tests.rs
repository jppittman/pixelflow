#[cfg(target_os = "macos")]
mod tests {
    //! `MetalOps` against a real window server.
    //!
    //! `PlatformOps` returns its events in a `DriverOut`, so they are read out of the value the
    //! call fills in, with no engine and nothing asynchronous to race.

    use pixelflow_runtime::api::public::WindowDescriptor;
    use pixelflow_runtime::display::messages::{DisplayControl, DisplayEvent, DisplayMgmt};
    use pixelflow_runtime::display::ops::{DriverOut, PlatformOps, Pump};
    use pixelflow_runtime::geometry::LogicalSize;
    use pixelflow_runtime::platform::macos::MetalOps;

    #[test]
    #[ignore = "Requires UI interaction or window server"]
    fn metal_ops_lifecycle() {
        let mut ops = MetalOps::new().expect("Failed to create MetalOps");
        let mut out = DriverOut::default();

        let settings = WindowDescriptor {
            title: "Integration Test Window".to_string(),
            size: LogicalSize::new(800, 600),
            ..Default::default()
        };

        ops.handle_management(DisplayMgmt::Create { settings }, &mut out)
            .expect("Create failed");

        // Emulate a run-loop step, which drains the Cocoa event queue.
        ops.pump(Pump::Look, &mut out).expect("pump failed");

        // Geometry only: the driver owns the buffer, so `WindowCreated` reports
        // the surface the platform chose and carries no frame.
        let found = out.events.iter().find_map(|event| match event {
            DisplayEvent::WindowCreated { surface } => Some(*surface),
            _ => None,
        });
        let Some(surface) = found else {
            panic!("Expected WindowCreated event, found: {:?}", out.events);
        };
        assert!(
            surface.physical.width() >= surface.logical.width(),
            "the lattice is at least as dense as the layout ({}x{} points, {}x{} pixels)",
            surface.logical.width(),
            surface.logical.height(),
            surface.physical.width(),
            surface.physical.height()
        );

        let win_id = surface.id;
        ops.handle_control(
            DisplayControl::SetTitle {
                id: win_id,
                title: "Updated Title".to_string(),
            },
            &mut out,
        )
        .expect("SetTitle failed");
    }
}
