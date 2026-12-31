//! A mailbox is a port for engine events. Each `EngineEvent` must arrive
//! on the lane its variant names, or come back whole.

use actor_scheduler::mealy::{Inbox, Lane, PortTarget};
use actor_scheduler::{ActorHandle, Bell, Mail, MailboxBuilder, SchedulerParams, TrySendError};
use pixelflow_runtime::api::public::{
    EngineEvent, EngineEventControl, EngineEventData, EngineEventManagement,
};
use pixelflow_runtime::display::messages::WindowId;
use pixelflow_runtime::input::{KeySymbol, Modifiers};
use std::sync::Arc;
use std::time::{Duration, Instant};

type Handle = ActorHandle<EngineEventData, EngineEventControl, EngineEventManagement>;

/// A mailbox with room for `capacity` data messages.
fn mailbox(
    capacity: usize,
) -> (
    Handle,
    Mail<EngineEventData, EngineEventControl, EngineEventManagement>,
) {
    let bell = Arc::new(Bell::new(None));
    let mut builder = MailboxBuilder::hosted(bell, capacity, SchedulerParams::DEFAULT);
    (builder.add_producer(), builder.mail())
}

#[test]
fn a_port_delivers_each_engine_event_on_the_lane_of_its_variant() {
    let (handle, mut mail) = mailbox(100);
    let now = Instant::now();

    handle
        .try_deliver(EngineEvent::Data(EngineEventData::RequestFrame {
            target: pixelflow_runtime::display::messages::FrameTarget {
                surface: pixelflow_runtime::display::messages::Surface::from_logical(
                    pixelflow_runtime::display::messages::WindowId::PRIMARY,
                    pixelflow_runtime::geometry::LogicalSize::new(800, 600),
                    1.,
                ),
                generation: pixelflow_runtime::display::messages::Generation::NONE.next(),
            },
            timestamp: now,
            target_timestamp: now + Duration::from_millis(16),
            refresh_interval: Duration::from_millis(16),
        }))
        .expect("data event should be accepted");
    handle
        .try_deliver(EngineEvent::Management(EngineEventManagement::KeyDown {
            key: KeySymbol::Enter,
            mods: Modifiers::empty(),
            text: None,
        }))
        .expect("management event should be accepted");
    handle
        .try_deliver(EngineEvent::Control(EngineEventControl::ScaleChanged {
            id: WindowId::PRIMARY,
            scale: 2.0,
        }))
        .expect("control event should be accepted");

    let lanes: Vec<_> = std::iter::from_fn(|| mail.take().ok())
        .map(|event| match event {
            Lane::Control(_) => "control",
            Lane::Management(_) => "management",
            Lane::Data(_) => "data",
        })
        .collect();
    assert_eq!(lanes, ["control", "management", "data"]);
}

#[test]
fn an_event_that_does_not_fit_comes_back_as_it_was() {
    let (handle, mail) = mailbox(1);
    let request = || {
        EngineEvent::Management(EngineEventManagement::KeyDown {
            key: KeySymbol::Enter,
            mods: Modifiers::empty(),
            text: None,
        })
    };
    let refused = loop {
        if let Err(refused) = handle.try_deliver(request()) {
            break refused;
        }
    };
    assert!(matches!(
        refused,
        TrySendError::Full(EngineEvent::Management(EngineEventManagement::KeyDown {
            key: KeySymbol::Enter,
            ..
        }))
    ));
    drop(mail);
    assert!(matches!(
        handle.try_deliver(request()),
        Err(TrySendError::Disconnected(EngineEvent::Management(_)))
    ));
}
