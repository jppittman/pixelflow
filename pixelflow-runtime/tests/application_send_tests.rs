//! An actor with a thread of its own is a port for engine events. Each `EngineEvent` must arrive
//! on the lane its variant names, or come back whole.

use actor_scheduler::mealy::PortTarget;
use actor_scheduler::{
    Actor, ActorScheduler, ActorStatus, HandlerError, HandlerResult, SystemStatus, TrySendError,
};
use pixelflow_runtime::api::public::{
    EngineEvent, EngineEventControl, EngineEventData, EngineEventManagement,
};
use pixelflow_runtime::display::messages::WindowId;
use pixelflow_runtime::input::{KeySymbol, Modifiers};
use std::time::{Duration, Instant};

/// Records which lane each delivered event arrived on.
#[derive(Default)]
struct LaneLog {
    lanes: Vec<&'static str>,
}

impl Actor<EngineEventData, EngineEventControl, EngineEventManagement> for LaneLog {
    fn handle_data(&mut self, _msg: EngineEventData) -> HandlerResult {
        self.lanes.push("data");
        Ok(())
    }

    fn handle_control(&mut self, _msg: EngineEventControl) -> HandlerResult {
        self.lanes.push("control");
        Ok(())
    }

    fn handle_management(&mut self, _msg: EngineEventManagement) -> HandlerResult {
        self.lanes.push("management");
        Ok(())
    }

    fn handle_os(&mut self, _status: SystemStatus) -> Result<ActorStatus, HandlerError> {
        Ok(ActorStatus::Idle)
    }
}

#[test]
fn a_port_delivers_each_engine_event_on_the_lane_of_its_variant() {
    let (handle, mut scheduler) = ActorScheduler::new(10, 100);
    let mut log = LaneLog::default();
    let now = Instant::now();

    handle
        .try_deliver(EngineEvent::Data(EngineEventData::RequestFrame {
            target: pixelflow_runtime::display::messages::FrameTarget {
                surface: pixelflow_runtime::display::messages::Surface {
                    id: pixelflow_runtime::display::messages::WindowId::PRIMARY,
                    width_px: 800,
                    height_px: 600,
                    frame_width: 800,
                    frame_height: 600,
                    scale: 1.,
                },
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

    while log.lanes.len() < 3 {
        assert!(
            !scheduler.poll_once(&mut log),
            "the scheduler exited before delivering all three events"
        );
    }

    // Priority drain: control first, then management, then data.
    assert_eq!(log.lanes, vec!["control", "management", "data"]);
}

#[test]
fn an_event_that_does_not_fit_comes_back_as_it_was() {
    let (handle, scheduler) = ActorScheduler::new(1, 1);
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
    drop(scheduler);
    assert!(matches!(
        handle.try_deliver(request()),
        Err(TrySendError::Disconnected(EngineEvent::Management(_)))
    ));
}
