use super::super::{EngineConfig, EngineTroupe, Played};
use crate::platform::macos::{MetalOps, waker::CocoaWaker};
use std::sync::Arc;

pub(crate) fn configure(_config: &mut EngineConfig) {}

pub(crate) fn play(engine: EngineTroupe) -> Played {
    engine
        .raise(MetalOps::new().expect("create Metal platform"))
        .play()
}

pub(crate) fn waker() -> Arc<CocoaWaker> {
    Arc::new(CocoaWaker::new())
}
