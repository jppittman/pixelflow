use super::super::{EngineConfig, EngineTroupe, Played};
use crate::platform::linux::{LinuxOps, waker::X11Waker};
use actor_scheduler::Bell;
use std::sync::{Arc, OnceLock};

/// The one waker of a process's engine, on its way from the troupe that rings it to the platform
/// that targets it at its window. They are built in two places (`EngineTroupe::with_config`,
/// then `play`), and this is the hand-off between them.
struct WakerHandoff(OnceLock<X11Waker>);

impl WakerHandoff {
    const fn new() -> Self {
        Self(OnceLock::new())
    }

    /// The troupe's side: make the engine's waker and leave it for the platform.
    ///
    /// # Panics
    ///
    /// On a second engine: it would ring its own waker while its platform listened on the first.
    fn make(&self) -> X11Waker {
        let waker = X11Waker::new();
        assert!(
            self.0.set(waker.clone()).is_ok(),
            "a second engine in one process: the X11 waker hand-off holds one"
        );
        waker
    }

    /// The platform's side: the waker the troupe rings.
    ///
    /// # Panics
    ///
    /// When no troupe has made one: a fresh waker here would be one nobody rings.
    fn take(&self) -> X11Waker {
        self.0
            .get()
            .expect("the engine troupe makes its waker before its platform")
            .clone()
    }
}

static ENGINE_WAKER: WakerHandoff = WakerHandoff::new();

pub(crate) fn configure(_config: &mut EngineConfig) {}

pub(crate) fn play(engine: EngineTroupe) -> Played {
    engine
        .raise(LinuxOps::new(ENGINE_WAKER.take()).expect("create Linux platform"))
        .play()
}

pub(crate) fn bell() -> Arc<Bell> {
    Arc::new(Bell::new(Some(Arc::new(ENGINE_WAKER.make()))))
}

// Each test has a hand-off of its own; the process's one is left alone.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "a second engine in one process")]
    fn it_should_refuse_a_second_engines_waker() {
        let handoff = WakerHandoff::new();
        drop(handoff.make());

        drop(handoff.make());
    }

    #[test]
    #[should_panic(expected = "the engine troupe makes its waker before its platform")]
    fn it_should_refuse_a_platform_built_before_its_troupe() {
        drop(WakerHandoff::new().take());
    }

    #[test]
    fn it_should_hand_the_platform_the_waker_the_troupe_rings() {
        let handoff = WakerHandoff::new();
        let rung = handoff.make();
        let held = handoff.take();

        assert!(
            rung.is_same(&held),
            "a window that targets the platform's waker must wake the troupe's sends"
        );
    }
}
