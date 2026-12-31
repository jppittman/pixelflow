use super::super::*;

pub(crate) fn configure(_config: &mut EngineConfig) {
    log::info!("JIT target: {}", pixelflow_codegen::isa::target_name());
}

pub(crate) fn play(engine: EngineTroupe) -> Played {
    engine.raise(super::ops()).play()
}

impl<Ops: PlatformOps> Run<Ops> {
    /// Drive the driver on this thread until it stops, and wait until every mailbox has left.
    pub(crate) fn play(mut self) -> Played {
        self.inbox.run(&mut self.driver);
        self.evict();
        // Every mailbox that sends to the driver holds a sender of this channel, and so does the
        // last of the renderer's to leave. The driver's rings outlive them all, because they are
        // still here in `self`.
        judge(self.quits.iter())
    }
}
