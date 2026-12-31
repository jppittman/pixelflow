use super::super::*;

pub(crate) fn configure(_config: &mut EngineConfig) {}

pub(crate) fn troupe() -> Troupe {
    log::info!("JIT target: {}", pixelflow_codegen::isa::target_name());
    Troupe::new_with_waker(Some(super::waker()))
}

pub(crate) fn play(engine: EngineTroupe) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    engine.inner.play()
}
