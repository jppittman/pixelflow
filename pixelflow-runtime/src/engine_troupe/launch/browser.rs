use super::super::{EngineTroupe, RendererActor, Troupe};
use super::{Completion, Renderer};
use crate::EngineConfig;
use crate::audio::AudioScene;
use crate::platform::web::{self, WebOps, WebWorkers};

pub(crate) fn configure(config: &mut EngineConfig) {
    let height = config.window.height.max(1) as usize;
    config.performance.render_threads = config.performance.render_threads.clamp(1, 8.min(height));
    // RAF already paces the single outstanding browser request.
    config.performance.target_fps = 1000;
    web::link(
        [config.window.width, config.window.height],
        config.performance.render_threads,
    );
}

pub(crate) fn troupe() -> Troupe {
    Troupe::new_with_waker(Some(web::waker()))
}

pub(crate) fn ops() -> WebOps {
    WebOps
}

pub(crate) fn spawn_renderer(threads: usize, completion: Completion) -> Renderer {
    (
        RendererActor::spawn_linked(threads, completion, WebWorkers),
        None,
    )
}

pub(crate) fn play(troupe: Troupe) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    web::start_session(troupe, AudioScene::default());
    Ok(())
}

impl EngineTroupe {
    /// Run the engine with an independent browser AudioWorklet render target.
    pub fn play_with_audio(
        self,
        scene: AudioScene,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        web::start_session(self.inner, scene);
        Ok(())
    }
}
