use super::super::{EngineTroupe, Played, Run, judge};
use crate::EngineConfig;
use crate::audio::AudioScene;
use crate::platform::web::{self, WebOps, WebWorkers};
use actor_scheduler::RunQueue;

pub(crate) fn configure(config: &mut EngineConfig) {
    let height = config.window.height.max(1) as usize;
    config.performance.render_threads = config.performance.render_threads.clamp(1, 8.min(height));
    // RAF already paces the single outstanding browser request.
    config.performance.target_fps = 1000;
    web::link([config.window.width, config.window.height]);
    // WASI cannot say how many cores there are, so the shared queue starts with one worker.
    // Only the principal can start threads, so the rest have to be started here.
    let workers = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let missing = config.performance.render_threads.saturating_sub(workers);
    RunQueue::shared().grow(missing, WebWorkers);
}

pub(crate) fn play(engine: EngineTroupe) -> Played {
    web::start_session(engine, AudioScene::default());
    Ok(())
}

impl EngineTroupe {
    /// Run the engine with an independent browser AudioWorklet render target.
    pub fn play_with_audio(self, scene: AudioScene) -> Played {
        web::start_session(self, scene);
        Ok(())
    }
}

impl Run<WebOps> {
    /// How the run ended. The page may not wait for the mailboxes, so the host stops their threads.
    pub(crate) fn finish(&self) -> Played {
        self.evict();
        judge(self.quits.try_iter())
    }
}
