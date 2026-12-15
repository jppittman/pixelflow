use super::super::{RendererActor, Troupe};
use super::{Completion, Renderer};
use crate::platform::web::{self, WebOps};
pub(crate) fn troupe() -> Troupe {
    Troupe::new_with_waker(Some(web::waker()))
}
pub(crate) fn ops() -> WebOps {
    WebOps
}
pub(crate) fn spawn_renderer(threads: usize, completion: Completion) -> Renderer {
    (
        RendererActor::spawn_linked(threads, completion, actor_scheduler_web::WebWorkers),
        None,
    )
}
