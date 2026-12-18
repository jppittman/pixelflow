use super::*;
use pixelflow_graphics::render::renderer::RendererHandle;

type Completion = GreenSender<RenderResponse<PlatformPixel, WindowMeta, PlatformMemory>>;
type Renderer = (
    RendererHandle<PlatformPixel, WindowMeta, PlatformMemory>,
    Option<ActorHandle<Infallible, Infallible, Infallible>>,
);

#[cfg(not(target_os = "wasi"))]
mod native;
#[cfg(all(test, not(target_os = "wasi")))]
pub(super) use native::RasterizerForwarder;
#[cfg(not(target_os = "wasi"))]
pub(super) use native::configure;
#[cfg(not(target_os = "wasi"))]
pub(super) use native::play;
#[cfg(not(target_os = "wasi"))]
pub(super) use native::spawn_renderer;
#[cfg(not(target_os = "wasi"))]
pub(super) use native::troupe;
#[cfg(target_os = "wasi")]
mod browser;
#[cfg(target_os = "wasi")]
pub(super) use browser::configure;
#[cfg(target_os = "wasi")]
pub(super) use browser::ops;
#[cfg(target_os = "wasi")]
pub(super) use browser::play;
#[cfg(target_os = "wasi")]
pub(super) use browser::spawn_renderer;
#[cfg(target_os = "wasi")]
pub(super) use browser::troupe;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
pub(super) use linux::ops;
#[cfg(target_os = "linux")]
use linux::waker;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
pub(super) use macos::ops;
#[cfg(target_os = "macos")]
use macos::waker;
