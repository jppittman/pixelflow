//! One presentation endpoint per reserved device slot. Only management moves
//! ownership. The callback never waits for a grant or frees an endpoint.
use super::{AudioScene, AudioWindow};
use actor_scheduler::{
    HandlerError, HandlerResult,
    spsc::{SpscReceiver, SpscSender, spsc_channel},
};
use std::{
    num::NonZeroUsize,
    ops::Deref,
    sync::mpsc::{self, Receiver, SyncSender},
};

/// One reply per create request. Consume it outside the device callback.
pub type WindowGrant = Result<WindowLease, WindowError>;

/// A failed request leaves all existing windows unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowError {
    /// This driver has no audio scene.
    Offline,
    /// All reserved windows are in use.
    Exhausted,
}

/// Exclusive use of a driver window. Send it back with [AudioManagement::destroy]
/// for ordered shutdown. Dropping an abandoned grant also releases its slot.
pub struct WindowLease {
    window: Option<AudioWindow>,
    recycle: SyncSender<AudioWindow>,
}

impl Deref for WindowLease {
    type Target = AudioWindow;
    fn deref(&self) -> &AudioWindow {
        self.window.as_ref().expect("retired audio lease")
    }
}

impl super::PortTarget<super::Sound> for WindowLease {
    fn try_deliver(&self, sound: super::Sound) -> Result<(), super::TrySendError<super::Sound>> {
        self.deref().try_deliver(sound)
    }
}

impl Drop for WindowLease {
    fn drop(&mut self) {
        let window = self.window.take().expect("audio lease returned twice");
        window.retire();
        // Multiple application actors can surrender different windows. This
        // bounded return lane is never accessed by the audio callback.
        match self.recycle.try_send(window) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Disconnected(_)) => {
                log::debug!("audio driver already shut down")
            }
            Err(mpsc::TrySendError::Full(_)) => panic!("more returns than reserved audio windows"),
        }
    }
}

/// Linear messages carried by the application and platform management lanes.
pub struct AudioManagement(Command);
enum Command {
    Install(Pool),
    Create(SpscSender<WindowGrant>),
    Destroy(WindowLease),
}

impl std::fmt::Debug for AudioManagement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self.0 {
            Command::Install(_) => "InstallAudioWindows",
            Command::Create(_) => "CreateAudioWindow",
            Command::Destroy(_) => "DestroyAudioWindow",
        })
    }
}

impl AudioScene {
    /// Reserve device storage before preparation. Send the returned message
    /// once, ahead of creates on the same management lane.
    #[must_use]
    pub fn reserve_windows(&mut self, count: NonZeroUsize) -> AudioManagement {
        let (recycle, free) = mpsc::sync_channel(count.get());
        for _ in 0..count.get() {
            recycle
                .try_send(self.window())
                .expect("audio pool capacity");
        }
        AudioManagement(Command::Install(Pool {
            scene: self.id,
            free,
            recycle,
        }))
    }
}

impl AudioManagement {
    /// The reply transfers the sole presentation port to the requester.
    #[must_use]
    pub fn create() -> (Self, SpscReceiver<WindowGrant>) {
        let (reply, rx) = spsc_channel(1);
        (Self(Command::Create(reply)), rx)
    }
    /// Retire a window in management order, even if its data lane is full.
    #[must_use]
    pub fn destroy(window: WindowLease) -> Self {
        Self(Command::Destroy(window))
    }
}

struct Pool {
    scene: NonZeroUsize,
    free: Receiver<AudioWindow>,
    recycle: SyncSender<AudioWindow>,
}
impl Pool {
    fn grant(&self) -> WindowGrant {
        let window = self.free.try_recv().map_err(|err| match err {
            mpsc::TryRecvError::Empty => WindowError::Exhausted,
            mpsc::TryRecvError::Disconnected => unreachable!("pool owns its return lane"),
        })?;
        if window.tx.is_disconnected() {
            self.recycle.try_send(window).expect("return offline slot");
            return Err(WindowError::Offline);
        }
        Ok(WindowLease {
            window: Some(window),
            recycle: self.recycle.clone(),
        })
    }
}

#[derive(Default)]
pub(crate) struct AudioWindows(Option<Pool>);
impl AudioWindows {
    pub(crate) fn handle(&mut self, msg: AudioManagement) -> HandlerResult {
        match msg.0 {
            Command::Install(pool) => {
                if self.0.is_some() {
                    return Err(HandlerError::new("audio windows already installed"));
                }
                self.0 = Some(pool);
            }
            Command::Create(reply) => {
                let grant = self
                    .0
                    .as_ref()
                    .ok_or(WindowError::Offline)
                    .and_then(Pool::grant);
                reply
                    .try_send(grant)
                    .map_err(|_| HandlerError::new("audio window grant rejected"))?;
            }
            Command::Destroy(window) => {
                if self
                    .0
                    .as_ref()
                    .is_none_or(|pool| pool.scene != window.scene)
                {
                    return Err(HandlerError::new("audio lease belongs to another scene"));
                }
                drop(window);
            }
        }
        Ok(())
    }
}
