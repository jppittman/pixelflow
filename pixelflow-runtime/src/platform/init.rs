//! The platform's process-wide startup port closes before any engine worker starts.
use std::{io, num::NonZeroU64, sync::Mutex};

/// A startup message for the platform host, before the application has a window.
/// Browser hosts consume the same serde representation before instantiating Wasm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub enum PlatformInit {
    /// Total bytes, including the initial allocation. Linux limits virtual address
    /// space for the process. Web limits shared linear memory for the reactor.
    SetMemoryLimit { bytes: NonZeroU64 },
}

#[derive(Default)]
struct InitPort {
    closed: bool,
}

impl InitPort {
    fn send(
        &mut self,
        message: PlatformInit,
        apply: impl FnOnce(NonZeroU64) -> io::Result<()>,
    ) -> io::Result<()> {
        if self.closed {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "platform initialization closed; restart to configure memory",
            ));
        }
        match message {
            PlatformInit::SetMemoryLimit { bytes } => apply(bytes)?,
        }
        self.closed = true;
        Ok(())
    }
}

static INIT: Mutex<InitPort> = Mutex::new(InitPort { closed: false });

/// Send a platform initialization message synchronously before starting the engine.
///
/// On Linux success immediately lowers the process-wide soft address-space
/// ceiling. It persists after the engine exits. No message preserves host policy.
/// On web, send the message to the host before starting Rust.
///
/// # Errors
/// Reports unsupported hosts, late or duplicate messages, invalid limits and OS errors.
pub fn send_init(message: PlatformInit) -> io::Result<()> {
    INIT.lock()
        .expect("platform initialization lock poisoned")
        .send(message, super::set_memory_limit)
}

pub(crate) fn seal_init() {
    INIT.lock()
        .expect("platform initialization lock poisoned")
        .closed = true;
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMIT: NonZeroU64 = NonZeroU64::new(1 << 30).unwrap();
    const MESSAGE: PlatformInit = PlatformInit::SetMemoryLimit { bytes: LIMIT };

    #[test]
    fn init_rejects_duplicate_and_late_messages() {
        let mut port = InitPort::default();
        port.send(MESSAGE, |bytes| {
            assert_eq!(bytes, LIMIT);
            Ok(())
        })
        .unwrap();
        for mut closed in [port, InitPort { closed: true }] {
            let error = closed
                .send(MESSAGE, |_| panic!("late request reached host"))
                .unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
        }
    }

    #[test]
    fn unsupported_init_is_reported_and_does_not_consume_the_port() {
        let mut port = InitPort::default();
        let error = port
            .send(MESSAGE, |_| Err(io::ErrorKind::Unsupported.into()))
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::Unsupported);
        port.send(MESSAGE, |_| Ok(())).unwrap();
    }
}
