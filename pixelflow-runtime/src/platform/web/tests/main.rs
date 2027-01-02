//! The same ordinary entry point runs as a native process and as a WASI reactor.
use std::process::ExitCode;
use std::sync::atomic::{AtomicU32, Ordering::SeqCst};

static STATE: AtomicU32 = AtomicU32::new(0);

fn main() -> ExitCode {
    assert_eq!(STATE.swap(1, SeqCst), 0);
    #[cfg(target_os = "wasi")]
    {
        #[link(wasm_import_module = "fixture")]
        unsafe extern "C" {
            safe fn status() -> u8;
        }
        ExitCode::from(status())
    }
    #[cfg(not(target_os = "wasi"))]
    ExitCode::SUCCESS
}

#[cfg(target_os = "wasi")]
mod browser {
    use super::*;

    #[link(wasm_import_module = "display")]
    unsafe extern "C" {
        safe fn ready(sizing: u32);
    }

    #[link(wasm_import_module = "scheduler")]
    unsafe extern "C" {
        safe fn request_callback(address: u32);
    }

    #[unsafe(no_mangle)]
    extern "C" fn dispatch() -> bool {
        match STATE.fetch_add(1, SeqCst) {
            1 => {
                ready(0);
                true
            }
            3 => false,
            _ => panic!("unexpected dispatch"),
        }
    }

    #[unsafe(no_mangle)]
    extern "C" fn key(code: u32, _: u32) {
        assert_eq!(code, u32::from('x'));
        assert_eq!(STATE.swap(3, SeqCst), 2);
        request_callback(0);
    }
}
