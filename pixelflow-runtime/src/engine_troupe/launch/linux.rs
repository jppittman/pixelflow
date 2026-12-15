use crate::platform::{
    linux::{LinuxOps, set_shared_waker},
    waker::X11Waker,
};
use std::sync::Arc;
pub(crate) fn ops() -> LinuxOps {
    LinuxOps::new().expect("create Linux platform")
}
pub(super) fn waker() -> Arc<X11Waker> {
    let waker = X11Waker::new();
    set_shared_waker(waker.clone());
    Arc::new(waker)
}
