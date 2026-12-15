use crate::platform::{MetalOps, waker::CocoaWaker};
use std::sync::Arc;
pub(crate) fn ops() -> MetalOps {
    MetalOps::new().expect("create Metal platform")
}
pub(super) fn waker() -> Arc<CocoaWaker> {
    Arc::new(CocoaWaker::new())
}
