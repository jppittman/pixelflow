//! Target-specific cache-line padding for false-sharing isolation.
//!
//! Shared by `actor-scheduler` internals (such as `doorbell` and `spsc`) so
//! cross-core hot atomics follow one consistent alignment policy.

use std::ops::{Deref, DerefMut};

/// Cache-line stride for false-sharing isolation.
///
/// 128 bytes on `x86_64` (spatial prefetcher pairs adjacent 64-byte lines) and
/// `aarch64` (Apple Silicon uses 128-byte cache lines); 64 bytes elsewhere.
pub(crate) const CACHE_LINE: usize = if cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
    128
} else {
    64
};

/// Pads and aligns a value to [`CACHE_LINE`] bytes to avoid false sharing
/// between concurrently accessed fields on different cores.
#[cfg_attr(any(target_arch = "x86_64", target_arch = "aarch64"), repr(align(128)))]
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    repr(align(64))
)]
#[derive(Debug, Default)]
pub(crate) struct CachePadded<T>(T);

impl<T> CachePadded<T> {
    /// Wraps `value` in a cache-line-aligned container.
    #[inline]
    pub(crate) const fn new(value: T) -> Self {
        Self(value)
    }
}

impl<T> Deref for CachePadded<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> DerefMut for CachePadded<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

const _: () = {
    assert!(align_of::<CachePadded<u8>>() == CACHE_LINE);
    assert!(size_of::<CachePadded<u8>>() == CACHE_LINE);
};
