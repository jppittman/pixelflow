//! Cache-line padding for cross-core false-sharing isolation.
//!
//! Provides a single target-specific cache-line alignment policy shared across
//! `actor-scheduler` primitives (such as the SPSC ring buffer and doorbell).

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

/// Wraps a value and aligns it to [`CACHE_LINE`] bytes to prevent false sharing
/// with adjacent fields on other cores.
#[repr(C)]
#[cfg_attr(any(target_arch = "x86_64", target_arch = "aarch64"), repr(align(128)))]
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    repr(align(64))
)]
pub(crate) struct CachePadded<T>(T);

impl<T> CachePadded<T> {
    /// Wraps `value` on its own cache line.
    #[must_use]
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
    use std::sync::atomic::{AtomicU32, AtomicUsize};

    assert!(align_of::<CachePadded<u8>>() == CACHE_LINE);
    assert!(size_of::<CachePadded<u8>>() == CACHE_LINE);
    assert!(align_of::<CachePadded<AtomicU32>>() == CACHE_LINE);
    assert!(size_of::<CachePadded<AtomicU32>>() == CACHE_LINE);
    assert!(align_of::<CachePadded<AtomicUsize>>() == CACHE_LINE);
    assert!(size_of::<CachePadded<AtomicUsize>>() == CACHE_LINE);
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

    #[test]
    fn cache_padded_matches_target_cache_line() {
        assert_eq!(align_of::<CachePadded<AtomicU32>>(), CACHE_LINE);
        assert_eq!(size_of::<CachePadded<AtomicU32>>(), CACHE_LINE);
        assert_eq!(align_of::<CachePadded<AtomicUsize>>(), CACHE_LINE);
        assert_eq!(size_of::<CachePadded<AtomicUsize>>(), CACHE_LINE);
    }

    #[test]
    fn cache_padded_isolates_adjacent_fields() {
        #[repr(C)]
        struct Layout {
            hot: CachePadded<AtomicU32>,
            cold: AtomicUsize,
        }

        assert_eq!(align_of::<Layout>(), CACHE_LINE);
        assert_eq!(offset_of!(Layout, hot), 0);
        assert!(offset_of!(Layout, cold) >= CACHE_LINE);

        let mut layout = Layout {
            hot: CachePadded::new(AtomicU32::new(7)),
            cold: AtomicUsize::new(11),
        };
        assert_eq!(layout.hot.load(Ordering::Relaxed), 7);
        *layout.hot.get_mut() = 9;
        assert_eq!(layout.hot.load(Ordering::Relaxed), 9);

        let hot_addr = std::ptr::from_ref(&*layout.hot) as usize;
        let cold_addr = std::ptr::from_ref(&layout.cold) as usize;
        assert_eq!(hot_addr % CACHE_LINE, 0);
        assert_ne!(hot_addr / CACHE_LINE, cold_addr / CACHE_LINE);
    }
}
