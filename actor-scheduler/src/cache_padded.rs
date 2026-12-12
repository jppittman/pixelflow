//! Cache-line padding for cross-core false-sharing isolation.
//!
//! Provides a single cache-line alignment policy shared across `actor-scheduler`
//! primitives.

use std::ops::{Deref, DerefMut};

/// Cache-line stride for false-sharing isolation.
///
/// The workspace targets `x86_64` (where the spatial prefetcher pairs adjacent
/// 64-byte lines) and `aarch64` (where Apple Silicon uses 128-byte cache lines),
/// so 128 bytes isolates both unconditionally.
pub(crate) const CACHE_LINE: usize = 128;

/// Wraps a value and aligns it to [`CACHE_LINE`] bytes to prevent false sharing
/// with adjacent fields on other cores.
#[repr(C, align(128))]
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
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

    #[test]
    fn cache_padded_isolates_adjacent_fields() {
        #[repr(C)]
        struct Layout {
            hot: CachePadded<AtomicU32>,
            cold: AtomicUsize,
        }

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
