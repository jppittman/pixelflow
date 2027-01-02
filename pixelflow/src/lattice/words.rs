//! A table of 32-bit words as a discrete parameter.
//!
//! A [`DiscreteParam`] holds reals, and a word travels in one as the real
//! that shares its bits: every CPU path from the host slice to the lane moves
//! bits and never does arithmetic on them (`DiscreteParam::capture`, the
//! gather, `collapse_int_rows`). `WordParam` is that parameter typed as words,
//! so a reader gets [`Kernel<Word>`] and a writer gives `u32`s, and the reinterpretation
//! is written once, here.
//!
//! The table is an operand either way: [`WordParam::capture`] closes a kernel
//! over fixed words, and [`WordParam::snapshot`] supplies them per call, so a
//! table a training step rewrites is bound again and never recompiled.

use alloc::sync::Arc;
use alloc::vec::Vec;

use super::manifold::{DiscreteArgument, DiscreteParam};
use crate::{Kernel, Word};

/// A discrete parameter whose samples are 32-bit words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WordParam(DiscreteParam);

impl WordParam {
    /// Declare a distinct table of `extent` words, `[columns, rows]`.
    ///
    /// # Panics
    ///
    /// As [`DiscreteParam::new`]: on an empty extent.
    #[must_use]
    pub fn new(extent: [u32; 2]) -> Self {
        Self(DiscreteParam::new(extent))
    }

    /// The word at column `x`, row `y`, each floored and clamped to the
    /// table as any table read clamps.
    #[must_use]
    pub fn at(self, x: &Kernel, y: &Kernel) -> Kernel<Word> {
        self.0.nearest().at([x, y]).bits()
    }

    /// Each byte of `x` mapped through row `row` of this table, read as
    /// sixteen bytes ([`Kernel::<Word>::lookup`]).
    ///
    /// # Panics
    ///
    /// Panics unless the table is four words wide.
    #[must_use]
    pub fn lookup(self, row: &Kernel, x: &Kernel<Word>) -> Kernel<Word> {
        Kernel::<Word>::lookup(self.0.declaration(), row, x)
    }

    /// `kernel`, closed over `words` as this table's fixed contents.
    ///
    /// # Panics
    ///
    /// Panics unless `words` holds exactly one word per sample of the extent.
    #[must_use]
    pub fn capture(self, kernel: Kernel, words: &[u32]) -> Kernel {
        self.0.capture(kernel, reals(words).into())
    }

    /// `words` as this table's value for a call: what
    /// [`Manifold::with_inputs`](crate::Manifold::with_inputs) binds. The
    /// snapshot shares `words`' storage.
    ///
    /// # Panics
    ///
    /// Panics unless `words` holds exactly one word per sample of the extent.
    #[must_use]
    pub fn snapshot(self, words: &WordValues) -> DiscreteArgument {
        self.0.snapshot(Arc::clone(&words.0))
    }
}

/// The contents of a [`WordParam`], row-major, kept as the reals that share
/// the words' bits, which is how a table is bound.
#[derive(Clone, Debug)]
pub struct WordValues(Arc<Vec<f32>>);

impl WordValues {
    /// A table holding `words`.
    #[must_use]
    pub fn new(words: &[u32]) -> Self {
        Self(Arc::new(reals(words)))
    }

    /// Set word `index` to `word`, in place.
    ///
    /// # Panics
    ///
    /// Panics if `index` is past the end, or if a snapshot or a bound
    /// manifold still shares these words: a call in flight keeps the value it
    /// was given, so a table is rewritten only while nothing reads it.
    pub fn set(&mut self, index: usize, word: u32) {
        let words = Arc::get_mut(&mut self.0)
            .expect("a snapshot still shares these words: drop it before setting one");
        words[index] = f32::from_bits(word);
    }
}

/// Each word as the real with the same bits.
fn reals(words: &[u32]) -> Vec<f32> {
    words.iter().copied().map(f32::from_bits).collect()
}
