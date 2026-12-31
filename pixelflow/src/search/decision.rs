//! A decision prices an observation in the units of its alternatives.
//! The caller supplies the legal choices and tie order. Coefficients have
//! the exact shape of measurements, with one stable order for export.

/// A score above u128 is a bad input to the model. Check it even in release
/// builds, before the consumer can interpret it as a cheap alternative.
#[inline]
pub(crate) fn dot<W: Into<u128>, const N: usize>(inputs: [u128; N], weights: [W; N]) -> u128 {
    inputs
        .into_iter()
        .zip(weights)
        .try_fold(0_u128, |sum, (x, w)| {
            sum.checked_add(x.checked_mul(w.into())?)
        })
        .expect("decision score exceeds u128")
}

/// A decision has its own units. Never allocate or scan columns belonging
/// to an unrelated comparison in the hot candidate loop.
macro_rules! features {
    (weight = $weight:ty; $(#[$doc:meta] $name:ident,)+) => {
        /// Stable export order for observation and coefficient rows.
        pub const COLUMNS: &[&str] = &[$(stringify!($name)),+];

        /// Measurements and weights share column names and order.
        #[derive(Clone, Copy, Default, Debug, Eq, PartialEq, Hash)]
        pub struct Features<T> { $(#[$doc] pub $name:T,)+ }
        impl<T> Features<T> {
            /// Import a dense vector in the declared column order.
            #[must_use]
            pub fn from_row(row: [T; COLUMNS.len()]) -> Self {
                let [$($name),+] = row;
                Self { $($name),+ }
            }
            /// One row for a design matrix or coefficient table.
            #[must_use]
            pub fn row(self)->[T; COLUMNS.len()] { [$(self.$name),+] }
        }
        /// Observations before weighting.
        pub type Inputs = Features<u128>;
        /// Nonnegative fixed-point coefficients. All competing rows share a scale.
        pub type Weights = Features<$weight>;

        impl Inputs {
            /// Apply a matrix of coefficient rows in the declared column order.
            ///
            /// # Panics
            /// Every dot product must fit in a u128.
            #[must_use]
            pub fn project<const R: usize>(self, matrix: [Weights; R]) -> [u128; R] {
                matrix.map(|weights| weights.dot(self))
            }
        }

        impl Weights {
            /// Useful for defining const sparse coefficient rows.
            pub const ZERO:Self=Self { $($name:0,)+ };

            /// Visit weights in the order of the matching observation.
            #[must_use]
            pub fn named(self) -> [(&'static str, $weight); COLUMNS.len()] {
                [$( (stringify!($name), self.$name) ),+]
            }

            /// Change weights by the same column names used in observations.
            pub fn named_mut(&mut self) -> [(&'static str, &mut $weight); COLUMNS.len()] {
                [$( (stringify!($name), &mut self.$name) ),+]
            }

            /// Multiply one observation by one row of coefficients.
            ///
            /// # Panics
            /// An unrepresentable cost is a model error.
            #[must_use]
            #[inline]
            pub fn dot(self, inputs: Inputs) -> u128 {
                $crate::search::decision::dot(inputs.row(), self.row())
            }
        }
    };
    ($(#[$doc:meta] $name:ident,)+) => {
        $crate::search::decision::features! { weight = u32; $(#[$doc] $name,)+ }
    };
}

pub(crate) use features;
