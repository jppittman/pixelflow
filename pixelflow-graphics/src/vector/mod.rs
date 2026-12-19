//! Analytic coverage of oriented, closed quadratic paths in pixel space.
//! Text and illustrations supply their own outlines and materials. Apply
//! placement to the controls before splitting at the screen extrema.
//! Each paint operation combines signed areas before converting to coverage.
pub mod loop_blinn;
mod monotone;
pub mod outline;
pub use loop_blinn::{FillRule, PathPrograms, PathRows, Support, coverage_at};
pub use outline::{Affine, Contour, ContourError, Outline, Point, Segment};
