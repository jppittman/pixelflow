//! Numerical checks for the same computation under different schedules.
//! Use an operation-specific error bound for approximations and long sums.

pub(crate) fn close(got: f32, want: f32) -> bool {
    want.is_finite() && (got - want).abs() <= 8. * f32::EPSILON * want.abs().max(1.)
}

#[track_caller]
pub(crate) fn check_samples(got: &[f32], expected: &[f32]) {
    assert_eq!(got.len(), expected.len());
    for (i, (&sample, &want)) in got.iter().zip(expected).enumerate() {
        assert!(close(sample, want), "sample {i}: {sample} vs {want}");
    }
}
