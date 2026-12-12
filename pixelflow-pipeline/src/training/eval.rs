//! Shared evaluation label and metric helpers for phase-3 harnesses.

use pixelflow_search::egraph::SaturationStop;

/// Which string label [`stop_name`] emits for [`SaturationStop::IterationCeiling`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CeilingLabel {
    /// Emits `"iteration_ceiling"`.
    IterationCeiling,
    /// Emits `"sweep_ceiling"`.
    SweepCeiling,
}

/// Expression-size tier label used across phase-3 evaluation tables.
#[must_use]
pub fn tier_name(node_count: usize) -> &'static str {
    match node_count {
        0..=10 => "blitz",
        11..=50 => "rapid",
        _ => "classical",
    }
}

/// Truncation loss in percent: how much worse `cost_b` is than `cost_4b`.
/// A positive cost against a free (0-cost) reference is unboundedly worse,
/// never 0%.
#[must_use]
pub fn loss_pct(cost_b: usize, cost_4b: usize) -> f64 {
    if cost_4b == 0 {
        if cost_b == 0 { 0.0 } else { f64::INFINITY }
    } else {
        (cost_b as f64 - cost_4b as f64) / cost_4b as f64 * 100.0
    }
}

/// Stable string vocabulary for [`SaturationStop`], parameterized over the
/// ceiling label each harness emits.
#[must_use]
pub fn stop_name(stop: SaturationStop, ceiling: CeilingLabel) -> &'static str {
    match stop {
        SaturationStop::Quiesced => "quiesced",
        SaturationStop::ApplicationBudget => "app_budget",
        SaturationStop::MintedCap => "class_cap",
        SaturationStop::IterationCeiling => match ceiling {
            CeilingLabel::IterationCeiling => "iteration_ceiling",
            CeilingLabel::SweepCeiling => "sweep_ceiling",
        },
        SaturationStop::Timeout => "timeout",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier_name_boundaries() {
        assert_eq!(tier_name(0), "blitz");
        assert_eq!(tier_name(10), "blitz");
        assert_eq!(tier_name(11), "rapid");
        assert_eq!(tier_name(50), "rapid");
        assert_eq!(tier_name(51), "classical");
    }

    #[test]
    fn loss_pct_handles_zero_reference() {
        assert_eq!(loss_pct(0, 0), 0.0);
        assert!(loss_pct(5, 0).is_infinite() && loss_pct(5, 0).is_sign_positive());
        assert!((loss_pct(120, 100) - 20.0).abs() < 1e-12);
    }

    #[test]
    fn stop_name_respects_ceiling_label() {
        assert_eq!(
            stop_name(SaturationStop::Quiesced, CeilingLabel::IterationCeiling),
            "quiesced"
        );
        assert_eq!(
            stop_name(
                SaturationStop::ApplicationBudget,
                CeilingLabel::SweepCeiling
            ),
            "app_budget"
        );
        assert_eq!(
            stop_name(SaturationStop::MintedCap, CeilingLabel::IterationCeiling),
            "class_cap"
        );
        assert_eq!(
            stop_name(SaturationStop::Timeout, CeilingLabel::SweepCeiling),
            "timeout"
        );
        assert_eq!(
            stop_name(
                SaturationStop::IterationCeiling,
                CeilingLabel::IterationCeiling
            ),
            "iteration_ceiling"
        );
        assert_eq!(
            stop_name(SaturationStop::IterationCeiling, CeilingLabel::SweepCeiling),
            "sweep_ceiling"
        );
    }
}
