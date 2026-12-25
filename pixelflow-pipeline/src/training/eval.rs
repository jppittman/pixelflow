//! Shared evaluation label and metric helpers for phase-3 harnesses.

use pixelflow_search::egraph::native::SaturationStop;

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

/// Stable string vocabulary for [`SaturationStop`].
#[must_use]
pub fn stop_name(stop: SaturationStop) -> &'static str {
    match stop {
        SaturationStop::Quiesced => "quiesced",
        SaturationStop::ApplicationBudget => "app_budget",
        SaturationStop::MintedCap => "class_cap",
        SaturationStop::IterationCeiling => "iteration_ceiling",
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
    fn stop_name_maps_all_variants() {
        assert_eq!(stop_name(SaturationStop::Quiesced), "quiesced");
        assert_eq!(stop_name(SaturationStop::ApplicationBudget), "app_budget");
        assert_eq!(stop_name(SaturationStop::MintedCap), "class_cap");
        assert_eq!(
            stop_name(SaturationStop::IterationCeiling),
            "iteration_ceiling"
        );
        assert_eq!(stop_name(SaturationStop::Timeout), "timeout");
    }
}
