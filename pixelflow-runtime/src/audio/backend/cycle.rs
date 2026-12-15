// The host removed the outer X wrap. Unlike a native kernel the linked
// body cannot fall back to floating-point modulo for fractional periods.
pub(super) fn samples(seconds: f32, rate: std::num::NonZeroU32) -> usize {
    pixelflow_core::Lattice::cycle_len(seconds, rate)
        .unwrap_or_else(|| panic!("audio cycle of {seconds}s cannot wrap exactly at {rate} Hz"))
}
