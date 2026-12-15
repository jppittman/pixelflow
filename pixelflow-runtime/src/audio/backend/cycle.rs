// The host removed the outer X wrap. Unlike a native kernel the linked
// body cannot fall back to floating-point modulo for fractional periods.
pub(super) fn samples(seconds: f32, rate: std::num::NonZeroU32) -> usize {
    let samples = f64::from(seconds) * f64::from(rate.get());
    assert!(
        (1.0..=f64::from(1_u32 << f32::MANTISSA_DIGITS)).contains(&samples)
            && samples == (samples as usize) as f64,
        "audio cycle of {seconds}s cannot wrap exactly at {rate} Hz"
    );
    samples as usize
}
