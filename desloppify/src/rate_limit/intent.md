# desloppify/src/rate_limit

**Is.** The [reviewer's](../../intent.md) reservation of a provider
request slot, returning how long the caller should wait before an attempt.

## Owns
- [Token bucket](token_bucket.rs) starts full. Each refill interval
  earns one token up to capacity. Reservations can make the balance
  negative, placing later calls behind those already booked.
- [Adaptive pacing](adaptive.rs) increases the rate while busy, up to
  the ceiling. A throttle halves the rate down to the floor, at most
  once per cooldown. An ordinary failure leaves it uncut. A requested
  retry delay sets a lower bound on the next slot for either signal.
- Each successful `wait` reserves one slot under a mutex. A delay above
  `max_wait` returns the last error on retry or `Exhausted` on the
  first attempt. The limit is per reservation.

## Never
- No I/O, sleep, tasks, credentials, HTTP codes or provider libraries.
  The [Rig adapter](../agent/rig.rs) checks retryability, classifies
  failures and sleeps. The adaptive policy receives a `Classify` function.
- Take time through `Clock`. Only `SystemClock` reads `Instant::now`.
  Keep admission separate from the [agent's](../agent/intent.md)
  in-flight job cap.

## Contract
[Module API](mod.rs) provides `RateLimiter::wait`, `Clock`,
`SystemClock`, `Signal`, `Classify`, `Exhausted` and `BoxError`.
`token_bucket(TokenBucketConfig, clock)` and
`adaptive(AdaptiveConfig, classify, clock)` hide state and implementation.
[CLI configuration](../main.rs) converts RPM and growth to per-second units.

## Enforced by
[Limiter tests](../../tests/rate_limit.rs) use a manual clock to check
queueing, refill, refusal, cooldown, idle time, growth, rate bounds,
outage behavior and server waits. [Agent tests](../../tests/agent.rs)
exercise the provider-to-signal translation separately.

## Behind
December 2026. The manual-clock cases book calls sequentially and do
not check concurrent reservations. The bucket accepts a zero refill
interval even though earning tokens divides by it. Adaptive construction
asserts the floor and ceiling and clamps the start rate.

## Decided in
[Limiter design and configuration](../../README.md) ·
[Backend ownership](../../README.md#backends) ·
[Module index](../../../docs/MODULES.md)
