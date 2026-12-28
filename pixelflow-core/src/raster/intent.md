# pixelflow-core/src/raster

**Is.** [Core’s](../../intent.md) persistent team of CPU workers for a synchronous
pass over a borrowed output.

## Owns
- [Rasterizers](mod.rs) lends a pass to one mailbox per worker on its own
  [run queue](../../../actor-scheduler/intent.md). Each band is a message. The
  mailboxes' inboxes share a counter that hands out disjoint bands.
  A completion fence publishes the writes back to the lender.
- Whole pitched bands keep padding out of the sample domain. Long single rows
  and shallow dense planes can divide into spans. `Raster::fill` recovers
  absolute indices at partial rows and wraps periodic demands at the seam.
- The [native host](native.rs) grows a thread-local pool, reuses it across
  frames and joins the workers after closing their inboxes. [Standalone WASI](wasi.rs)
  fills on the calling thread. The [browser driver](../../../pixelflow-runtime/src/platform/web/intent.md)
  supplies its own `WorkerSpawner` for parallel frames.

## Never
- A worker cannot keep a callback or mutable slice beyond the loan. Even on
  unwind all loans must return before the borrowed pass goes out of scope.
- Do not choose a colour format or compile a shader here. The
  [graphics scene](../../../pixelflow-graphics/src/render/scene.rs) checks packing.
  The [lattice program](../lattice/intent.md) owns each region’s compiled loop.

## Contract
- [`Rasterizers::new` and `threads`](mod.rs) create and report the active team.
  `run` partitions indices. `render` lends whole pitched rows including padding.
- `pixel_claims` and `pixels` use the same partition. Packed `u32` output samples
  pixel centres and writes logical columns only. Dense `f32` output from the
  [CPU adapter](../lattice/backend/cpu.rs) uses indices. Each worker scopes
  [FastMathGuard](../fastmath.rs) to the region write.

## Enforced by
`Loan::drop` records an abandoned claim. `Join::drop` waits for pending loans
and reports failure unless the caller is already unwinding. [Tests](tests.rs)
cover exactly-once rows, reused workers, partial spans, padding, periodic wrap
and publication of deferred producers. [Native tests](native.rs) check team
reuse when the requested size changes.

## Behind
As of December 2026 each rendering thread has a queue of its own, apart from the
runtime's. The caller waits for its pass, so on a shared queue a caller that is
itself a worker could wait for bands nobody is free to draw.

As of 2026-12-22 a pass waits for its last loan. The choice of dense spans
and the minimum work for native parallel dispatch both use fixed multiples
of `Manifold::SPAN_WORDS`. Test them together when changing partition policy.

## Decided in
[Evaluation](../../../docs/DENOTATION.md#5-the-lattice-and-evaluation) ·
[Actor transducers](../../../docs/runtime/actor-scheduler-mealy-transducer.md) ·
[Module map](../../../docs/MODULES.md)
