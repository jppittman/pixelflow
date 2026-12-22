# pixelflow-ml

**Is.** An experiment in representing similarity and attention through finite basis coefficients. A direction can be projected onto the same real spherical harmonics used in [lighting](../pixelflow-graphics/src/lighting.rs). A query then uses a dot product.

## Owns
- [Feature maps and attention](src/graphics.rs). A map transforms a kernel for composition with other expressions. Harmonic attention keeps one coefficient vector per value channel and one for the shared normalization.
- The experiment re-exports `Sh2`, `ShFeatureMap`, `ShCoeffs` and `SH_NORM` from [core harmonics](../pixelflow-core/src/harmonics.rs). Keep the basis, order and normalization there so rendering and experiments agree.

## Never
- No rendering backend, lane type or lattice schedule. Feed composed expressions through [core](../pixelflow-core/intent.md) like other kernels.
- Compiler guides live in [search](../pixelflow-search/src/nnue/intent.md). Their datasets, training and benchmarks live in [pipeline](../pixelflow-pipeline/src/training/intent.md). The crate name does not make it their owner.

## Contract
- [Feature selection](Cargo.toml) exposes [graphics](src/lib.rs) by default. With `graphics` disabled the crate provides no feature maps.
- `FeatureMap: Send + Sync` defines `apply(&Kernel) -> Kernel` and `dim`. `EluFeature` implements it. `RandomFourierFeature::new` holds frequencies.
- `HarmonicAttention::accumulate` adds key coefficients scaled by each value and updates the denominator once. `query` divides each dot product by the query's denominator dot product floored at `1e-6`. `reset` clears both.
- `LinearAttention::new` and `reset` provide storage for general maps. The harmonic implementation is the one with query and accumulation.

## Enforced by
- [In-file tests](src/graphics.rs) check the compiled ELU and projected direction against scalar expressions, feature dimensions, accumulation and reset. [Feature checks](../scripts/check-feature-matrix.sh) build the optional boundary.

## Behind
- As of 2026-12-22 attention accumulation runs scalar loops over owned coefficients. The [schedule proposal](../docs/codegen/2026-10-15-a-schedule-is-a-factorization.md) describes general contractions over kernels.
- `accumulate` and `query` silently limit processing to overlapping slice lengths. A short value can change the denominator for channels it skipped. Validate the configured dimension before mutation and cover mismatches before using this as a production layer.

## Decided in
[Module map](../docs/MODULES.md) · [Denotation, discrete kernels](../docs/DENOTATION.md) · [Open experiment D4](../docs/archive/plans/2026-09-01-dead-code-with-ideas.md) · [Kernel with a lattice](../docs/archive/plans/2026-09-06-kernel-with-a-lattice.md)
