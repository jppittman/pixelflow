# A fold over a singleton inverse image

For a fold whose excluded term is the identity, suppose at most one
index maps to the query. The entire fold then equals its body at the
inverse image when that point belongs to the domain. It equals the
identity otherwise. Nothing in the proof requires a particular body,
combiner or coordinate.

The [rule](../../pixelflow-search/src/egraph/fold_rules/fiber.rs) accepts
a direct projection or addition and subtraction with the index of an
enclosing fold. It keeps the outer fold and its stride. It proves the
inner stride is one and checks literal bounds and the largest possible
index sum. A fractional query is rejected before inversion. Otherwise
a large offset could round it onto the integer lattice. A query that
reads the eliminated index, would be captured by a nested fold or would
introduce a coordinate into a value bound cannot be substituted.

For example, given two arrays a and b, consider

```text
f(x) = sum over i, j with i+j = x of a(i) b(j)
     = sum over i with x-i in the second domain of a(i) b(x-i)
```

For two inputs of length n this gives linear work per output and
quadratic work for the complete result. A scalar query does not require
the other outputs. Extracting the substituted body also works with
different outer and inner operations and terms that depend on both indices.

## Prepared execution

I built the [same example](../../pixelflow-core/examples/fibers.rs)
in release mode on Apple silicon on the parent tree of this change
and with the new rule. Run `cargo run --locked --release -p pixelflow-core --example fibers`.
Each row shows a median over five processes per revision. I alternated
which binary ran first in each pair. The timed interval covers 100
complete pulls of 2n+1 outputs after compilation. The example checks
the results against an independent reference outside that interval.

| n | Earlier folds | Selected folds | Earlier µs | Selected µs |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0 | 0 | 3.375 | 4.333 |
| 17 | 2 | 1 | 227.417 | 31.208 |
| 64 | 2 | 1 | 20520.834 | 406.542 |
| 127 | 3 | 1 | 141595.958 | 1600.625 |

Both four-element results unrolled completely. The new extraction was
slower there by about one microsecond per hundred pulls. Fold counts
describe the emitted expression, including any unrolled or peeled parts.
These measurements exclude compilation. New alternatives can increase
graph size. For 127 elements the chosen expression grew from 41 to 264
nodes while removing the nested traversal.

The [integration tests](../../pixelflow-core/tests/unique_fiber.rs)
exercise independent snapshots, mixed comparisons, exactness, reflection,
nonidentity branches, ambiguous preimages and nested binders.
