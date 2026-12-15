# PixelFlow Search

PixelFlow can choose different ways to evaluate the same field on a row,
a frame or a tile. This crate explores equivalent expressions and estimates
their cost. The [macro frontend](../pixelflow-compiler/README.md) and the
[runtime compiler](src/runtime.rs) both use it.

**Saturation** groups equivalent expressions in an e-graph. **Extraction**
chooses a program from those alternatives for the requested lattice.
The compiler can reuse the graph when the dimensions change.

## Saturate once, extract twice

This example uses the optimizer API directly. A shader author normally
uses [`Lattice::bake` or `Lattice::compile`](../pixelflow-core/README.md).

```rust
use pixelflow_ir::{ExprArena, LatticeShape, OpKind};
use pixelflow_search::egraph::{Optimizer, Vocabulary, insert};

fn main() {
    let mut arena = ExprArena::new();
    let y = arena.push_var(1);
    let root = arena.push_unary(OpKind::Sqrt, y);

    let mut optimizer = Optimizer::production();
    let mut graph = optimizer.egraph();
    let class = insert(&arena, root, &mut graph, Vocabulary::Runtime)
        .expect("the runtime vocabulary supports square roots");
    let stats = optimizer.saturate_term(&mut graph);

    let price = |extent| {
        let selected = Optimizer::production()
            .for_lattice(LatticeShape::new(extent))
            .extract(&graph, class, stats.clone());
        let (program, output) = selected.to_arena(&graph, class);
        assert_eq!(program.kind(output), OpKind::Sqrt);
        selected.cost.dag
    };

    assert_eq!(price([32, 1]), price([1920, 1]));
    assert!(price([1920, 1080]) > price([1920, 1]));
}
```

On a row-major traversal `sqrt(Y)` depends only on the row. Making the row
wider leaves the estimated work unchanged. Adding rows increases it.
For a single extraction, `Optimizer::run` combines the two steps.

## Deterministic optimization path

1. `Optimizer::production().egraph()` creates a graph with production rules.
   A bare `EGraph::new()` starts without rules.
2. The inserted term's size determines budgets for iterations, e-classes
   and rule applications. Saturation can stop before a fixpoint. A separate
   wall-clock safety ceiling panics if exceeded. It never picks the result.
3. The [extractor](src/egraph/extract.rs) compares a tree candidate and a
   sharing-aware candidate under a common DAG cost. If the sharing pass
   exceeds its memory budget, the tree candidate remains available.
4. `Optimized::to_arena` rebuilds the chosen program. The runtime links
   it to the caller's buffers and uniforms before code generation.

The [runtime cache](src/runtime.rs) keys a frozen graph by canonical
structure and saturation configuration. The [CPU code cache](../pixelflow-codegen/src/jit_cache.rs)
also includes the extent. A resize can reuse saturation while requiring
new native code.

## Cost model

Production uses `CostModel::latency_prior()`, a static table of estimated
operation costs. Extraction weights them by the number of evaluations given
the [dependencies of each expression](../pixelflow-ir/src/variance.rs).
The macro tier uses point pricing before the extent is known. The runtime
can price a whole traversal. `cost.tree` charges a shared child at each use.
`cost.dag` charges each distinct selected class once, with its evaluation
weight. These estimates provide neither a timing guarantee nor a proof of
global optimality.

For eligible pointwise [kernel applications](src/runtime/tiles/applications.rs),
a named call competes with its inlined expansion. Pricing uses the caller's
actual arguments. A retained body is linked before execution, so retaining
a call during search need not entail a per-pixel function call.

## Pixel traversal

Both CPU and Metal request [schedule alternatives](src/runtime/tiles.rs)
for packed pixel fields. For instance, the compiler can recognize
`floor(X / 10)` and `floor(Y / 16)` as cell indices and try a 10×16 tile.
It verifies each quotient over the pixel centers of its axis and requires
complete tiles. Tile-specific facts stay out of the shared e-graph.

Each backend implements `PixelCost` to price the frame and supported tiles.
A tie keeps the frame. The CPU can move cell reads outside the inner pixel
loops. Metal can group rows within a proven Y partition. The
[architecture map](../docs/MASTER_PLAN.md#extracting-alternative-traversals)
covers the measurements and the limits of each model.

## Provenance and research

The optional `provenance-journal` feature records node origins, applications
and class merges. `EpisodeLabels` traces the selected derivation to label
the applications it used. Run the report on a small illustrative corpus
from the workspace root.

```bash
cargo run --release -p pixelflow-search --example rule_report
```

A [saturation guide](src/nnue/guide/mod.rs) studies which rewrites to admit.
A `Reranker` instead scores candidate extractions. Both are research
interfaces. The production optimizer uses the deterministic rule sweep and
static prior. See the [research overview](../docs/MASTER_PLAN.md#three-different-jobs-for-learning)
and [measurement tools](../pixelflow-pipeline/).

## Test

```bash
cargo test -p pixelflow-search
```

See [budget determinism](tests/production_budget_determinism.rs) and
[ceiling behavior](tests/saturation_ceiling_env.rs) for the corresponding tests.

## License

[Apache License 2.0](../LICENSE.md)
