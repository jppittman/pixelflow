# Choosing the inner sweep on a rectangle

**Date** 2026-12-23

[Expression cost](2026-12-22-expression-cost-is-a-matrix.md) separates work, visits and prices.
The [sweep comparison](../../pixelflow-search/src/runtime/tiles/sweep.rs) applies this to a single compiled rectangle. It takes the actual target lane count after linking, before substituting the lattice binders. Both choices use the same selected expression.

## What can move

Let B be the number of complete SIMD batches along X and H the number of rows. Each lane still names one X coordinate and each vector store still writes adjacent locations at the original pitch. A row sweep advances X in the inner loop. A column sweep advances Y there. Independent stores can change order because the rectangle has one writer per output and the expression reads immutable inputs. Every reduction inside the value retains its original bounds and accumulation order.

[Collapse](../../pixelflow-codegen/src/program/lattice.rs) keeps a product of adjacent batches grouped. Mixed-width tails, single rows and raw guarded reads stay on the original traversal. These are constraints on the alternatives currently emitted. Prices never override a constraint.

## What gets priced

| Visits | Invariant | X | Y | XY |
| --- | ---: | ---: | ---: | ---: |
| Lower bound | 1 | B | H | BH |
| Rows | 1 | BH | H | BH |
| Columns | 1 | B | BH | BH |

Subtract the lower bound from each alternative. If u and v are the target prices of one visit to the X and Y rows of the shared operation matrix, the excess axis work is B(H−1)u or H(B−1)v. The [tile work implementation](../../pixelflow-search/src/runtime/tiles/work.rs) accounts for shared dependencies and reduction scopes. The comparison uses no per-pixel speed measurements at compile time.

A pitched inner sweep changes how much adjacent work the machine can overlap. The initial [decision rows](2026-12-22-search-decision-matrices.md) charge for this using mixed issue work, the longest remaining mixed dependency chain, and store count. The mixed chain stops at already-available axis operands. Both candidates publish the same five features through the search observer. Lower price wins, with ties going to rows.

| Candidate | Excess X | Excess Y | Mixed work | Mixed depth × BH | Vector stores |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rows | 64 | 0 | 0 | 0 | 0 |
| Columns | 0 | 64 | 1 | 24 | 128 |

The scale of 64 allows fractional relative weights in integer coefficients. The comparison goes through the existing [SearchModel](../../pixelflow-search/src/egraph/decision.rs). Targets can reprice either row. No shader name, source pattern, resolution threshold or ISA-specific code enters this decision.

## Checks and limits

The [emission test](../../pixelflow-codegen/src/pipeline.rs) uses opposing prices on the same input. It checks the observer, nonzero origins, padded pitch, mixed masks, a reduction and a partial batch. With the `schedule-experiment` feature, `emit::compile_term_with_schedule` accepts the same model to isolate the schedule after extraction. To force an order in a measurement, zero both rows and set the other order's store coefficient to one.

The initial calibration used 120 synthetic expressions at 64×64, 960×8 and 960×4 on an Apple M2 Max. Training grouped the extents of an expression together. The costs are a prior for other processors. A separate test used the twelve refinement shaders and 36 fresh processes. Each process interleaved two row copies and one column copy over 18 rounds. Every output bit matched between sweeps, including a nonfinite sample. The production code matched the forced winner. At 64×64 the geometric mean of execution time fell 9.30% relative to rows. Torus and Fractal Tree selected columns. Always taking columns raised that mean by 0.15%.

The sweep comparison tests a fixed extraction. An independent check of that extraction against the authored expression found large differences near a floor in Frost and Fractal Tree. On the ten passing the training screen, the geometric mean fell 4.97% and the sum of times fell 0.54%. The automatic choice missed faster column orders on Lace and Fern. The timing result describes native kernel execution on this target and excludes presentation, frame planning and compilation.
