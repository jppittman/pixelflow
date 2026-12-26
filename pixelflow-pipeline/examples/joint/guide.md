# Joint timing credit

[Compiler paths](../../../docs/COMPILER_PATHS.md) · [Decision matrices](../../../docs/compiler/2026-12-22-search-decision-matrices.md) · [Coefficient schema](../../../pixelflow-search/src/egraph/decision/coefficients.rs) · [Timing harness](../../src/jit_bench/lattice.rs)

[The trainer](../joint_credit.rs) estimates how changing a complete price row affects the execution time of the final program. This is an offline experiment. It never installs a checkpoint in production.

## Register a decision once

Add the site and matrix field path to the [registry](../../../pixelflow-search/src/egraph/decision/coefficients.rs).
Use a new revision group when earlier checkpoints must remain loadable. Group all rows
introduced together under that revision. Mark a search limit with `[budget]`.
The field's named weights supply the columns. The trainer, replay, attention gates
and controls derive their sizes and ordering from these labels. The census fails
with the names of any unexposed decisions. A new decision still needs a real
training case if existing inputs never exercise it.

Fixed-budget fits preserve every row marked `[budget]`. The unrestricted
trainer can shorten refinement by halving the available credits or doubling
the charge for each unit of extraction work. The latter keeps unit debits
positive. Both decisions first appear in registry revision 4.

[Python audits](decision_registry.py) read the [Rust export](../../../pixelflow-search/examples/decision_schema.rs)
once per process. To archive the schema with a run or replay without Cargo, run
the following in the checkout used for the experiment.

```sh
cargo run --quiet --release --locked -p pixelflow-search --example decision_schema > "$RUN/decisions.tsv"
export PF_DECISION_SCHEMA="$RUN/decisions.tsv"
python3 -B pixelflow-pipeline/examples/joint/decision_registry_test.py
```

The version tag in a policy selects its exact row and column labels. A dense TSV
has no tag, so its full key set must match one registered revision. Dropping
all rows introduced in a revision is indistinguishable from supplying a complete
earlier table. Paired endpoints must use the same schema. A newer worker leaves
later decisions at platform defaults when installing a legacy checkpoint.

## Native band coverage and checkpoint compatibility

The [band case](frames.rs) renders a 64×36 lantern scene. Its final four rows permit either a short entry for every worker call or a full entry plus a short tail. The `bands.cover` row prices calls and retained code bytes. Each arm measures the selected implementation after compilation. These observations measure execution time. They do not by themselves assign a price to storage.

Version 1 predates this choice. Replaying its original split excludes the band case and projects the registered rows before numbering decisions. Its native entries keep the platform coverage policy. Current runs include the band case in training. A table with just one of the two band coefficients fails validation, as do unknown labels and duplicate coefficients.

## What the derivative means

At each epoch, give every named row two possible price vectors. The current vector is option 0. A bounded integer perturbation is option 1. For a training input, independently draw the other rows with probability 1/8 of taking their proposed values. Keep those draws fixed across the pair. All uses of the intervened row share one selector. Recompile from the authored kernel in both arms.

Let L0 and L1 be the two terminal costs conditional on these other draws. The conditional expected loss is (1 − p)L0 + pL1. Its derivative with respect to this selector probability is exactly L1 − L0. Averaging over the other draws estimates the corresponding derivative of the product distribution. Upstream choices get credit for changes downstream. No derivative of a hardware clock or discrete compiler instruction is assumed. This is one sampled direction per **row** per epoch. Individual weights and individual uses of that row do not have independent derivatives.

[The update](train.rs) uses medians in femtoseconds per output. A repeated native image with matching arguments, or an unchanged Metal dispatch on the same program, contributes zero. A proposal needs a majority of faster distinct pairs and a summed improvement exceeding 1% of affected reference time. Updates project together at the end of the epoch. This heuristic may accept a row supported by just one distinct image. Interactions and different sampling pools mean the projected checkpoint can lose on validation.

The census stratifies cases by which comparisons are reached. Kernels skipped by this sampling plan cannot provide evidence about the row. If the allocator schedules no moves at stock prices, a second census holds the register reuse home weight at 2. The paired trials for that conditional decision keep it fixed in both arms. Each observation records the stage, context, target and seed. [audit.py](audit.py) rechecks the projections and separates attempts, visits, changed images, gradients and accepted updates.

## Where the time comes from

- [Flat](flat.rs) uses fresh graphs, production extraction at 64×64 and the same policy through allocation. [Named rows](special.rs) also include inlining, calls, sweeps and products.
- [Sequences](sequence.rs) pay for each selected producer once and the residual on all 16 frames of a resting binding. Only declared grids permit reconstruction.
- [Traversal](tiled.rs) executes a full frame or its actual tile dispatches, including index and origin handling.
- [Guided search](guided.rs) uses the historical training split, with 24 applications allowed. It replaces the four deterministic sweep controls. A binding graph already above the sampled class cap can exhaust its budget at insertion.
- [Metal](metal.rs) measures the chosen traversal, height and extraction with the supplied model. Use device timestamps and compare both shader source and grid before cancelling a contrast. The opt-in feature requires a compatible device. CPU-only runs have no evidence about this row.

[The held-out comparison](../joint_eval/compare.py) uses a separate process per shader, checkpoint and repetition. Its [build helper](../joint_eval/build_paired.py) lets both workers use the same macro expansion before runtime optimization. The input, parameters, extent, search limits and output buffers remain auditable. Floating differences across legal algebraic alternatives are reported. Replicas must agree.

See the [December 24 measurement](../../../docs/results/2026-12-24-joint-timing.md) for reproduction and limitations.

## Pair interactions

[Four-way interventions](factorial.rs) compare two alternative price rows against a common baseline. Each job compiles 00, 10, 01 and 11 independently. XOR across the four values is the exact mixed derivative of a Boolean observation, such as whether a later decision ran. Compute reachability normally inside each program. The XOR is across interventions.

Keep [program identity](../../src/jit_bench/lattice.rs) separate from performance. A nonzero derivative of a one-hot program ID can reflect two independent edits. Diagonal copies can have zero parity and still have a nonzero timing contrast. Skip clocks only when the positive and negative terms cancel for every assignment of times to program IDs. Otherwise measure the complete programs and compute T11 − T10 − T01 + T00. Keep both rows only when the joint result warrants it.

[Plan](plan.py) uses the training census. [Confirmation](confirm.py) schedules every measurable contrast, [analysis](interactions.py) checks the logged values and [transfer](transfer.py) freezes an experimental pair from training inputs. The [held-out ablation](../joint_eval/pair_ablation.py) and [forced-width check](../joint_eval/check_widths.py) are downstream diagnostics. See [results and reproduction](../../../docs/results/2026-12-24-boolean-row-pairs.md).

## Learning pair interactions during the fit

Run [joint_credit](../joint_credit.rs) in `first` or `second` mode for the same enlarged split, initial proposal stream and validation rule. Keep Metal enabled to collect evidence for every decision row. Additional [training probes](probes.rs) reuse predicates across independent producers. The sheet probe stays in validation. Their census and the pair sampler have separate random streams to avoid perturbing the matched starting directions.

The [second-order step](train/second.rs) runs inside each epoch, before the next proposal. The four programs share the epoch incumbent except for the selected proposal rows. All uses of a row move together. The initial case comes from the stock census, with priority for programs that changed under either marginal intervention. A cancelling first case ends the sample for that pair. This is a search budget decision. No conclusion about the pair on other inputs follows. Otherwise the step probes up to the configured number of contexts. Cases without joint exposure still get one attempt at finding an enabling edit. The Metal adapter compares the actual program and grid on all four corners. A change of traversal can expose a run-height choice that was previously absent.

For reference time Tj and corner i, the observation bit is [100 Ti < 98 Tj]. XOR the four corner observations separately at each of the four references. The low bit is the Boolean mixed derivative using the incumbent as reference. Only this bit participates in promotion. The other three bits are logged. A zero low bit rejects a move even when its signed contrast looks favorable. For instance, a single improvement and a joint improvement can cancel in that bit. A threshold crossing by itself also carries no credit. Require a negative signed contrast exceeding 2% of incumbent time and a joint win by more than 2% against every alternative. The unit tests include both exclusions.

Repeat an initially positive case twice. Sum the per-case median savings relative to the best other corner, in parts per million. Try the highest totals first. Every tentative addition recompiles the training set. Require an improvement of 20,000 in summed relative ppm across the set. On 36 inputs this is about 0.056 percentage points of mean improvement. Overlapping pairs share the same row setting. Compare marginal updates alone, confirmed pair updates alone and their union on all training kernels, keeping the incumbent on a tie with it. Use the selected table for the next epoch. The validation split selects the frozen checkpoint, including the option of no changes.

In first and second mode the evaluation worker receives a coefficient table. The interactions influence the choice of that table during training. There is no inference-time pair scan or learned per-expression gate. The [independent audit](mixed_audit.py) reconstructs the derivatives, repetitions, ordering, accepted additions and validation choice, and writes a counterfactual table that omits changes due only to cross-stage updates. The stage labels are for reporting. They play no role in the update.

For a long fit, [lattice measurements](../../src/jit_bench/lattice.rs) check the original hardware reference immediately before and after a timed intervention. A failed check discards every sample in that block and retries all arms. A persistent regime change aborts the fit. The comparator never consumes an incomplete block. Sequence, tile and Metal adapters retain their own clocks.

For an interrupted second-order fit with a verified prefix through the final epoch, `joint_credit resume-verified SOURCE NEW_DIRECTORY` replays records in order and restarts at the missing job. The [replay implementation](train/replay.rs) rebuilds the projections and checks stock prices, proposals, corpus, selector seeds and actions. Only use this for a matching build and inputs with independently verified timing records. It cannot establish the provenance of arbitrary files. The record files need complete final lines. Do not use records from the old session-wide clock after a regime-change error. Run the audit against the completed directory.

[Fresh confirmations](recheck.py) rerun confirmed training cases at their original epoch incumbent. A failed worker is logged, discarded and retried as a whole. The [reference comparison](../joint_eval/compare.py) accepts a second frozen matrix via `--reference` for the slot normally occupied by stock. See the [two-epoch results](../../../docs/results/2026-12-24-online-pair-training.md).

## Attention on the ordered expression

In attention mode, [the encoder](../../../pixelflow-codegen/src/dag_query.rs) takes a closed, authored expression before selection. It includes reachable named bodies. Parameter slots, literals and directed ports are structural. Runtime values of uniforms, shader names, timing labels, arena indices and shader ordinals are absent. Repeated readers and the order of the producers they read matter. A sketch collision can affect cost prediction only. Keep equality and cache identity independent of the sketch.

[The head](../../../pixelflow-codegen/src/dag_attention.rs) has one 513-bit column per decision row. Append a constant bit to the packed 512-bit query. For action key eᵣ and GF(2) matrix A, the score is qᵀAeᵣ. The two values associated with this key are the incumbent row and one proposed row. Each row receives the same source query. This is a binary hard choice. The generated policy feeds the real compiler before search. A compile observes one row setting across all uses. Ordinary cost comparisons still consume the local inputs, target prices, sharing, legality and demand.

In two rows the selected program can also rank live alternatives. The extra high bit is (qᵀAeᵣ) parity(k), a rank-one bilinear score, with the linear score settling ties. Rule keys use the stable rule label digest. [Binding keys](../../../pixelflow-search/src/egraph/decision/action_key.rs) include ordered port roles and the producer operator sets for the matched action. Plans expose the port record only. The fresh graph supplies bindings and the legal value. The head never constructs a fractional rewrite. The key direction is fixed in this pilot. It does not have a freely trainable matrix per rule, an updated whole-graph query on every step, a learned stop decision or a learned history of earlier matches.

### Scheduled training products

For a fixed corpus let M have one row per query bit and one column per case.
The last row is the constant intercept. The [forward projection](../../../pixelflow-codegen/src/packed/projection.rs)
is W M over GF(2). Changing one coefficient toggles a packed mask of
cases in the affected decision row. A [batched policy](../../../pixelflow-codegen/src/dag_attention/batch.rs)
uses the same projection across repeated matched comparisons. Binding still
installs the selected endpoints and live hooks on each case's own prior.

For the backward pass let G hold signed case credits for single flips and
mixed residuals. The gains are G Mᵀ with support bits interpreted as zero or
one. The Boolean derivative determines the sign. Repeated timing gains add
with multiplicity. On an update, change the cached projection by
(G′ − G) Mᵀ. A pair's total gain includes both singles and its mixed residual.
Matched nominations instead use a row per observed intervention and retain
their separate bias arm. Identical query supports are projected once per
step, with the original tie order for each objective.

The [work matrix](../../../pixelflow-search/src/contraction/rows/updates.rs)
prices a dense product, a sparse rebuild and an exact incremental update.
They compete on the [packed product frontier](../../../pixelflow-search/src/contraction/rows.rs).
Dense parity uses the platform prediction when available. The sparse,
delta and signed prices are initial estimates. Changing them must preserve
the update log and checkpoint. An unavailable previous result rules out
an incremental step. A fixed zero head has a known zero product.
`PF_PATH_AUDIT=1` reports the chosen training traversals. The data
collection protocol and live single-query compiler path are unchanged.

### What is fitted

One round collects the two- and four-way interventions, including the live key directions. The measurements force each endpoint. The output table from the earlier projection is retained for diagnosis. [The attention fit](train/attention.rs) consumes the individual measurement records before pooling, including cases where a global row update would be rejected. It does not consume that output table, the validation measurements, or the twelve evaluation shaders. Do not apply attention training to records collected with different key semantics.

Each measured case supplies Boolean error tables weighted by integer relative timing. Marginals need a 2% difference. For pairs a signed contrast magnitude above 2% is required. A joint-only win must pass the confirmation protocol above. Both gain and regression cuts can supply mixed evidence. Only a threshold table with odd parity carries a Boolean interaction. Replicas whose timing contrast cancels supply none. This is a sparse surrogate loss on recorded interventions. Its minimum need not minimize the running time of their composition.

For a flip of one query coefficient in row x the selector changes by qᵢ. Given a second selector y, the change of a Boolean error E under both flips is

    ΔE = Δx DₓE XOR Δy DᵧE XOR Δx Δy DₓDᵧE

The last term is required even if both single changes vanish. The fit projects integer gains onto distinct query supports across the training set. It proposes single updates or joint updates of two columns along a shared query bit, chooses the greatest strictly positive reduction and verifies the exact resulting loss. No compiler runs in that inner loop. This restriction can miss pairs that need different bits. [The replay](head_audit.py) reconstructs the loss tables from the timings and checks every applied update, every final bit and the training split.

The attention fit sees every registered row. For comparisons at fixed search ceilings the registered budget rows are then clamped to stock. The [evaluation audit](../joint_eval/attention_audit.py) distinguishes nonconstant activations, changes to installed prices against a static control, changes in the extracted expression and changes in the executable. Count DAG encoding and policy installation in the compile interval. Reuse the same executable for every timed invocation of a given program.

### Clock checks

The joint harness chooses the fastest of five independent reference openings before it runs any contenders. This reduces transient slow calibrations. The intervention clock still checks the opening calibration at both ends, discards the entire timing group if either check fails, and stops after eight consecutive failures. After a rejected group the harness warms the sentinel again before checking the next group. This is a timing control. No reference result scores an expression or chooses a row. It cannot rule out a clock change inside an accepted block.

## Measuring a combined policy under fixed search limits

Run `joint_credit collect-matched OUT SEED 1 CASES ROUNDS` to gather evidence. Append `--directions TABLE` to reuse only the non-budget endpoints of a previous proposal. Rows tagged `[budget]` stay at their platform values from the first probe onward. The other rows have the same endpoints throughout a fit. A dormant move-order row can be probed with a partner that enables moves. The trainer preserves the original reuse policy in the baseline.

Run `joint_credit fit-heads OUT HEADS` on the completed collection. [Nominations](train/attention.rs) use one common starting policy for marginal and four-way comparisons. [Acceptance](train/attention/matched.rs) compares the entire current policy with a single or joint change on the same inputs. A structural query bit and a constant compete. Each affected input contributes once per repetition, irrespective of how many nominations used that input. Changes can overlap. Preserve every earlier accepted edit when measuring the next one. The 20,000 ppm threshold applies to the sum across training inputs. Independent validation and a bias-only ablation follow the checkpoint write.

[Replay](matched_audit.py) checks the training logs, the selector supports, the repeated gains and the saved policy. The [experiment report](../../../docs/results/2026-12-24-matched-credit.md) explains which decisions were exercised. The measurements establish effects for particular policies and corpora. They cannot assign a unique contribution to every occurrence of a rule.

## CPU frame interventions

The [frame cases](frames.rs) join the matched training split with three additional inputs and one validation input. The older [sequence cases](sequence.rs) remain controls for the low-level quotation and binding APIs. Their manual residuals cannot substitute for timing a complete frame. The frame adapter packs the authored color with the device layout before forming the query. It invokes the same scene compiler as deployment and times four changing bindings including requested producer fills and CPU rendering. Reuse a warm compiled plan between repetitions. Never time code generation as frame work.

The frame prior includes the existing frozen packed rewrite scheduler and the selected named-row interactions. The fitted decision columns are an overlay on that prior. Use the same prior on both sides of every trial, including the four mixed corners. The rank table and wire coefficients themselves stay fixed. The serialized frame context records the prior revision and interaction count. The deployment probe fails on incompatibility. Historical scalar heads have no such context.

Compare active variants and bound slots, [the full table layout](../../../pixelflow-core/src/lattice/manifold/cache/layout.rs), plane and index producers and native residuals. Hold the four tested input values fixed. A matching root alone cannot justify cancelling the timing. Production binding retains earlier immutable snapshots while writing subsequent ones. The [path audit](../../../docs/COMPILER_PATHS.md) describes the opt-in route and its cache boundaries.

Use `ablate-frame-policy CHECKPOINT ROW SEED` to time the base, the row alone, every other selected row, and the full frozen policy on the same inputs. Each group of four rounds balances arm order. Equal code remains in the raw results as a noise control. The source sketch can saturate on large expressions. Inspect `DAG_POLICY` under `PF_PATH_AUDIT=1` before attributing a change to expression-specific generalization.

## Decision-local frame training

[The fitter](frames/fit.py) uses [a line protocol](frames/local.rs) with the same
[local checkpoint](../../../pixelflow-codegen/src/dag_attention/local.rs)
as a configured CPU frame. Run `PF_PRICING=learned cargo build --locked --release -p pixelflow-pipeline --features metal-schedule-bench --example joint_credit`,
then `python3 -B pixelflow-pipeline/examples/joint/frames/fit.py TARGET/release/examples/joint_credit PRIOR.json NEW_DIR`.
Use the actual Cargo target directory and a zero-column frame prior with the
same named coefficients and fixed budgets. The fitted file is `local.json` in the new directory.
Use a fresh directory for every run.

The eight fitting cases and two validation cases in [big.rs](frames/big.rs)
use distinct profiles on the same procedural scene family. Rime is external.
Freeze the columns before running validation. Inventory enumerates paths only
for proposing coordinates. A learned query follows just its selected paths.
At a decision it may distinguish multiple offers inside one frame.

Use the current accepted columns in all four corners of an intervention.
The mixed Boolean difference uses a greater-than-2% improvement bit and
the signed interaction uses the continuous measured gains. Duplicate plans
share the same measured time. An entirely identical comparison contributes
zero. Every retained update has two further interleaved timings above a 0.5%
mean gain on the eight fitting scenes. Keep the comparison with an always-on
version of the selected rows and inspect how often the gates fired at transfer.
[Results and limits](../../../docs/results/2026-12-24-local-attention.md)
include separate controls for factoring and for the learned choices.

## Code reuse on large producers

[The reuse trainer](frames/reuse.py) fits the two image rows of the
[ordinary scheduler](../../../pixelflow-search/src/egraph/decision/image.rs).
A resident image has already passed the compiler's structural and binding
checks. Its extra edge work can make fresh code worth compiling. The
horizon counts executions of this producer. Reading a plane again does
not execute its producer.

In the measurement directory, using the path to the examples directory
in `EXAMPLES`, run

```sh
python3 -B "$EXAMPLES/joint/frames/reuse_test.py"
python3 -B "$EXAMPLES/joint/frames/reuse.py" fixed.jsonl fixed2.jsonl replay --fills 1024
```

Use a new output directory. The experiment files are external to the
repository. Use Python 3.10 or newer. The input contract is

- `corpus.json` lists cases with source document `doc` and expanded
  structure digest `key`. The index lists `train.json` and `test.json`
  must be disjoint by both. Only training cases supply timings to the fit.
- `graphs.jsonl` supplies one `id` and `keys` in training order per line.
  Each graph has the local probe tokens in `ops` and ordered child indices
  in `edges`. Index zero is the producer root. Record operands to depth 64.
- `local.json` and `fresh.json` are compatible local checkpoints. The latter
  adds one unconditional reuse row that makes fresh compilation win.
- Each window has one record per training ID, with `grid`, `nodes`, and
  `tie` for identical executable images. Store per-arm `padded`, `sizes`
  (tile shapes with the primary tile first), `bytes`, `setup` samples and
  repeated `samples` of complete grid fills. Times are positive integer
  nanoseconds. Put the resident arm first and fresh second. Freeze the
  available inventory for both windows. These fixtures have one priced
  resident representative. Verify the actual choice again on deployment
  when multiple compatible images exist.

The fitter emits `static.json`, `structural.json`, `learned.json` and
`fit.json`. Reuse remains the incumbent even if a gate finds a profitable
subset after all unconditional matrices lose. Each selected sparse gate
uses the [deployed evaluator](../../../pixelflow-codegen/src/dag_attention/local.rs).
The [measured study](../../../docs/results/2026-12-24-reuse-attention.md)
covers split hygiene, counterfactual credit, deployment and limitations.

### Memorization control

Use the same two training windows and controls as the reuse fit. Run

```sh
python3 -B "$EXAMPLES/joint/frames/overfit.py" fixed.jsonl fixed2.jsonl diagnostic --fills 1024 --pairs 6 10 16
```

Each pair contributes one stable winner in each direction. The
[diagnostic](frames/overfit.py) reports representability, misses and
absolute regret in both windows. Every size has separate default,
longer, unguarded and memorize checkpoints. The last two keep measured
gains in both windows while relaxing the leave-one-document-out check
on individual gate edits. The ordinary final profile comparison remains
in force. Add `--all-pairs` to check the effect of marginal shortlisting.
Its work grows quadratically with the number of distinct probe supports.
Keep these diagnostic checkpoints out of production defaults.
[Measured controls](../../../docs/results/2026-12-24-reuse-overfit.md)
include a four-way timing replay of one learned pair.

### Transfer with more updates

Fit the entire training manifest. The `--gate-updates` limit counts single
or paired Boolean edits. Stop if none meet the gain test in both timing
windows. The document check removes the most helpful training document
from each window's gain. The default applies it when proposing edits
and when selecting price profiles. The profile setting keeps only the
second check. The none setting removes both. All settings keep test
documents and repeated structures out of the training data.

```sh
python3 -B "$EXAMPLES/joint/frames/reuse.py" fixed.jsonl fixed2.jsonl guarded --fills 1024 --gate-updates 8 --document-check both
python3 -B "$EXAMPLES/joint/frames/reuse.py" fixed.jsonl fixed2.jsonl free --fills 1024 --gate-updates 8 --document-check none
```

Freeze the outputs before executing the held-out producers. Check whether
the static matrices coincide before assigning both models a shared baseline.
Compare both total elapsed time and mean relative cost per producer.
[Transfer study](../../../docs/results/2026-12-24-reuse-transfer.md)

## Measure a rewrite before union

The `preunion` lab asks how much native execution time changes if one legal,
bound rewrite goes first. It observes the typed action in the saturation
runner before any union. The intervention gives that binding first priority.
The paired run withholds that binding at the same site on retries and can
spend the saved allowance elsewhere. Other paths to the same result stay
legal. Both runs use the regular extractor and native emitter after search.

Run from the workspace root with a fresh output directory.

```sh
out=$(mktemp -d)
cargo run --release --locked -p pixelflow-pipeline --example joint_credit -- preunion collect "$out"
cargo run --release --locked -p pixelflow-pipeline --example joint_credit -- preunion fit "$out"
cargo run --release --locked -p pixelflow-pipeline --example joint_credit -- preunion eval "$out"
```

Collection checks coverage of the paired templates from the rule registry
and records both paths, binding, structural preview, query and timings in
`forks.jsonl`. Each kernel has up to 768 applications and a 150 ms compile
ceiling. The label is the median paired difference in execution time of
the final native programs on a 64 × 64 lattice. Equal native images with
equal inputs and exact timing ties carry zero weight. Pixel differences
are recorded independently.

The fit uses packed GF(2) parity and exact Boolean changes of weighted
preference loss. Rule identity selects a column. The query summarizes
the input DAG, ordered local operands, the change at the root, new nodes
and remaining allowance. The summary can collide. The measured effect
includes downstream choices and does not attribute it to an individual
later step. All interventions begin at the initial graph.

Evaluation compares ordinary search, a neutral batch, a fixed preference
per rule and the frozen contextual head. The last three use the same
batching and admission code. All rules remain available. A negative
preference lowers priority and may still run. Compare `held.jsonl` and
`images/` to distinguish a change in search from a change in executable
code. A cross-revision baseline requires a separate build and matching
input expression keys.

### Force alternatives and test their schedules

After `preunion eval`, the lab can replay a held-out shader with both
frozen policies. It checks the original input, search counts, selected term
and emitted bytes. Forced extraction is offline work on those final graphs.
Its extra native emissions and timing are outside the compile budget.

```sh
export PF_FORCE_SHADER=vesper_fractal_tree
cargo run --release --locked -p pixelflow-pipeline --example joint_credit -- preunion force "$out"
```

One forced witness means one complete acyclic rooted choice map containing
the requested member. For each member outside the incumbent, prefer a path
to it changing the fewest ancestor choices. Keep settled choices elsewhere.
If a cycle prevents that, find a finite completion under the path pins,
then try other paths if necessary. Report members that cannot appear.
Several members can lead to the same program. The search covers individual
members, without enumerating all joint choices.

`members.jsonl` records each target, the full surviving map and whether the
exact ordered expression can be reconstructed in the other graph. Matching
uses canonical operands and tries alternate owners when saturation leaves
more than one. Each class must have a consistent choice. Image numbers
are local to the shader. `screen.jsonl` contains randomized execution
samples for the distinct native images and the controls.

For an independent check, put a JSON array of distinct image numbers
starting with 0 in the shader directory as `finalists.json`. Run
`preunion confirm` with `PF_FORCE_WINDOW` set to 0 and then 1. Freeze a
second list as `validation.json` and use later window numbers to measure
it independently. Each trial includes a second incumbent copy. Every
reloaded map must reproduce the saved expression and machine bytes.

`preunion sweeps` crosses each validation alternative and image 0 with
both row and column-strip orders via the existing sweep matrix. Run with
window 0 first to save the images. Later windows check them. The four
arms are incumbent rows, incumbent columns, alternative rows and
alternative columns. Record original prices before intervening. All other
scheduling and allocation decisions follow the chosen order normally.
An expression can earn a win by changing the schedule it induces.

### Joint expression pricing and sweep order

Use the native joint_credit example on a 64×64 lattice. Set lab to the
release executable, seed to the completed preunion evaluation directory
and out to a fresh path. Preserve the prior learned and fixed rule heads
and their original input, term and machine identities.

```sh
set -eu
mkdir "$out"
cp -R "$seed/head.json" "$seed/prior.json" "$seed/held.jsonl" "$seed/images" "$out/"
"$lab" preunion joint-collect "$out"
"$lab" preunion joint-fit "$out"
"$lab" preunion joint-eval "$out"
```

Collection runs the frozen rewrite ranker once per training expression.
From that same graph it extracts with two sets of variance frequencies
and times each term in both sweep orders. In constant, X, Y, XY order,
the row prices use [1,BH,H,BH] visits and column-strip prices use
[1,B,BH,BH] where B is the number of vector groups in a row and H the
height. Binder-dependent nodes use the XY bucket. These are price
estimates. The ordinary cost function retains its original frequencies.

Fit uses the four measured times as a joint loss after pooling identical
machine images and converting to integer parts per million above the
fastest choice. The GF(2) pullback can flip either output bit or both
at the same query coordinate. Each accepted gain must agree with a
full replay of the loss. To refit from existing observations, copy
corners.jsonl and corners.complete along with the seed files and skip
collection. The joint arm selects among positive update counts using
leave-one-source-out validation. Always compare it with prior, the
zero-update option, even if validation favors that option.

In joint-eval the first bit sets the extraction frequencies and the second
sets the physical sweep. Each arm has its own search, one extraction and
one emission for the compile measurement. The timing harness separately
rebuilds the selected terms for interleaving. The four forced controls
check term keys and native images. In rr, cr, rc and cc the first letter
is the price axis and the second the sweep axis. The learned control uses
the frozen exploration head and the original extraction and sweep logic.
The static control uses the fixed rule weights. The prior uses the platform
sweep estimate on the source for both decisions.

To audit bucket collisions, start another fresh output directory and use
the same learned weights. The dictionary includes only fingerprints
observed in training. The token log also includes test matches for review.
The exploration query stays unchanged.

```sh
mkdir "$checked"
cp -R "$out/head.json" "$out/prior.json" "$out/held.jsonl" "$out/images" \
    "$out/joint.json" "$out/corners.jsonl" "$checked/"
"$lab" preunion joint-keys "$checked"
"$lab" preunion joint-filtered "$checked"
```

All modes reject invalid inputs and existing measurement outputs. A
comparison with a prior run requires the same target and fixture keys.
The shader budget is a ceiling of 768 rewrite applications and 150 ms
including native emission. Quiescence can finish the search early.

### Corrected native viewport and kernel weighting

The native 64×64 suite records `pixel64-v2/<rule fingerprint>` using the
ordered runtime vocabulary. Recollect forks and corners whenever it changes.
Keep earlier data and gates with the compiler revision that produced them.
The direct model format carries that fingerprint, alongside the explicit
ordered labels on rewrite gates. The separately shipped clock binds by
rule identity and has no fitted coefficient for newly added laws.

At origin zero each of the twelve
authored ports receives (coordinate − 32) × half / 32 before its clamp.
The five held-out ports use that adapter through the common evaluation
fixtures. The other seven held-out kernels already use pixel coordinates.
Keep scalar inputs on the authored interface. Fork and corner fits reject
unversioned observations. Recollect both sets after changing coordinates.

For a clean comparison, run the following with an absolute path in lab
and an empty working directory. Each fit consumes the same measurements
as its sibling. At a different exploration policy, collect fresh corners
because the graph can differ.

```bash
set -eu
mkdir forks
"$lab" preunion collect forks
for rank in raw balanced; do
  mkdir "$rank"
  cp forks/{forks.jsonl,complete} "$rank/"
  suffix=""
  if [[ $rank == balanced ]]; then suffix="-balanced"; fi
  "$lab" preunion "fit$suffix" "$rank"
  "$lab" preunion eval "$rank"
  mkdir "$rank/measure"
  cp -R "$rank"/{images,head.json,prior.json,held.jsonl} "$rank/measure/"
  "$lab" preunion joint-collect "$rank/measure"
  for prices in raw balanced; do
    dir="$rank/$prices"
    mkdir "$dir"
    cp -R "$rank/measure"/{images,head.json,prior.json,held.jsonl,corners.jsonl,corners.complete} "$dir/"
    suffix=""
    if [[ $prices == balanced ]]; then suffix="-balanced"; fi
    "$lab" preunion "joint-fit$suffix" "$dir"
    "$lab" preunion joint-keys "$dir"
  done
done
"$lab" preunion joint-compare "$PWD"
```

The raw ranker uses the signed time saved in a paired intervention.
Balanced training assigns each nonzero kernel group approximately equal
total absolute weight using integer rounding. All three synthetic contexts
of one rule count together. Zero gains stay zero. The joint loss starts
with relative regret in parts per million. Both orientations of a single
kernel form one group. Both orientations of a product form their own
group, and validation removes all products using its held-out base.

The checked comparison admits a learned correction only for an observed
structural fingerprint. It preserves the exploration query. The factored
comparison additionally allows bounded specialization inside a fresh
single-use graph for the zero-origin 64×64 benchmark. Each admitted union
consumes one application before ordinary search. Do not use a specialized
image for another extent or origin. Unknown intervals and exhausted proof
budgets are recorded. A zero residual proves the factored guard represents
the proved relation. No proof uses pixel comparisons as labels.

The full comparison checks the native code of each timed variant against
its budgeted compilation. Keep single-program and full-portfolio timings
separate. The latter shares a clock and interleaves the arms.

### Ordered subgraph decisions on the corrected lattice

The `direct-` modes are a native experiment in this example. The ranker
observes a legal bound match before union. The price decision observes the
settled e-graph at the request root. The physical sweep sees the actual
term chosen by the one shared extraction. The platform sweep decision on
the source is the prior for both gates. Search keeps its normal legality
and application checks. Charges include discovery and native emission.

A sparse GF(2) gate takes the parity of matches at ordered addresses,
plus its bias. An address alternates e-class member slots and operand
positions. A term has only slot zero. An edit first chooses the matched
member or predicted replacement. Member slots depend on insertion order.
Opcodes, axes and typed literal values have distinct tokens. Parameter
and reference tokens describe a category. An absent path contributes no
match. Only fitting discovers paths. The model reads its selected positions
on demand and has no whole-kernel feature budget. Input, term and image
identities check experiment replay only.

Start in a new directory. Set `previous` to the matching pixel64-v2 run directory
from the preceding example and `lab` to an absolute joint_credit executable.

```bash
set -eu
cp "$previous"/forks/{forks.jsonl,complete} .
"$lab" preunion direct-index .
"$lab" preunion direct-replay .
for family in raw balanced; do
  mkdir "$family"
  cp forks.jsonl complete observations.json "$family/"
  cp -R "$previous/$family/$family"/{images,head.json,prior.json,held.jsonl,dictionary.json,joint.json} "$family/"
  suffix=""
  if [[ $family == balanced ]]; then suffix="-balanced"; fi
  "$lab" preunion "direct-rank$suffix" "$family"
  "$lab" preunion direct-collect "$family"
  "$lab" preunion "direct-fit$suffix" "$family"
done
"$lab" preunion direct-compare .
"$lab" preunion direct-trace .
"$lab" preunion direct-ablation .
```

The first two passes check the source and edit for every saved paired
measurement. Labels measure availability of a seed move with downstream
work. They do not establish the value of the same move late in search.
A rule with no measured preference stays neutral and available. A fitted
rule may select a bias alone.

The four measured prices and sweeps per input train the two gates together.
The sweep has two possible observations, one for each pricing outcome.
The trainer uses both conditional mixed differences and verifies each
predicted gain against the full objective. Both gates may update together
on a common key. A step is selected from positive training updates by
leaving out each base family and its products. Compare to zero steps as
a separate control. Raw and balanced fits have separate timing runs.
The ablation compares the same per-rule biases with their keys removed,
the original keys with platform pricing, the selected update, and the
last improving training update. Only the first two differ in rewrite
input. Trace counts report callbacks, callbacks with probes, priorities
changed by probes, and high priorities among probed matches, respectively.
They count proposals, including those that later fail admission.

### Train direct probes for the decision registry

Use the same revision of the registry for collection, fitting and replay.
The local compiler policy is in `pixelflow-codegen/src/dag_attention/local.rs`.
`Local::scopes` maps each free row to the ordered subgraphs available when
it runs. The policy can look at a binding, an e-graph member, a physical
plan or a lowered value. Decisions over a complete program use the root.
A sparse gate compares exact paths and tokens, then XORs its matches with
a bias. Its output switches between a target price row and one alternative.
The template stores the named price endpoints. Its legacy sketch columns
must stay empty. No digest is used to predict a price.

Build the `joint_credit` example with `training`. Start with a fresh directory
and the balanced direct rank checkpoint from the previous section.
Run the following from the compiler workspace.

```sh
set -eu
mkdir "$rows"
cp "$previous/balanced/rank.json" "$rows/"
"$lab" preunion rows-index "$rows"
"$lab" preunion rows-fit "$rows"
"$lab" preunion rows-audit "$rows"
for policy in rows-platform rows-base rows-static rows; do
    PF_COMPARE_BLOCK=0 "$lab" preunion "${policy}-single" "$rows"
done
```

The four arms use the same CPU scene compiler and search allowances.
`rows-platform` uses platform prices with no edit ranker. `rows-base`
adds the frozen pre-union ranker. `rows-static` and `rows` keep that
ranker and apply the fitted constant and subgraph gates respectively.
The scene receives pixel centers shifted by half a pixel to recover the
authored integer coordinates. The previous `rows-factored` experiment
required a separately verified origin-zero proof domain.

Run the inventory on training programs only. The inventory samples local
operands through depth three to nominate directions. This bounds discovery
work during training. The inference API accepts variable ordered paths.
There is no fixed-size vector representing the source. An absent path has
no token. The input dictionary retains frequent distinctions across the
cases that executed each decision. The held-out shaders never nominate
probes. Check `support.json` for absent evidence.

`rows-index` collects complete CPU scenes. For auxiliary hardware probes
use `rows-index-mixed` in a separate directory, adding the
`metal-schedule-bench` feature on a Metal host for Metal scheduling.
The mixed corpus includes `routing/coverage` for registries with
`costs.extraction.routing`. This packed gradient has a precision requirement
so legal lane layouts can compete on targets that offer them. Unobserved
rows retain platform prices. Revision 4 adds two fixed budget rows for
extraction allowance and effort. Earlier checkpoints keep the platform
defaults for later rows. Regenerate the inventory and both fits when
changing registry, compiler path or training cases.

The second local pass probes the complement of a path match. A case
supports this direction when at least one sampled site in its scope
misses the token, including when the port is absent. A mixed case can
support both directions. The count of sampled sites follows the same
first-sixteen and power-of-two schedule as the collector. Each paired
static trial uses the same inputs. A scope hit alone gives no evidence
that the target row changed. See the observed weights in `updates.jsonl`.
A row with only positive evidence runs in the first pass and reports
missing complement support in the second.

In each of two rounds, compare a constant gate and a path-dependent gate on
the same row pairs, input cases and seeds. Interleave the two fits in ABBA
order. Freeze both schedules before either arm runs. In round two, use
observations from both first-round arms to nominate up to one pair per
four eligible rows. Reserve the remaining rows for ordinary exploration.
Both fits start at platform prices and keep their own updates. Each
intervention times four complete continuations in the order
00, 10, 01 and 11. A common native image can share its clock samples.
If a mixed contrast cancels but a main effect remains, recover it with the
corresponding pair. Relative timing regret gives each measured input a vote
in integer parts per million. The exact Boolean difference of each loss
indicator includes the joint term. Its weighted gain must equal the change
in measured regret. Apply the best strict improvement in the sampled batch.
This is stochastic coordinate descent. A positive batch gain can regress
another input. Record all clocks and attempted changes in `updates.jsonl`.

Each CPU scene uses a 768-application ceiling per search. A scene may
perform multiple searches. The 150 ms wall target covers scene compilation,
including inference, search, extraction and emission. `over_budget` flags
every miss after compilation. The trainer keeps those measurements.
All four CPU programs compile without decision observers. Their charges
and bind-and-render samples come from those runs. A separate observed
replay checks the complete archive and rendered words for each corner,
even when all four programs coincide. A discrepancy stops the fit.
The replay contributes coverage only. The auxiliary probes use their
own hardware harnesses and limits. Keep budget rows fixed.
Use separate observations for actual row visits, changes in weights, changed
code, learned updates and held-out execution. A fitted column alone cannot
demonstrate that a particular shader used it.

After fitting, run `rows-contrast` in the same directory to probe supported rows
whose conditional gates never changed an observed price. Compare both
polarities of the original path and a constant intervention with the fitted
policy in the same training cases. Use a fresh `contrast.jsonl` and
`contrast.json` for this diagnostic. Compare the resulting checkpoint
with `rows.json` before attributing any change to the extra probes.

### Replay the adaptive static plane policy

The [paired checkpoints](checkpoints/adaptive/README.md) isolate a regression
in static extraction. They share one frozen rewrite ranker. Use
`rows-adaptive-audit` to evaluate their installed prices on the same twelve
CPU scenes before timing. This uses the [joint installer](../../../pixelflow-codegen/src/dag_attention/local/platform.rs)
and the production shared extractor.

### Static decisions with independently fitted platform prices

Reproduce with the release `joint_credit` example and the CPU training
inventory above. Start a fresh directory containing the frozen `rank.json`
and `rows-static.json` from the same stock policy and rule vocabulary.
Do not reuse a directory containing a previous timing run.

```sh
export PIXELFLOW_SATURATION_CEILING_MS=15000
"$lab" preunion rows-index "$rows"
"$lab" preunion rows-static-prices "$rows"
"$lab" preunion rows-priced-audit "$rows"
for arm in platform base static prices stack fitted joint; do
    PF_COMPARE_BLOCK=0 "$lab" preunion "rows-priced-${arm}-single" "$rows"
done
```

The first sweep crosses an integer platform price with a supported static
row. Both parallel edges of the four-corner comparison yield
[dependency evidence](../../../docs/compiler/2026-12-25-decision-dependencies.md).
The second sweep can spend up to half its slots testing the best supported
pairs from that evidence, including pairs of rows from different stages.
The remaining slots sample price and row combinations. Each comparison
uses up to four scenes, a fixed incumbent, frozen edit ranker and identical
compiler limits. A change must win two timing windows on those scenes.

The fit records the axes, inputs, measured clocks, program equivalence
classes, observations and updates in `joint.jsonl`. The coverage replay
must reconstruct the same archive as the uninstrumented program. When a
sweep has support, `nominations-<pass>.json` records the ordered pairs
and their evidence. The four `probe-<pass>-<corner>.json` checkpoints
apply the leading hypothesis to the original static seed for evaluation
on another workload. Timing that probe cannot change the fitted checkpoint.
The [whole-corpus objective](../../../docs/compiler/2026-12-26-corpus-objective.md)
owns acceptance and publication in both platform fits. A local win only
nominates a change. Each update needs two successful comparisons on the
complete CPU training set. Set `PF_CONFIRM_AUDIT=1` when fitting to check
every precompile cancellation by forcing the ordinary compile. The final
replay can retain the original seed. `joint.json` is the published result.
The other fitted files describe the candidate before that decision.

Each output is a `local::platform::Joint` checkpoint. `static_model()`
validates the ordered platform vector and requires constant row gates.
Prices supply the optimizer's operation costs, call costs and allocator
defaults. An active static cell overrides its named coefficient at that
scope. On overlap, the scope wins. Empty gates retain the fitted platform.
Search limits remain fixed. The edit ranker is a separate input.

| Arm | Edit ranker | Static rows | Platform vector |
| --- | --- | --- | --- |
| platform | none | none | stock |
| base | frozen | none | stock |
| static | frozen | initial | stock |
| prices | frozen | none | fitted |
| stack | frozen | initial | fitted |
| fitted | frozen | refitted | stock |
| joint | frozen | refitted | fitted |

To include an earlier price vector as a transfer control, copy its
`prices` into a copy of `static.json` named `transfer.json`. Use
`rows-priced-transfer-audit` in place of `rows-priced-audit` and include
`transfer` in the timing rotation. Each audit creates a fresh image
directory. Each single run checks against its corresponding saved archive.

### Condition local decisions on platform prices

The [conditional fitter](train/attention/preunion/joint_sweep/direct/rows/learn/platform.rs)
starts at stock prices with no row changes. The [joint installer](../../../pixelflow-codegen/src/dag_attention/local/platform.rs)
reads a bit `b` of a platform price and selects between two ordered
subgraph tests `x` and `y` in the same scope. The Boolean response is
`x XOR (b AND (x XOR y))`. Binding the platform resolves each switch to
one test before the local evaluator sees any graphs. The same prices
also supply operation, call and register costs.

Use a fresh training directory. Every arm of this study uses ordinary
rewrite order, without `rank.json`. The CPU census records this choice.
Ranked and ordinary censuses cannot be exchanged.

```sh
set -eu
export PIXELFLOW_SATURATION_CEILING_MS=15000
mkdir study
"$lab" preunion rows-platform-index study
"$lab" preunion rows-joint study
"$lab" preunion rows-conditional-audit study
for arm in platform prices attention joint clamped; do
    PF_COMPARE_BLOCK=0 "$lab" preunion "rows-conditional-${arm}-single" study
done
```

The fitter samples up to five supporting training scenes per price and
probe pair in each of two passes. It shares the static fitter’s 768
application limit per search, four-corner measurement and two-window
acceptance test. It records program identity, timing samples, coverage
and the mixed gain in `joint.jsonl`. Only the audit and single runs use
the twelve held-out scenes. The audit checks that no extra edit ranker ran.

| Checkpoint | Operation prices | Probe selectors |
| --- | --- | --- |
| platform | stock | none |
| prices | fitted | none |
| attention | stock | fitted switches using stock bits |
| joint | fitted | fitted switches using fitted bits |
| clamped | fitted | fitted switches using stock bits |

The clamped control exchanges the two probes wherever the selected
price bit differs. This isolates the input to attention while keeping
the fitted optimizer prices. These controls come from one fit.
For independent fits, copy `index.jsonl` and `index.complete` from the
platform census to separate fresh directories and run `rows-prices` or
`rows-attention` in place of `rows-joint`. Each freezes the other group
before generating any programs and saves its own `joint.json`.

### Learn one condition for two decision rows

[Pair fitting](train/attention/preunion/joint_sweep/direct/rows/learn/platform/pairs.rs)
runs inside the joint and attention fits. A price-only fit freezes all gates.
Each discovery batch consumes slots from the same two sweeps. With no previous
trace, the second sweep uses dependency evidence from the first. A previous
static fit can instead supply training-only evidence before the first sweep.
The optional input must be the static four-corner log for these same training
scenes and limits. It supplies changes in exposure, never time labels. Measure
each candidate again under the job's actual rewrite order and starting policy.

The ordinary commands above start with the platform vector. For a ranked
start, put the static seed, fixed rank table and matching ranked CPU census
in a fresh directory. In these runs the file named `platform.json` records
the starting joint policy, including its static row changes.

```sh
set -eu
mkdir paired
cp static/rows-static.json static/rank.json static/index.jsonl static/index.complete paired/
PF_CONFIRM_AUDIT=1 PF_PAIR_EVIDENCE="$PWD/static/joint.jsonl" \
    "$lab" preunion rows-ranked-joint "$PWD/paired"
"$lab" preunion rows-ranked-audit "$PWD/paired"
for arm in platform joint candidate; do
    PF_COMPARE_BLOCK=0 "$lab" preunion "rows-ranked-${arm}-single" "$PWD/paired"
done
```

See [how a local condition is learned and confirmed](../../../docs/compiler/2026-12-26-corpus-objective.md#joint-conditions).

## Train bound rewrite paths

Use a fresh directory for each run. The
[protocol](../../../docs/compiler/2026-12-26-bound-rewrite-paths.md)
distinguishes the one- and two-action controls from the training corpus
and the twelve held-out CPU scenes. Build the release `joint_credit`
example with `training,metal-schedule-bench`. Invoke the resulting binary
as follows, with `control` and `study` pointing to separate empty folders.

```sh
joint_credit preunion paths-fit "$control"
joint_credit preunion paths-corpus "$study"
joint_credit preunion rows-confirm-paths "$study"
```

Read `approval.json` for two fresh comparisons against a neutral ranker.
To compare the frozen controls, supply `rank.json`, `static.json` and
`attention.json` from the same baseline study in the study directory.
Run `joint_credit preunion rows-paths "$study"`. The harness writes
`held.jsonl` and native archives, checks them across rotations and keeps
over-budget observations visible. Held-out timing is diagnostic and
never publishes a model.

Use `joint_credit preunion paths-trajectory "$study"` in a separate,
fresh study folder to repeat the challenges at later refreshes. This
keeps the neutral prefix, checks all proposal batches through the fork,
and changes one action before continuing with the same policy. A commit
within a batch is not a new scoring context. The recorded `index` gives
the first changed commit, with zero for the first decision.

The `paths-exposure` inventory uses the same neutral prefixes and trial
count as `paths-trajectory`. Where available, one challenger differs from
the incumbent in whether the declaration proves a later match. This is
an intervention on the sampling policy. Both heads see the same pairs,
the ordinary matcher still owns legality, and the second match need
not survive the other edits in the batch.
