# Program selection after adding the absolute fusions

We compared the [previous selections](2026-12-26-neg-mul-add-fusion.md) on the
same macOS arm64 host after adding `OpKind::AbsDiff` (`|a - b|`), the four
magnitude comparisons (`AbsLt`, `AbsLe`, `AbsGt`, `AbsGe`) and the rewrites
that offer them. Two of the fourteen pinned programs changed digest: the two
byte orders of the chrome scene. The change is an exact 1-for-1 fusion of
`Abs` + `Sub` pairs into `AbsDiff`: `nodes_before - nodes_after` equals the
number of `AbsDiff` nodes in the extracted DAG. The other twelve programs,
which hold no magnitude of a difference and no comparison of magnitudes, kept
their digests.

## Changed programs

The middle columns count reachable nodes from the output and `AbsDiff` nodes
in the selected program.

| Input | Nodes before → after | `AbsDiff` fused | Previous digest | Selected digest |
| --- | ---: | ---: | --- | --- |
| Chrome RGBA | 433 → 427 | 6 | `197e49a58314f083` | `b7c300db1c6f5c81` |
| Chrome BGRA | 433 → 427 | 6 | `04b00cf3ce5aef9d` | `54946eef65aa6243` |

The digest hashes each operator's number. These selections were first recorded
with `AbsDiff` numbered 68, as `ccc8f6a388614f7f` and `db0868fe16be7bf5`; the
byte dot products took 68 to 70 and `AbsDiff` became 71. Hashing `AbsDiff` as
68 reproduces the first pair, so the programs themselves did not change.

Neither chrome program holds a magnitude comparison. The pin extracts with
the neutral price table (`CostModel::latency_prior()`), where `AbsDiff` costs
one subtraction, so the recorded selection is the same on every host.

To check all fourteen selections, run
`cargo test --locked -p pixelflow-graphics --lib selects_what_it_selected`.
