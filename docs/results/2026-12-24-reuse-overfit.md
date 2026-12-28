# Can GF(2) attention memorize profitable recompiles?

**Yes.** Twelve real producers reached zero training regret with the existing
fit. The same head reached 32 of 32 with more updates and a relaxed
per-update generalization check. A separate hardware replay agreed on all
32 winners. This is a positive control for the two image-price rows.
It says little about unseen scenes or other compiler decisions.

## Selection and objective

Take the [large producer experiment](2026-12-24-reuse-attention.md) at
1,024 fills. Use the two existing training windows. In each window
compare one setup plus 1,024 times the median producer fill. Rank by
the smaller of the two relative margins in favor of each action. Keep
the top 6, 10 or 16 repeatable winners in each direction before examining
any model. This deliberately selects large effects. No validation
document or Rime case enters the fit.

Each kernel has two legal choices. Charge regret as the selected
control's time minus the faster control's time, summed over the kernels
separately for each window. Zero means every action was right. Independent
hardware samples of the same program still vary.

| Kernels | Fixed price misses | Default gate misses | More updates | Relaxed check | Both changes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 2 | 0 | 0 | 0 | 0 |
| 20 | 6 | 1 | 1 | 1 | 0 |
| 32 | 10 | 3 | 2 | 3 | 0 |

The default 32-case regret was 258.2 and 273.2 ms across the two windows.
Fitting for memorization brought both to zero. The trainer needed six
updates under a limit of eight, leaving ten ordered probes and a bias.
It chose fresh code for 16 kernels. The controls kept 768 applications
per fresh search. A grid can require multiple edge searches.

## Where learning stopped

The GF(2) incidence matrices of the ordered path probes have ranks 12,
20 and 32 respectively. Each cohort can express any binary labeling
with enough probes. Rank measures representability with an unrestricted
gate. It gives no guarantee about a two-update search. The rank check
never supplies weights to the trainer.

The default fit permits two updates of one or two probes each. Every
update must retain a positive benefit after omitting its most helpful
document in each window. That rejects any gain confined to a single
document. All three final corrections in the 32-case fit changed just
one action each, and all three have exactly zero gain after this omission.
The diagnostic keeps the requirement of a gain in both windows and the
ordinary final comparison between price profiles. The 20-case fit also
reached zero in two updates when all probe pairs were considered with
the relaxed check. The shortlist affects which corrections are found.

### A pair that only helps together

The fifth update toggled two ordered probes. The first changes Warden's
club and Custos's head. The second changes just the club. Under XOR the
club stays on reuse, while the head switches to fresh. In the first
training window the two individual changes scored −9,691 and −168,126
summed parts per million. The mixed term was +336,252, giving +158,435
jointly. Both individual changes also lost in the second window.

Reconstruct the policy immediately before this update and execute the
four gate settings on the two affected producers. Include setup and
1,024 timed fills in every arm. Positive differences mean extra time.

| Repeat | First only | Second only | Both |
| ---: | ---: | ---: | ---: |
| 1 | +132.1 ms | +157.7 ms | −19.4 ms |
| 2 | +166.0 ms | +135.5 ms | −8.1 ms |
| 3 | +123.1 ms | +145.3 ms | −23.5 ms |

The benefit is specific to this interaction in one cache gate. It
demonstrates joint credit between probes. It does not establish credit
across compiler stages.

## Independent execution

Run the frozen checkpoints through the ordinary compiler on arm64.
The hardware driver validates the tile shapes and code of each selected
arm against the corresponding control within the process. It keeps all
floating-point differences. The 32 training producers span 608 to
39,257 nodes. Reuse, fresh and learned controls each pay for setup
and execute 1,024 complete fills per producer on one CPU thread in
rotating order after one warm fill. These are repeated producer
executions on quarter-size grids, distinct from reading a cached plane
on successive frames.

| Selected cases | Always reuse | Always fresh | Direct learned arm | Faster control per case |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 18.570 s | 17.760 s | 16.133 s | 15.963 s |
| 32 | 34.127 s | 32.627 s | 30.136 s | 30.225 s |

The independent learned arm and control times can move either way
with timing noise. Both sets of 1,024-fill control timings agreed with
every training label. The 32-case replay encountered a 16×9 resident
tile on Custos's spear, where training had loaded a 16×16 tile first.
This also changed one decision of the 20-case default model. Preloading
the additional image restored every predicted action on the original
20- and 32-case inventories. Three separate 1,024-fill checks with the
original tile all favored reuse on the spear, as predicted.

[Diagnostic](../../pixelflow-pipeline/examples/joint/frames/overfit.py) ·
[Instructions](../../pixelflow-pipeline/examples/joint/guide.md#memorization-control)
