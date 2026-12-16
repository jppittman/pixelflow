# Vesper compiler experiments

This branch preserves individual research commits based on the wardrobe integration at 0e8acdc69. Review or cherry-pick by topic. The combined branch is a checkpoint, including superseded designs. Use the reviewed PRs for production.

- The automatic-gap change is already in #1560. It avoids discovering the same common guard a second time.
- The CPU experiment shares ownership across sibling selects on the same predicate. See the dedicated guard fix for current tests and implementation.
- The Metal experiment uses the same guard tree. Evaluate it separately from CPU scheduling.
- The two-guards patch is an older Foldlight measurement against an earlier scene API. It requires a port before use.
- The other commits preserve coverage measurements, frame identity, active bands, concurrent compilation and projected cache work. Some overlap other PRs.

The three original patches are historical inputs. They should not be applied wholesale to this branch.
