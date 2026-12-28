"""Choose one training context for each distinct row pair using visitation only."""
import itertools
import json
import random
import sys
from collections import Counter
from pathlib import Path

from decision_registry import prices


def plan(fit, dest):
    rng = random.Random(752941)
    setup = json.loads((fit / "setup.json").read_text())
    inventory = {stage: {} for stage in ("census", "exposure")}
    for line in (fit / "trace.jsonl").read_text().splitlines():
        record = json.loads(line)
        stage = record["info"]["stage"]
        if stage in inventory:
            inventory[stage][record["case"]] = set(record["visits"][0])
    if set(setup["training"]) != set(inventory["census"]):
        raise ValueError("incomplete census")
    rows = sorted(setup["eligible"])
    alt = prices(fit / "proposal-0.tsv")
    base = prices(fit / "stock.tsv")
    if set(rows) != {r for r, _ in base} or list(alt) != list(base):
        raise ValueError("expected aligned weights")
    changed = {key[0] for key in base if alt[key] != base[key]}
    if set(rows) != changed:
        raise ValueError("expected an intervention for every row")
    jobs, overlap = [], Counter()
    for x, y in itertools.combinations(rows, 2):
        home = "allocation.move_order" in (x, y) and "allocation.reuse" not in (x, y)
        seen = inventory["exposure" if home else "census"]
        if "runs.height" in (x, y):
            home = False
            seen = {k: v for k, v in inventory["census"].items() if k.startswith("metal/")}
        common = [k for k, v in seen.items() if {x, y} <= v]
        if not common:
            # An unseen choice may become available after another decision.
            # Test one legal program even for the no-overlap stratum.
            candidates = [k for k, v in seen.items() if {x, y} & v]
        else:
            candidates = common
        if not candidates:
            raise ValueError(f"no context for {x} x {y}")
        overlap[bool(common)] += 1
        jobs.append((rng.choice(sorted(candidates)), x, y, str(home).lower(),
                     rng.randrange(1 << 57), 12))
    rng.shuffle(jobs)
    with dest.open("x") as f:
        for job in jobs:
            print(*job, sep="\t", file=f)
    print("pairs", len(jobs), "prior overlap", dict(overlap))
    print(Counter(j[0] for j in jobs))


if __name__ == "__main__":
    plan(Path(sys.argv[1]), Path(sys.argv[2]))
