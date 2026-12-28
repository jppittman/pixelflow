"""Reconstruct every pair update and the resulting checkpoints from raw timing logs."""
from collections import Counter, defaultdict
import csv
import itertools
import json
import math
from pathlib import Path
from statistics import median
import sys

from audit import audit, prices, require


# Descriptive labels only. The trainer never sees or scores these categories.
STAGES = {
    "exploration": "exploration", "costs": "extraction", "allocation": "allocation",
    "boundary": "calls", "calls": "calls", "temporal": "reuse", "traversal": "traversal",
    "columns": "schedule", "guards": "schedule", "induction": "schedule",
    "interleave": "schedule", "sweep": "schedule", "runs": "Metal",
}
SCALE = 1_000_000


def cross(edge):
    return len({STAGES[r.split(".")[0]] for r in edge}) == 2


def ticks(samples):
    require(samples and min(samples) > 0, "invalid timing samples")
    return int(median(math.floor(x * 1e6 + .5) for x in samples))


def check_quartet(q, margin, rounds):
    ids = q["classes"]
    a, b, c, d = ids
    same = (a == b and c == d) or (a == c and b == d)
    t = q["times_fs"]
    require(same == (t is None), "misclassified contrast")
    require(all(i <= j and ids[i] == i for j, i in enumerate(ids)), "invalid aliases")
    samples = q["samples_ns"]
    if same:
        require(not any(samples) and q["cut_derivative"] == q["contrast_fs"] == 0
                and q["credit_ppm"] is None, "cancelled comparison was priced")
        return 0
    require(all(map(any, q["hits"])), "unobserved influence")
    for i in range(4):
        require(len(samples[i]) == rounds, "incomplete timing")
        pooled = [v for j, group in enumerate(samples) if ids[j] == ids[i] for v in group]
        require(abs(ticks(pooled) - t[i]) <= 1, "disagreeing medians")
    a, b, c, d = t
    mask = sum((sum(SCALE * u < (SCALE - margin) * ref for u in t) % 2) << i
               for i, ref in enumerate(t))
    diff = a - b - c + d
    require(q["contrast_fs"] == diff and q["cut_derivative"] == mask, "bad derivative")
    best = min(a, b, c)
    score = 0
    if mask & 1 and SCALE * diff < -margin * a and SCALE * d < (SCALE - margin) * best:
        score = SCALE * (best - d) // best
    require(score == q["credit_ppm"], "bad pair gain")
    return score


def scan(folder, epoch, setup, report):
    per_case = defaultdict(list)
    stats = defaultdict(Counter)
    with (folder / f"mixed-{epoch}.jsonl").open() as f:
        for line in f:
            q = json.loads(line)
            edge = q["x"], q["y"]
            require(q["case"] in setup["training"], "evaluation input in training")
            value = check_quartet(q, report["margin_ppm"], setup["rounds"])
            group = per_case[edge, q["case"]]
            require(q["repeat"] == len(group), "missing or duplicated trial")
            group.append(value)
            veto = False
            if q["times_fs"] and not q["repeat"]:
                a, b, c, d = q["times_fs"]
                margin = report["margin_ppm"]
                veto = (SCALE * d < (SCALE - margin) * min(a, b, c)
                        and SCALE * q["contrast_fs"] < -margin * a
                        and not (q["cut_derivative"] & 1))
            stats[edge].update(trials=1, veto=int(veto), visited=int(all(map(any, q["hits"]))),
                               measured=int(bool(q["times_fs"])),
                               reach=int(bool(q["mixed_reach"])),
                               odd=int(bool(q["cut_derivative"] & 1)))
    rows = sorted(setup["eligible"])
    require(set(stats) == set(itertools.combinations(rows, 2)), "incomplete pair coverage")
    for (edge, case), votes in per_case.items():
        require(len(votes) == (report["repeats"] if votes[0] else 1), "confirmation missing")
        stats[edge].update(score=median(votes), cases=1)
    ranked = sorted(((-s["score"], edge) for edge, s in stats.items() if s["score"]))
    require(ranked == [(-u["score"], tuple(u["edge"])) for u in report["edges"]],
            "wrong promotion order")
    return stats


def relative_time(t):
    if t["identical"]:
        require(not t["median_fs"] and not any(t["samples_ns"]), "invalid tied trial")
        return 0
    a, b = t["median_fs"]
    for price, raw in zip((a, b), t["samples_ns"], strict=True):
        require(abs(ticks(raw) - price) <= 1, "incorrect trial median")
    return (1 if b > a else -1) * (SCALE * abs(b - a) // a)


def save_weights(base, table, out):
    with out.open("x") as f:
        for line in base.read_text().splitlines():
            row, col, price = line.split("\t")
            if row != "matrix_row":
                price = table[row, col]
            print(row, col, price, sep="\t", file=f)


def replay(root, dest):
    dest.mkdir()
    audit(root, dest / "rows.tsv")
    setup = json.loads((root / "setup.json").read_text())
    require(setup["mode"] in {"second", "attention"}, "expected second-order fit")
    train = set(setup["training"])
    valid = set(setup["validation"])
    losses = defaultdict(dict)
    for line in (root / "trace.jsonl").read_text().splitlines():
        t = json.loads(line)
        meta = t["info"]
        if meta["stage"] in {"joint", "validation"}:
            group = losses[meta["epoch"], meta.get("proposal", "validation")]
            require(t["case"] not in group, "duplicated loss")
            group[t["case"]] = relative_time(t)

    def loss(e, arm):
        values = losses[e, arm]
        require(set(values) == (valid if arm == "validation" else train), "incomplete loss")
        return sum(values.values())

    stock = prices(root / "stock.tsv")
    current, ablated, marginal = stock, stock, stock
    history = [(0, -1, stock, stock, stock)]
    summary = []
    for e in range(setup["epochs"]):
        report = json.loads((root / f"projection-{e}.json").read_text())
        stats = scan(root, e, setup, report)
        singles = prices(root / f"singles-{e}.tsv")
        alt = prices(root / f"proposal-{e}.tsv")
        selected = set()
        within = set()
        best = 0
        for i, u in enumerate(report["edges"]):
            edge = u["edge"]
            if selected.issuperset(edge):
                require(u["status"] == "already covered", "covered pair repriced")
                continue
            cost = loss(e, f"add-{i}")
            applied = cost < best - report["margin_ppm"]
            require(cost == u["loss"] and applied == u["accepted"], "wrong pair update")
            if applied:
                best = cost
                selected.update(edge)
                if not cross(edge):
                    within.update(edge)
                stats[tuple(edge)]["accepted"] = 1
        def project(base, rows):
            return {k: alt[k] if k[0] in rows else v for k, v in base.items()}
        candidates = dict(incumbent=current, singles=singles,
                          pairs=project(current, selected), combined=project(singles, selected))
        costs = {"incumbent": 0}
        for arm, table in candidates.items():
            if arm == "incumbent":
                continue
            require(prices(root / f"{arm}-{e}.tsv") == table, f"wrong {arm} projection")
            costs[arm] = loss(e, arm)
            require(costs[arm] == report["training_sum_ppm"][arm], "wrong training loss")
        chosen = min(costs, key=costs.get)
        require(chosen == report["winner"], "wrong winner")
        nxt = prices(root / f"epoch-{e}.tsv")
        require(nxt == candidates[chosen], "wrong next epoch state")
        if chosen in {"singles", "combined"}:
            individual_rows = {k[0] for k, v in singles.items() if v != current[k]}
            ablated = project(ablated, individual_rows)
            marginal = project(marginal, individual_rows)
        if chosen in {"pairs", "combined"}:
            ablated = project(ablated, within)
        history.append((loss(e, "validation"), e, nxt, ablated, marginal))
        current = nxt
        for edge, s in sorted(stats.items()):
            summary.append(dict(epoch=e, x=edge[0], y=edge[1], cross=cross(edge),
                                **{k: s[k] for k in ("cases", "trials", "visited", "measured",
                                                     "reach", "odd", "veto", "score", "accepted")}))
        print(e, chosen, "pairs", len(stats), "measurable", sum(bool(s["measured"]) for s in stats.values()),
              "proposed", len(report["edges"]), "selected in pair arm", sorted(selected))
    with (dest / "edges.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    _, index, model, control, no_pairs = min(history, key=lambda s: s[0])
    decision = json.loads((root / "selection.json").read_text())
    require(decision["validation_sum_ppm"] == [s[0] for s in history[1:]], "validation wrong")
    require(decision["selected_epoch"] == (index if index >= 0 else None), "wrong epoch")
    require(prices(root / "frozen.tsv") == model, "frozen model changed")
    print("Frozen epoch", index, "rows attributable only to cross-stage decisions",
          sorted({k[0] for k in model if model[k] != control[k]}))
    save_weights(root / "stock.tsv", control, dest / "without-cross.tsv")
    print("Rows attributable only to pair updates",
          sorted({k[0] for k in model if model[k] != no_pairs[k]}))
    save_weights(root / "stock.tsv", no_pairs, dest / "without-pairs.tsv")


if __name__ == "__main__":
    replay(Path(sys.argv[1]), Path(sys.argv[2]))
