"""Replay matched nominations, acceptance, and both frozen selectors from raw trials."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import median
import sys

from audit import require
from decision_registry import policy_schema, prices, schema_for_setup
from mixed_audit import check_quartet, ticks


def read(path):
    return json.loads(path.read_text())


def records(path):
    with path.open() as f:
        for line in f:
            require(line.endswith("\n"), f"truncated record in {path}")
            yield json.loads(line)


def support(q, bit):
    return bit == 512 or bool(q[bit // 64] >> (bit % 64) & 1)


def screen(src, original, setup, cases, rows, free, stats):
    base, alt = [prices(src / name) for name in ("stock.tsv", "proposal-0.tsv")]
    require(set(base) == set(alt) == set(original), "coefficient schema")
    require(all(v == (base[k] if k[0] not in free else original[k]) for k, v in alt.items()),
            "budget drift or changed proposals")
    require({k[0] for k in base if base[k] != alt[k]} == free, "empty direction")
    rounds = setup["rounds"]
    seen, singles, pairs = set(), [], []
    for v in records(src / "trace.jsonl"):
        i, info = cases[v["case"]], v["info"]
        if info["stage"] == "census":
            require(v["identical"], "unstable census")
            continue
        r = info["row"]
        require(info["stage"] == "gradient" and info["epoch"] == 0
                and not info["condition_home"] and info["mask"] == [], "marginal context")
        require((i, r) not in seen, "duplicate marginal")
        seen.add((i, r))
        if v["identical"]:
            require(v["median_fs"] is None and not any(v["samples_ns"]), "priced identity")
            continue
        a, b = v["median_fs"]
        require(all(len(s) == rounds and abs(ticks(s) - t) <= 1
                    for s, t in zip(v["samples_ns"], [a, b], strict=True)), "single time")
        require(v["gradient_fs"] == b - a, "single derivative")
        stats["timed_single"] += 1
        w = abs(a-b)*1_000_000//a
        if w > 20_000:
            singles.append([i, rows[r], None, 5 if a > b else 10, w])
    require({r for _, r in seen} == free, "single coverage")
    stats["single_cases"] = len(seen)
    groups, edges, timed = defaultdict(list), set(), set()
    for v in records(src / "mixed-0.jsonl"):
        edge = v["x"], v["y"]
        edges.add(edge)
        g = groups[cases[v["case"]], edge]
        require(not v["home"] and v["repeat"] == len(g), "pair context or order")
        g.append(check_quartet(v, 20_000, rounds))
        if v["times_fs"] is not None:
            stats["timed_quartets"] += 1
            timed.add(edge)
        else:
            stats["cancelled_quartets"] += 1
    require(edges == set(combinations(sorted(free), 2)), "pair coverage")
    stats.update(dict(screened_edges=len(edges), timed_edges=len(timed)))
    for (i, (x, y)), votes in sorted(groups.items()):
        require(len(votes) == (3 if votes[0] else 1), "pair confirmations")
        if median(votes):
            pairs.append([i, rows[x], rows[y], 7, median(votes)])
    return singles, pairs, [[*k, v, alt[k]] for k, v in sorted(base.items())]


def nominations(qs, factors, names):
    by_edge = defaultdict(dict)
    for i, x, y, mask, w in factors:
        edge = (x,) if y is None else (x, y)
        require(i not in by_edge[edge], "duplicate factor")
        by_edge[edge][i] = w if mask & 1 else -w
    moves = []
    for edge, gains in by_edge.items():
        if max(gains.values()) <= 0:
            continue
        def candidates():
            for b in range(512):
                on = [i for i, q in enumerate(qs) if support(q, b)]
                if 0 < len(on) < len(qs):
                    yield sum(gains.get(i, 0) for i in on), -len(on), -b
        gain, _, bit = max(candidates())
        moves.append((-max(gain, sum(gains.values())), [names[r] for r in edge], -bit))
    return sorted(moves)


def gain(v, n):
    samples = v["samples_ns"]
    if v["identical"]:
        require(not any(samples) and v["gain_ppm"] == v["changed_outputs"] == 0,
                "credit for unchanged executable")
        return 0
    require(len(samples) == 2 and all(len(s) == n for s in samples), "sample count")
    a, b = map(ticks, samples)
    # Serialized times can reconstruct one femtosecond to either side of a tick.
    require(any(int(1_000_000*(u-w)/u) == v["gain_ppm"]
                for u in range(a-1, a+2) for w in range(b-1, b+2)), "raw time mismatch")
    return v["gain_ppm"]


def replay(src, heads, proposal):
    setup = read(src / "setup.json")
    train, valid = setup["training"], setup["validation"]
    schema = schema_for_setup(setup)
    require(setup["mode"] == "collect-matched" and setup["coin_denominator"] is None, "mode")
    if setup.get("packed_frames"):
        require({c for c in train if c.startswith("frame/")} ==
                {"frame/orbit", "frame/masked", "frame/named"}
                and [c for c in valid if c.startswith("frame/")] == ["frame/twin"],
                "wrong frame split")
    cases = {name: i for i, name in enumerate(train)}
    rows, free = schema.indices, schema.free
    names = list(rows)
    require(read(src / "collected.json")["free"] == sorted(free), "adjustable rows changed")
    stats = Counter()
    unary, mixed, values = screen(src, prices(proposal), setup, cases, rows, free, stats)
    data = read(heads / "training.json")
    require(data["index"] == cases and data["rows"] == rows, "index")
    require(data["unary"] == unary and data["mixed"] == mixed, "wrong training factors")
    qs = data["queries"]
    require(len(qs) == len(train) and all(len(q) == 8 for q in qs), "query count or width")
    moves = nominations(qs, unary + mixed, names)
    groups = defaultdict(dict)
    complete = {}
    for v in records(heads / "comparisons.jsonl"):
        case = v["case"]
        if v["stage"] == "complete":
            require(case not in complete and v["bit"] is None, "duplicate or partial final")
            complete[case] = gain(v, max(24, setup["rounds"]))
            continue
        g = groups[v["step"], v["bit"], v["repeat"]]
        require(v["stage"] == "update" and case not in g, "wrong trial stage or duplicate")
        g[case] = gain(v, setup["rounds"])
        stats["update_trials"] += 1
        stats["update_identical"] += v["identical"]
    require(set(complete) == set(train), "incomplete final training evaluation")
    columns = {r: dict(bias=False, bits=[0]*8) for r in names}
    winners = []
    for step, (v, move) in enumerate(zip(records(heads/"updates.jsonl"), moves, strict=True)):
        neg, labels, bit = move
        require((step, labels, -neg, [512, bit]) ==
                (v["step"], v["rows"], v["proposed_gain"], v["bits"]), "proposal changed")
        scores = []
        for b in [512, bit]:
            arm = []
            for repeat in range(3):
                group = groups.pop((step, b, repeat))
                require(set(group) == {c for c in train if support(qs[cases[c]], b)},
                        "wrong comparison support")
                arm.append(sum(group.values()))
            scores.append(arm)
        require(scores == v["gains_ppm"], "gain sum mismatch")
        a, b = map(median, scores)
        pick = None if max(a, b) <= 20_000 else (512 if a >= b else bit)
        require(pick == v["accepted_bit"], "wrong acceptance")
        if pick is not None:
            winners.append([labels, pick])
            for r in labels:
                if pick == 512:
                    columns[r]["bias"] ^= True
                else:
                    columns[r]["bits"][pick//64] ^= 1 << (pick % 64)
    require(not groups, "unaccounted trials")
    for label in ["dag", "blind"]:
        policy = read(heads / f"{label}.json")
        require(policy_schema(policy) == schema, "checkpoint schema changed")
        if setup.get("packed_frames"):
            require(policy["frame"] == dict(revision=1, interactions=setup["frame_interactions"]),
                    "frame prior changed after collection")
        require(policy["live_keys"] and policy["fixed_caps"] and policy["values"] == values
                and policy["columns"] == columns, "checkpoint replay mismatch")
        for col in columns.values():
            col["bits"] = [0]*8
    held = defaultdict(dict)
    for v in records(heads / "validation.jsonl"):
        group = held[v["stage"]]
        require(v["case"] not in group and v["bit"] is None, "validation context")
        group[v["case"]] = gain(v, max(24, setup["rounds"]))
    require(set(held) == {"dag", "blind"} and all(set(g) == set(valid) for g in held.values()),
            "validation coverage")
    return dict(stats=stats, unary=len(unary), joint=[[train[i], names[x], names[y], w]
                for i, x, y, _, w in mixed], proposals=len(moves), accepted=winners,
                mean_gain_ppm={k: round(sum(g.values())/len(g), 2)
                               for k, g in dict(held, train=complete).items()})


if __name__ == "__main__":
    print(json.dumps(replay(*map(Path, sys.argv[1:])), indent=2))
