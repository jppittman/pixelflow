"""Replay a fitted attention head from the saved queries and clock records."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median
import sys

from audit import require
from decision_registry import policy_schema, schema_for_setup
from mixed_audit import check_quartet, cross


def data(path):
    return json.loads(path.read_text())


def lines(path):
    for line in path.read_text().splitlines():
        yield json.loads(line)


def factors(root, record):
    index, rows = record["index"], record["rows"]
    settings = data(root / "setup.json")
    require(list(sorted(index, key=index.get)) == settings["training"], "query order")
    schema = schema_for_setup(settings)
    require(rows == schema.indices, "wrong decision indices")
    require(sorted(index.values()) == list(range(len(settings["training"]))), "incomplete fit")
    require(not set(index).intersection(settings["validation"]), "validation data leak")
    unary, pair = [], []
    for v in lines(root / "trace.jsonl"):
        if v["info"]["stage"] != "gradient" or v["identical"]:
            continue
        a, b = v["median_fs"]
        amount = 1000000 * abs(a-b) // a
        if amount > 20000:
            unary.append([index[v["case"]], rows[v["info"]["row"]], None,
                          5 if b < a else 10, amount])
    groups = defaultdict(list)
    scanned, timed = set(), set()
    for v in lines(root / "mixed-0.jsonl"):
        check_quartet(v, 20000, settings["rounds"])
        x, y = rows[v["x"]], rows[v["y"]]
        require(x < y, "wrong row ordering")
        scanned.add((x, y))
        if v["times_fs"]:
            timed.add((x, y))
            groups[index[v["case"]], x, y].append(v)
    require(len(scanned) == len(rows)*(len(rows)-1)//2, "partial mixed sweep")
    for key, group in sorted(groups.items()):
        a, b, c, d = t = group[0]["times_fs"]
        w = 1000000 * abs(a-b-c+d) // a
        if group[0]["credit_ppm"]:
            require(len(group) == 3, "missing confirmations")
            vote = median(r["credit_ppm"] for r in group)
            if vote:
                pair.append([*key, 7, vote])
        else:
            require(len(group) == 1, "unexpected repeat")
            if w <= 20000:
                continue
            miss = sum(1 << j for j, t0 in enumerate(t) if t0*100 >= 98*a)
            slow = sum(1 << j for j, t0 in enumerate(t) if t0*100 > 102*a)
            for mask in [0 if miss == 7 else miss, slow]:
                if mask.bit_count() % 2:
                    pair.append([*key, mask, w])
    require(unary == record["unary"] and pair == record["mixed"], "incorrect factors")
    return len(timed)


def replay(heads, record, label):
    rows = record["rows"]
    names = sorted(rows, key=rows.get)
    q = record["queries"]
    require(len(q) == len(record["index"]) and all(len(x) == 8 for x in q), "query width")
    votes = record["unary"] + (record["mixed"] if label == "dag" else [])
    chosen = [[0]*len(rows) for _ in q]
    weights = [0]*len(rows)
    def loss():
        return sum(weight for i, x, y, mask, weight in votes
                   if mask >> (chosen[i][x] + (2*chosen[i][y] if y is not None else 0)) & 1)
    start = prev = loss()
    joint = []
    for event in lines(heads / (label + ".jsonl")):
        bit = event["bit"]
        require(0 <= bit <= 512, "query bit")
        for name in (event["x"], event["y"]):
            if name is None:
                continue
            r = rows[name]
            weights[r] ^= 1 << bit
            for sample, pred in zip(q, chosen, strict=True):
                pred[r] ^= 1 if bit == 512 else (sample[bit//64] >> (bit % 64)) & 1
        now = loss()
        require((prev, now, prev-now) == (event["before"], event["after"], event["gain"])
                and now < prev, "incorrect pullback")
        if event["y"] is not None:
            joint.append((event["x"], event["y"]))
        prev = now
    fit = data(heads / (label + ".json"))
    require(policy_schema(fit).indices == rows, "checkpoint schema changed")
    require(fit["fixed_caps"] and fit["live_keys"], "unexpected evaluation mode")
    for name, expected in zip(names, weights, strict=True):
        col = fit["columns"][name]
        actual = (int(col["bias"]) << 512) | sum(w << (64*j) for j, w in enumerate(col["bits"]))
        require(expected == actual, "unreplayable column " + name)
    return dict(loss=[start, prev], votes=len(votes), joint_steps=joint,
                mixed_stage_steps=[p for p in joint if cross(p)],
                rows_with_signal=len({r for _, x, y, _, _ in votes for r in (x,y) if r is not None}),
                columns_with_input=[r for r in names if any(fit["columns"][r]["bits"])],
                active_rows=dict(Counter(names[j] for outputs in chosen
                                         for j, yes in enumerate(outputs) if yes)))


if __name__ == "__main__":
    root, heads = map(Path, sys.argv[1:])
    record = data(heads / "training.json")
    timed = factors(root, record)
    print(json.dumps({"timed_pairs": timed,
                      **{name: replay(heads, record, name) for name in ["marginal", "dag"]}}, indent=2))
