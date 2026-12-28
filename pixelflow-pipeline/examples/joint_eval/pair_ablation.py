"""Four settings of an already frozen two-row policy. Diagnostic only."""
import json
from pathlib import Path
from statistics import geometric_mean, median
import subprocess
import sys

from compare import FILES, require, save, digest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "joint"))
from decision_registry import policy_schema, prices


def ablate(base, comparison, out):
    require(prices(base).keys() == prices(comparison / "prices.tsv").keys(), "incompatible matrices")
    stock = base.read_text().splitlines()
    joint = (comparison / "prices.tsv").read_text().splitlines()
    aligned = list(zip(stock, joint, strict=True))
    rows = sorted({a.split("\t")[0] for a, b in aligned if a != b})
    require(len(rows) == 2, "requires exactly two changed rows")
    require(all(a.rsplit("\t", 1)[0] == b.rsplit("\t", 1)[0] for a,b in aligned),
            "unaligned parameters")
    out.mkdir()
    for mask in range(4):
        on = {row for bit, row in enumerate(rows) if mask & (1 << bit)}
        (out / f"{mask}.tsv").write_text("".join(
            (b if a.split("\t")[0] in on else a) + "\n" for a, b in aligned))
    require(digest(out / "3.tsv") == digest(comparison / "prices.tsv"), "joint mismatch")
    require(digest(out / "0.tsv") == digest(base), "base mismatch")
    measure(comparison, out, rows, base)


def remove_update(comparison, out, rows):
    """Undo one or both bias flips while leaving every other decision in place."""
    src = comparison / "prices.tsv"
    policy = json.loads(src.read_text())
    schema = policy_schema(policy)
    require(len(set(rows)) == len(rows) == 2, "expected two distinct rows")
    require(policy["fixed_caps"] and all(policy["columns"][r]["bias"] for r in rows),
            "expected two selected constant directions under fixed caps")
    out.mkdir()
    for mask in range(4):
        corner = json.loads(src.read_text())
        for i, row in enumerate(rows):
            corner["columns"][row]["bias"] = bool(mask & (1 << i))
        save(out / f"{mask}.tsv", corner)
    require(json.loads((out / "3.tsv").read_text()) == policy, "changed combined endpoint")
    measure(comparison, out, rows, None, schema)


def measure(comparison, out, rows, base, schema=None):
    targets = json.loads((comparison / "summary.json").read_text())["shaders"]
    manifest = json.loads((comparison / "manifest.json").read_text())
    # With a frozen reference, an upstream intervention can legitimately
    # change the selected term and lower caps inside the main envelope.
    reference = manifest["sha256"].get("reference.tsv")
    if reference is not None and base is not None:
        require(digest(base) == reference, "mismatched ablation reference")
    for filename in ("stock", "prices.tsv"):
        require(digest(comparison / filename) == manifest["sha256"][filename], "input changed")
    print(rows)
    summary = []
    for i, target in enumerate(targets):
        runs = [[] for _ in range(4)]
        for block in range(8):
            # Each arm occurs twice at each position, with balanced predecessors.
            for pos, offset in enumerate((0, 1, 3, 2)):
                m = (i + block + offset) % 4
                folder = out / f"{i}-{block}-{m}"
                result = json.loads(subprocess.check_output(
                    [str(comparison / "stock"), "learned", str(i), "31", "32",
                     str(folder), str(out / f"{m}.tsv")], text=True))
                require(result["stop"] != "Timeout", "search timed out")
                limits = result["limits"]
                if base is None:
                    require(limits == target["main"]["limits"], "different search caps")
                    require(result["extent"] == [64, 64] and result["price_count"] == target["learned"]["price_count"]
                            and schema.accepts_width(result["price_count"]),
                            "wrong lattice or incomplete matrix")
                    require(result["attention_ns"] > 0, "missing query cost")
                elif reference is None:
                    require(limits == target["stock"]["limits"], "inconsistent search limits")
                else:
                    upper = target["main"]["limits"]
                    require(limits.keys() == upper.keys() and all(limits[k] <= upper[k] for k in limits),
                            "search cap exceeds main")
                require(len(result["samples_ns"]) == 31 and result["reps"] == 32
                        and min(result["samples_ns"]) > 0, "bad sample")
                hashes = {k: digest(folder / k) for k in FILES}
                for k in (("source", "uniforms", "term") if base is not None and reference is None else ("source", "uniforms")):
                    require(hashes[k] == target["stock"]["digests"][k], f"changed {k}")
                if m == 3 or (base is not None and m == 0):
                    ref = target["stock" if m == 0 else "learned"]["digests"]
                    require(hashes == ref, "different endpoint")
                if runs[m]:
                    require(hashes == runs[m][0]["hashes"] and limits == runs[m][0]["limits"],
                            "non-reproducible arm")
                result.update(hashes=hashes, position=pos,
                              ns=median(result["samples_ns"]) / (32 * 4096))
                save(folder / "run.json", result)
                runs[m].append(result)
        if base is None:
            chosen = set(runs[3][0]["choices"])
            for m, group in enumerate(runs):
                expected = chosen ^ {r for bit, r in enumerate(rows) if not m & (1 << bit)}
                require(all(set(v["choices"]) == expected for v in group), "wrong selectors")
        ids = [group[0]["hashes"]["image"] for group in runs]
        for j, group in enumerate(runs):
            require(group[0]["hashes"]["output"] == runs[ids.index(ids[j])][0]["hashes"]["output"],
                    "identical image produced different outputs")
        raw = [[r["ns"] for r in group] for group in runs]
        times = [median(arm) for arm in raw]
        # Pool replicas per block. One program cannot interact with itself.
        pooled = [[median(raw[j][b] for j in range(4) if ids[j] == ids[m])
                   for m in range(4)] for b in range(8)]
        deltas = [100 * (a - b - c + d) / a for a,b,c,d in pooled]
        gains = [100 * (d / min(a,b,c) - 1) for a,b,c,d in pooled]
        row = dict(name=target["name"], ns=times, ids=[ids.index(x) for x in ids],
                   terms=len({g[0]["hashes"]["term"] for g in runs}),
                   outputs=len({g[0]["hashes"]["output"] for g in runs}),
                   slots=[g[0]["spill_count"] for g in runs],
                   ratios=[median(t[m]/t[0] for t in pooled) for m in range(4)],
                   mixed_pct=median(deltas), best_pct=median(gains),
                   wins=sum(g < -2 for g in gains))
        print(row["name"], row["ids"], *[round(t, 3) for t in times],
              round(row["mixed_pct"], 1), round(row["best_pct"], 1), row["wins"], flush=True)
        summary.append(row)
    aggregate = [geometric_mean(s["ratios"][i] for s in summary) for i in range(4)]
    print("geomeans with ties", aggregate)
    save(out / "summary.json", dict(rows=rows, shaders=summary, aggregate=aggregate))


if __name__ == "__main__":
    if sys.argv[1] == "--remove-bias":
        _, _, run, out, x, y = sys.argv
        remove_update(Path(run).resolve(), Path(out).resolve(), [x, y])
    else:
        ablate(*(Path(s).resolve() for s in sys.argv[1:]))
