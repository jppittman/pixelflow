"""Recheck a completed six-order, three-arm run and report repeat sensitivity."""
from pathlib import Path
from itertools import permutations
from statistics import geometric_mean as gm, median
from hashlib import sha256
import json
import sys

from compare import require_stop

ARMS = ("main", "stock", "learned")


def check(ok, diagnostic):
    if not ok:
        raise ValueError(diagnostic)


def report(folder):
    rows = [json.loads(line) for line in (folder / "paired.jsonl").read_text().splitlines()]
    summary = json.loads((folder / "summary.json").read_text())
    files = json.loads((folder / "manifest.json").read_text())["sha256"]
    reference = "reference.tsv" in files
    for name in ["prices.tsv"] + (["reference.tsv"] if reference else []):
        check(sha256((folder / name).read_bytes()).hexdigest() == files[name], name)
    if reference:
        print("Stock slot is a frozen reference", files["reference.tsv"])
    blocks = [[r for r in rows if int(r["main"]["index"]) == i] for i in range(12)]
    check(len(rows) == 72 and len(summary["shaders"]) == 12, "incomplete comparison")
    for group in blocks:
        orders = {tuple(sorted(ARMS, key=lambda a: r[a]["position"])) for r in group}
        check(len(group) == 6 and orders == set(permutations(ARMS)), "unbalanced measurements")
        for r in group:
            for a in ARMS:
                obs = r[a]
                policy = "learned" if a == "stock" and reference else a
                check(obs["arm"] == policy and obs.get("slot", a) == a, "wrong checkpoint slot")
                check(len(obs["samples_ns"]) == 31 and obs["reps"] == 32, "timing protocol")
                check(obs["ns_output"] == median(obs["samples_ns"])/(32*4096), "sample mismatch")
                require_stop(obs["stop"])
                for k, expected in obs["sha256"].items():
                    digest = sha256((folder / obs["directory"] / k).read_bytes()).hexdigest()
                    check(digest == expected, f"{k} digest changed")
                for k in ["source", "uniforms"]:
                    check(obs["sha256"][k] == group[0]["main"]["sha256"][k], f"input {k}")
                for k, cap in obs["limits"].items():
                    check(cap <= r["main"]["limits"][k], f"raised {k} cap")
    print("Checked all 216 processes, inputs, images, outputs and search limits.")
    for first, second in [("main", "stock"), ("main", "learned"), ("stock", "learned")]:
        label = f"{second}_over_{first}"
        def aggregate(key, skip):
            return gm(median(r[second][key]/r[first][key] for r in g if r[first]["block"] != skip)
                      for g in blocks)
        t = aggregate("ns_output", None)
        check(abs(t-summary["ratios"][label]["execution_geomean_ratio"]) < 1e-10, label)
        loo = [(aggregate("ns_output", i)-1)*100 for i in range(6)]
        sides = [s[label] for s in summary["shaders"]]
        print(f"{label}   execution {100*(t-1):+.3f}%   compile {100*(aggregate('compile_ns', None)-1):+.3f}%")
        print(f"  leave one repeat out {min(loo):+.3f}% ... {max(loo):+.3f}%")
        print(f"  changed terms {sum(not p['same_term'] for p in sides)}, changed images {sum(not p['same_image'] for p in sides)}, lower caps {sum(min(p['cap_delta'].values())<0 for p in sides)}")
        print(f"  wins on different images {sum(not p['same_image'] and p['ns_ratio'] < 1 for p in sides)}")
    for s in summary["shaders"]:
        print(s["name"], *(f"{s[a]['ns_output']:.4f}" for a in ARMS),
              *(f"{(s[k]['ns_ratio']-1)*100:+.2f}%" for k in ["learned_over_main", "learned_over_stock"]))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
