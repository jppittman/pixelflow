"""Audit installed expression-conditioned choices after joint_eval/verify.py.

Usage: python3 -B attention_audit.py RESULT_DIRECTORY > attention.json
The stock slot must hold the static reference. The learned slot must contain
the JSON policy. Run once per completed six-order comparison.
"""

import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median

from verify import check

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "joint"))
from decision_registry import policy_schema, prices, schema_for_keys


def edits(arm):
    entries = arm["edits"]
    weights = {(r, c): weight for r, c, weight in entries}
    check(len(weights) == len(entries), "duplicate installed coefficient")
    check(arm["changed"] == [f"{r}.{c}" for r, c in weights],
          "reported and installed coefficient changes disagree")
    return weights


def audit(root):
    manifest = json.loads((root / "manifest.json").read_text())["sha256"]
    for name in ("prices.tsv", "reference.tsv"):
        check(sha256((root / name).read_bytes()).hexdigest() == manifest[name],
              f"checkpoint changed: {name}")
    model = json.loads((root / "prices.tsv").read_text())
    check(isinstance(model, dict) and type(model["live_keys"]) is bool,
          "expected JSON attention policy with explicit candidate ranking")
    static = prices(root / "reference.tsv")
    schema = policy_schema(model)
    check(schema == schema_for_keys(static), "reference and policy schemas differ")
    labels = schema.rows
    observations = [json.loads(line) for line in (root / "paired.jsonl").read_text().splitlines()]
    check(len(observations) == 72, "expected six orders over twelve shaders")
    width = observations[0]["stock"]["price_count"]
    check(schema.accepts_width(width), "unregistered installed model width")
    reference = edits(observations[0]["stock"])
    check(all(static[key] == weight for key, weight in reference.items()),
          "installed static weights disagree with reference")

    reports = []
    for i in range(12):
        group = [obs for obs in observations if obs["main"]["index"] == str(i)]
        check(len(group) == 6 and {obs["main"]["block"] for obs in group} == set(range(6)),
              f"incomplete measurements for shader {i}")
        first = group[0]
        choices = first["learned"]["choices"]
        check(isinstance(choices, list) and len(set(choices)) == len(choices)
              and set(choices) <= labels, f"unknown or duplicate choices for shader {i}")
        installed = edits(first["learned"])
        check(installed.keys() <= static.keys(), f"unknown coefficient for shader {i}")
        # Both edit lists omit platform defaults. A key present on one side
        # differs even when its counterpart reverted to that platform value.
        differences = sorted({r for r, c in installed.keys() | reference.keys()
                              if installed.get((r, c)) != reference.get((r, c))})
        for obs in group:
            fixed, head = obs["stock"], obs["learned"]
            check(fixed["attention_ns"] is None and fixed["choices"] is None,
                  "unexpected query on reference")
            check(0 < head["attention_ns"] <= head["selection_ns"],
                  "attention time missing from selection clock")
            check(edits(fixed) == reference, "reference prices changed")
            check(head["choices"] == choices and edits(head) == installed,
                  f"policy changed across repetitions for shader {i}")
            for arm in ("stock", "learned"):
                record = obs[arm]
                check(record["price_count"] == width, "incomplete installed model")
                check(record["limits"] == obs["main"]["limits"], f"unequal caps for shader {i}")
                check(record["sha256"] == first[arm]["sha256"], "inconsistent artifacts")
                check(record == json.loads((root / record["directory"] / "run.json").read_text()),
                      "worker and paired records disagree")
        base, trial = first["stock"]["sha256"], first["learned"]["sha256"]
        changed = {f: base[f] != trial[f] for f in ("term", "image", "output")}
        live = model["live_keys"] and bool({"exploration.rule", "exploration.binding"} & set(choices))
        check(differences or live or not any(changed.values()),
              "program changed with identical prices and no live priority callbacks")
        reports.append({
            "name": first["main"]["name"],
            "choices": choices,
            "rows_changed_vs_static": differences,
            "artifact_changed_vs_static": changed,
            "attention_ns": median(obs["learned"]["attention_ns"] for obs in group),
            "execution_ratio_vs_static": median(obs["learned"]["ns_output"] / obs["stock"]["ns_output"]
                                                for obs in group),
        })
    return {
        "distinct_choice_sets": len({frozenset(r["choices"]) for r in reports}),
        "shaders_per_choice": Counter(label for r in reports for label in r["choices"]),
        "changed_without_price_delta": [r["name"] for r in reports if not r["rows_changed_vs_static"]
                                        and any(r["artifact_changed_vs_static"].values())],
        "shaders_with_changed_weights": sum(bool(r["rows_changed_vs_static"]) for r in reports),
        "changed_artifacts": {f: sum(r["artifact_changed_vs_static"][f] for r in reports)
                              for f in ("term", "image", "output")},
        "median_attention_ns": median(r["attention_ns"] for r in reports),
        "shaders": reports,
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
