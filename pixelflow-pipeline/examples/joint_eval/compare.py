"""Run a balanced comparison from two separately built release examples.

Each block uses one fresh subprocess per arm and shader. A complete six-round
cycle covers every permutation. Use --smoke to avoid the evaluation suite.
Each samples_ns entry is the elapsed time of --reps calls on a 64 x 64 grid.
Keep all raw measurements. The identity-neutral aggregate counts identical
machine code on identical input as a tie, regardless of clock fluctuations.
Build both workers with cargo build --locked --release -p pixelflow-pipeline
--example joint_eval, in separate target directories. The main adapter calls
measure and compile_term. The integrated adapter passes the same model to
measure_with_search and compile_term_with_schedule. For example, run
python3 -B pixelflow-pipeline/examples/joint_eval/compare.py prices.tsv run01
from the integrated checkout. Append --smoke for a synthetic check.
With --reference MATRIX the stock slot holds that frozen reference instead
of integration defaults. Both candidates must fit the main worker's caps.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import struct
import subprocess
import sys

ARMS = ("main", "stock", "learned")
ORDERS = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0), (1, 0, 2), (0, 2, 1))
FILES = ("source", "uniforms", "term", "image", "output")
PIXELS = 64 * 64
MED = statistics.median


def require(ok, message):
    if not ok:
        raise ValueError(message)


# The names joint_eval.rs writes: the Debug form of pixelflow-search's
# SaturationStop. Each is a deterministic count, so a run that stopped on a
# cap is as reproducible as one that quiesced, and the comparison holds its
# arms to matched caps. No stop is a clock: a worker that runs past its
# wall-clock ceiling panics and writes no record.
STOPS = frozenset(("Quiesced", "MintedCap", "IterationCeiling", "ApplicationBudget"))


def require_stop(stop):
    if stop not in STOPS:
        raise ValueError(f"unknown saturation stop {stop!r}, expected one of {sorted(STOPS)}")


def save(path, data):
    with path.open("x") as target:
        json.dump(data, target, allow_nan=False, sort_keys=True, indent=2)
        target.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(args):
    dest = args.directory
    dest.mkdir()
    inputs = {"main": args.main, "stock": args.integrated, "prices.tsv": args.checkpoint,
              "compare.py": Path(__file__)}
    if args.reference is not None:
        inputs["reference.tsv"] = args.reference
    files = {}
    for name, path in inputs.items():
        out = dest / name
        files[name] = digest(path)
        shutil.copy2(path, out)
        require(digest(out) == files[name], f"input changed while freezing {name}")
    save(dest / "manifest.json", {
        "sha256": files, "samples": args.samples, "reps": args.reps, "rounds": args.rounds,
        "smoke": args.smoke, "orders": ORDERS, "arguments": sys.argv,
    })
    return files


def measure(args, arm, index, block, position):
    root = args.directory
    folder = root / f"{index}-{block:03d}-{arm}"
    reference = arm == "stock" and args.reference is not None
    policy = "learned" if reference else arm
    cmd = [str(root / ("main" if arm == "main" else "stock")), policy, str(index),
           str(args.samples), str(args.reps), str(folder)]
    if policy == "learned":
        cmd.append(str(root / ("reference.tsv" if reference else "prices.tsv")))
    p = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
    row = json.loads(p.stdout)
    require(row["arm"] == policy and row["index"] == str(index), "wrong worker")
    require(row["extent"] == [64, 64] and row["origin"] == [0, 0], "wrong lattice")
    require(len(row["samples_ns"]) == args.samples and row["reps"] == args.reps,
            "wrong timing protocol")
    require(row["compile_ns"] == row["selection_ns"] + row["emission_ns"] > 0,
            "invalid compile clock")
    require(min(row["samples_ns"]) > 0, "invalid execution sample")
    require((folder / "output").stat().st_size == PIXELS * 4, "incomplete output")
    require((folder / "image").stat().st_size == row["image_bytes"] > 0, "invalid image")
    row["sha256"] = {name: digest(folder / name) for name in FILES}
    row.update(slot=arm, block=block, position=position, directory=folder.name,
               ns_output=MED(row["samples_ns"]) / (args.reps * PIXELS))
    save(folder / "run.json", row)
    return row


def compare(root, first, second):
    for field in ("index", "name", "family", "tier", "extent", "origin", "reps"):
        require(first[field] == second[field], f"input disagreement on {field}")
    for field in ("source", "uniforms"):
        require(first["sha256"][field] == second["sha256"][field],
                f"{first['name']} {field} differs")
    delta = {k: v - first["limits"][k] for k, v in second["limits"].items()}
    arrays = [(root / row["directory"] / "output").read_bytes() for row in (first, second)]
    bits = [struct.unpack(f"<{PIXELS}I", data) for data in arrays]
    floats = [struct.unpack(f"<{PIXELS}f", data) for data in arrays]
    changed = sum(a != b for a, b in zip(*bits))
    finite = []
    bad = 0
    for a, b in zip(*floats):
        if math.isfinite(a) and math.isfinite(b):
            finite.append((abs(a-b), abs(a-b) / (1 + max(abs(a), abs(b)))))
        elif not (a == b or (math.isnan(a) and math.isnan(b))):
            bad += 1
    require(finite, f"{first['name']} has no mutually finite samples")
    same_image = first["sha256"]["image"] == second["sha256"]["image"]
    require(not same_image or changed == 0, "identical image and inputs disagree")
    return {
        "same_term": first["sha256"]["term"] == second["sha256"]["term"],
        "same_image": same_image, "changed_outputs": changed,
        "max_abs": max(f[0] for f in finite), "max_scaled": max(f[1] for f in finite),
        "nonfinite_mismatches": bad, "nonfinite_either": PIXELS - len(finite),
        "actual_delta": {k: v - first["actual"][k] for k, v in second["actual"].items()},
        "cap_delta": delta, "ns_ratio": second["ns_output"] / first["ns_output"],
        "compile_ratio": second["compile_ns"] / first["compile_ns"],
    }


def summarize(args, blocks):
    shaders = []
    for index, runs in blocks.items():
        row = {"index": index, "name": runs[0]["main"]["name"]}
        for arm in ARMS:
            values = [r[arm] for r in runs]
            summary = {field: MED(v[field] for v in values)
                       for field in ("ns_output", "compile_ns", "selection_ns", "saturation_ns",
                                     "extraction_ns", "emission_ns", "image_bytes")}
            summary["limits"] = values[0]["limits"]
            summary["actual"] = values[0]["actual"]
            summary["digests"] = values[0]["sha256"]
            row[arm] = summary
        for name in runs[0]["pairs"]:
            pairs = [r["pairs"][name] for r in runs]
            row[name] = {**pairs[0], "ns_ratio": MED(p["ns_ratio"] for p in pairs),
                         "compile_ratio": MED(p["compile_ratio"] for p in pairs)}
        shaders.append(row)
    scores = {}
    for name in next(iter(blocks.values()))[0]["pairs"]:
        ratios = [s[name]["ns_ratio"] for s in shaders]
        changed = [s[name]["ns_ratio"] for s in shaders if not s[name]["same_image"]]
        identical = [s[name]["ns_ratio"] for s in shaders if s[name]["same_image"]]
        scores[name] = {
            "identity_neutral_geomean_ratio": statistics.geometric_mean(changed + [1.] * len(identical)),
            "different_image_geomean_ratio": statistics.geometric_mean(changed) if changed else None,
            "identical_image_ratio_range": [min(identical), max(identical)] if identical else None,
            "execution_geomean_ratio": statistics.geometric_mean(ratios),
            "execution_median_ratio": MED(ratios),
            "compile_geomean_ratio": statistics.geometric_mean(s[name]["compile_ratio"] for s in shaders),
            "faster_shaders": sum(r < 1 for r in ratios),
            "different_images": sum(not s[name]["same_image"] for s in shaders),
            "changed_outputs": sum(s[name]["changed_outputs"] for s in shaders),
            "total_outputs": len(shaders) * PIXELS,
            "max_abs": max(s[name]["max_abs"] for s in shaders),
            "max_scaled": max(s[name]["max_scaled"] for s in shaders),
        }
    save(args.directory / "summary.json", {"shaders": shaders, "ratios": scores})
    print(json.dumps(scores, indent=2))


def main():
    work = Path(__file__).resolve().parents[4]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=lambda s: Path(s).resolve())
    parser.add_argument("--reference", type=Path, help="load this checkpoint in the stock slot")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--samples", type=int, default=31)
    parser.add_argument("--reps", type=int, default=32)
    parser.add_argument("--main", type=Path, default=work / "joint-main-obj/release/examples/joint_eval")
    parser.add_argument("--integrated", type=Path, default=work / "obj.noindex/release/examples/joint_eval")
    args = parser.parse_args()
    require(args.rounds >= 1 and args.samples >= 1 and args.reps >= 1, "positive counts required")
    files = freeze(args)
    if args.reference is not None:
        print("stock slot uses", args.reference, files["reference.tsv"], flush=True)
    blocks = {i: [] for i in (["smoke"] if args.smoke else range(12))}
    with (args.directory / "paired.jsonl").open("x") as raw:
        for block in range(args.rounds):
            indices = list(blocks)
            offset = (5 * block) % len(indices)
            for idx in indices[offset:] + indices[:offset]:
                order = ORDERS[(block + (0 if args.smoke else idx)) % len(ORDERS)]
                current = {ARMS[i]: measure(args, ARMS[i], idx, block, pos)
                           for pos, i in enumerate(order)}
                pairs = {f"{b}_over_{a}": compare(args.directory, current[a], current[b])
                         for a, b in (("main", "stock"), ("main", "learned"), ("stock", "learned"))}
                current["pairs"] = pairs
                raw.write(json.dumps(current, allow_nan=False) + "\n")
                raw.flush()
                for name, p in pairs.items():
                    require(p["nonfinite_mismatches"] == 0, f"{idx} {name} nonfinite mismatch")
                    if name.endswith("_over_main") or args.reference is None:
                        require(max(p["cap_delta"].values()) <= 0,
                                f"{idx} {name} exceeds matched budget {p['cap_delta']}")
                for arm in ARMS:
                    if blocks[idx]:
                        for field in ("sha256", "limits", "actual", "stop", "changed"):
                            require(blocks[idx][0][arm][field] == current[arm][field],
                                    f"{idx} {arm} {field} changed across processes")
                blocks[idx].append(current)
                print(block, current["main"]["name"], *(ARMS[i] for i in order), flush=True)
    for name, expected in files.items():
        require(digest(args.directory / name) == expected, f"{name} changed during comparison")
    summarize(args, blocks)


if __name__ == "__main__":
    main()
