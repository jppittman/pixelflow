"""Overfit a NEON schedule evaluator on real JIT timings. From workspace root:
python3 scripts/learn_schedule.py /tmp/pf-schedules
Use a new output directory. No third-party Python packages required.
"""
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

WIDTHS = (4, 8, 16)


def build(folder):
    for width in WIDTHS:
        result = subprocess.check_output([
            "cargo", "test", "--release", "-p", "pixelflow-graphics", "--lib",
            "--features", "pixelflow-codegen/schedule-experiment", "--no-run",
            "--message-format=json-render-diagnostics",
        ], env=dict(os.environ, PF_EXPERIMENT_PIXELS=str(width)), text=True)
        binary, = [r["executable"] for r in map(json.loads, result.splitlines())
                   if r.get("executable")]
        shutil.copy(binary, folder / f"v{width}")


def measure(folder, phase, checks):
    samples = {}
    for i in range(3):
        order = WIDTHS[i:] + WIDTHS[:i]
        for width in (order if phase == "train" else reversed(order)):
            images = folder / f"images{width}"
            images.mkdir(exist_ok=True)
            run = subprocess.run([folder / f"v{width}", "column_schedules", "--ignored",
                                  "--nocapture"], text=True, capture_output=True,
                                 env=dict(os.environ, PF_SCHEDULE_IMAGES=str(images)))
            if run.returncode or "1 passed" not in run.stdout:
                raise RuntimeError(run.stdout + run.stderr)
            rows = re.findall(r"^(\w+) (\d+) ([0-9a-f]+) (\d+)$", run.stderr, re.M)
            if len(rows) != 22 or len({r[0] for r in rows}) != 22:
                raise ValueError(run.stderr)
            for name, ns, checksum, size in rows:
                if checks.setdefault(name, checksum) != checksum:
                    raise ValueError(f"{name}: output mismatch at {width}")
                image = images / f"{name}.bin"
                if image.stat().st_size != int(size):
                    raise ValueError(f"{name}: inconsistent JIT size")
                samples.setdefault(name, {}).setdefault(width, []).append(int(ns))
            print(phase, i, width, flush=True)
    if samples.keys() != checks.keys() or any(
        len(v.get(w, [])) != 3 for v in samples.values() for w in WIDTHS
    ):
        raise ValueError("incomplete benchmark matrix")
    dump(folder, phase, samples)
    return {n: [statistics.median(v[w]) for w in WIDTHS] for n, v in samples.items()}


def dump(folder, name, value):
    (folder / (name + ".json")).write_text(json.dumps(value, indent=2, allow_nan=False))


def features(image):
    """Count operations inside the innermost backedge, excluding constants."""
    with tempfile.TemporaryDirectory() as tmp:
        obj = Path(tmp) / "worker.o"
        shutil.copyfile(image, Path(tmp) / "worker.bin")
        subprocess.run(["clang", "-arch", "arm64", "-x", "assembler", "-c", "-", "-o", obj],
                       input='.text\n_worker:\n.incbin "worker.bin"\n',
                       cwd=tmp, text=True, check=True)
        asm = subprocess.check_output(["xcrun", "llvm-objdump", "-d", "--no-show-raw-insn", obj],
                                      text=True)
    ops = []
    for addr, op, args in re.findall(r"^\s*([\da-f]+):[ \t]+(\S+)[ \t]*(.*)$", asm, re.M):
        at = int(addr, 16)
        ops.append((at, op, args))
        if op == "b" and int(args.split()[0], 16) < at:
            start = int(args.split()[0], 16)
            body = [(op, args) for pc, op, args in ops if pc >= start]
            counts = [len(body), sum("[sp" in a for _, a in body)]
            counts.extend(sum(op.startswith(prefix) for op, _ in body)
                          for prefix in ["fdiv", "fsqrt", "fmul", "fml", "fadd", "ld", "st", "b"])
            return list(map(math.log1p, counts))
    raise ValueError(f"missing column loop in {image}")


def similarity(x, y):
    return math.exp(-0.5 * math.dist(x, y)**2)


def fit(xs, times, names):
    """Gaussian kernel ridge regression on log time relative to eight pixels."""
    centers = [xs[n] for n in names]
    system = []
    for i, n in enumerate(names):
        row = [similarity(xs[n], x) for x in centers]
        row[i] += 0.001
        system.append(row + [math.log(t / times[n][1]) for t in times[n]])
    # Small positive definite system with three right-hand sides.
    for i, row in enumerate(system):
        if row[i] <= 0:
            raise ArithmeticError("nonpositive pivot")
        system[i] = [v / row[i] for v in row]
        for j, other in enumerate(system):
            if j != i:
                system[j] = [v - other[i] * u for v, u in zip(other, system[i], strict=True)]
    return {"centers": centers, "weights": [row[-3:] for row in system]}


def predict(model, x):
    weights = model["weights"]
    activations = [similarity(x, c) for c in model["centers"]]
    return [math.exp(sum(a * w[i] for a, w in zip(activations, weights, strict=True)))
            for i in range(3)]


def family(name):
    return "scene" if name in ("floor", "chrome") else re.sub(r"\d+$", "", name)


def train(folder, times):
    xs = {n: features(folder / "images8" / (n + ".bin")) for n in times}
    for n in times:
        images = {(folder / f"images{w}" / f"{n}.bin").read_bytes() for w in WIDTHS}
        if len(images) != len(WIDTHS):
            raise ValueError(f"{n}: expected three distinct schedules")
    dump(folder, "features", xs)
    dump(folder, "model", fit(xs, times, list(xs)))
    model = json.loads((folder / "model.json").read_text())
    predictions = {}
    for n, x in xs.items():
        other = [k for k in xs if family(k) != family(n)]
        predictions[n] = [predict(model, x), predict(fit(xs, times, other), x)]
    dump(folder, "predictions", predictions)
    return predictions


def pick(ratios):
    return ratios.index(min(ratios))


def report(folder, test, predictions):
    lines = ["Kernel           4 ms     8 ms    16 ms    fit  held-out  fastest"]
    totals = {key: [] for key in ("4", "8", "16", "fit", "held-out", "oracle")}
    for name, times in test.items():
        choices = [0, 1, 2, *map(pick, predictions[name]), pick(times)]
        for key, i in zip(totals, choices, strict=True):
            totals[key].append(times[i] / times[1])
        lines.append(f"{name:14}" + "".join(f"{t/1e6:8.3f}" for t in times)
                     + "".join(f"{WIDTHS[i]:9}" for i in choices[3:]))
    lines.append("Geometric mean of fresh time / default time (lower is better)")
    for key, ratios in totals.items():
        lines.append(f"{key:10} {statistics.geometric_mean(ratios):.5f}")
    summary = "\n".join(lines)
    print(summary)
    (folder / "report.txt").write_text(summary + "\n")


if __name__ == "__main__":
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("Requires Apple Silicon and Xcode command-line tools")
    if len(sys.argv) not in (2, 3):
        raise SystemExit("Usage: learn_schedule.py OUTPUT_DIR [EIGHT_PIXEL_JIT_IMAGE]")
    folder = Path(sys.argv[1]).resolve()
    if len(sys.argv) == 3:
        saved = json.loads((folder / "model.json").read_text())
        scores = predict(saved, features(Path(sys.argv[2]).resolve()))
        print(dict(zip(WIDTHS, scores, strict=True)), "pick", WIDTHS[pick(scores)])
    else:
        folder.mkdir(parents=True)
        build(folder)
        checks = {}
        predictions = train(folder, measure(folder, "train", checks))
        dump(folder, "checks", checks)
        report(folder, measure(folder, "test", checks), predictions)
