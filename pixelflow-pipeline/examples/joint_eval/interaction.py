"""Diagnostic only. Hold three rows at both prices in every combination."""
from pathlib import Path
from hashlib import sha256
import json
import statistics
import sys
import subprocess


def measure(base, comparison, out, index, rows):
    if len(set(rows)) != 3:
        raise ValueError("need three distinct rows")
    learned = (comparison / "prices.tsv").read_text().splitlines()
    stock = base.read_text().splitlines()
    target = json.loads((comparison / "summary.json").read_text())["shaders"][index]
    pair = list(zip(stock, learned, strict=True))
    for row in rows:
        if not any(a.startswith(row+"\t") and a != b for a, b in pair):
            raise ValueError(row)
    if any(a.rsplit("\t", 1)[0] != b.rsplit("\t", 1)[0] for a, b in pair):
        raise ValueError("misaligned labels")
    out.mkdir()
    observations = [[] for _ in range(8)]
    for m in range(8):
        selected = {r for j, r in enumerate(rows) if m & (1 << j)}
        (out / f"{m}.tsv").write_text("".join(
            (b if a.split("\t")[0] in selected else a)+"\n" for a,b in pair))
    # Rotate all variants through every position, reversing on alternate blocks.
    for block in range(8):
        for position in range(8):
            m = (block + (position if block % 2 == 0 else -position)) % 8
            folder = out / f"{block}-{m}"
            run = json.loads(subprocess.check_output([str(comparison / "stock"), "learned",
                str(index), "31", "32", str(folder), str(out / f"{m}.tsv")], text=True))
            for key in ("source", "uniforms", "output", "image", "term"):
                digest = sha256((folder / key).read_bytes()).hexdigest()
                if key in ("source", "uniforms") and digest != target["main"]["digests"][key]:
                    raise ValueError("changed input")
                run[key] = digest
            run["position"] = position
            run["ns"] = statistics.median(run["samples_ns"])/(32*4096)
            (folder / "run.json").write_text(json.dumps(run, indent=2))
            observations[m].append(run)
    result = []
    for m, data in enumerate(observations):
        if sorted(r["position"] for r in data) != list(range(8)):
            raise ValueError("unbalanced orders")
        for k in ("term", "image", "output", "limits"):
            if any(r[k] != data[0][k] for r in data):
                raise ValueError(f"unstable {k}")
        stats = data[0]
        enabled = [r for j,r in enumerate(rows) if m & (1 << j)]
        result.append(dict(mask=m, enabled=enabled, name=stats["name"], image=stats["image"],
                           term=stats["term"], output=stats["output"], slots=stats["spill_count"],
                           ns=statistics.median(r["ns"] for r in data)))
        print(m, enabled, result[-1]["ns"], stats["spill_count"], stats["image"][:12])
    (out / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    measure(*[Path(s).resolve() for s in sys.argv[1:4]], int(sys.argv[4]), sys.argv[5:])
