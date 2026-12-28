"""Replay single-row removals after evaluation. No timing used for selection."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def check(ok, message):
    if not ok:
        raise ValueError(message)


def run(base, candidate, output):
    frozen = json.loads((candidate / "summary.json").read_text())["shaders"]
    stock = base.read_text().splitlines()
    prices = (candidate / "prices.tsv").read_text().splitlines()
    aligned = list(zip(stock, prices, strict=True))
    check(all(a.rsplit("\t", 1)[0] == b.rsplit("\t", 1)[0] for a, b in aligned), "misaligned rows")
    rows = sorted({x.split("\t")[0] for x, y in aligned if x != y})
    with tempfile.TemporaryDirectory() as scratch, output.open("x") as f:
        print("row", "shader", "term_changed", "image_changed", "matches_stock_term",
              "matches_stock_image", "frame_bytes", "spill_slots", sep="\t", file=f)
        for i, r in enumerate(frozen):
            for row in rows:
                root = Path(scratch) / f"{i}-{row}"
                trial = root.with_suffix(".tsv")
                trial.write_text("".join((x if x.startswith(row+"\t") else y)+"\n" for x,y in aligned))
                stats = json.loads(subprocess.check_output([str(candidate / "stock"),
                    "learned", str(i), "1", "1", str(root), str(trial)], text=True))
                digests = {field: hashlib.sha256((root / field).read_bytes()).hexdigest()
                           for field in ("source", "uniforms", "term", "image")}
                check(stats["name"] == r["name"], "wrong fixture")
                for key in ("source", "uniforms"):
                    check(digests[key] == r["learned"]["digests"][key], f"changed input {key}")
                differs = lambda key: int(digests[key] != r["learned"]["digests"][key])
                stock_match = lambda key: int(digests[key] == r["stock"]["digests"][key])
                print(row, r["name"], differs("term"), differs("image"),
                      stock_match("term"), stock_match("image"), stats["frame_bytes"],
                      stats["spill_count"], sep="\t", file=f)


if __name__ == "__main__":
    run(*map(lambda s: Path(s).resolve(), sys.argv[1:]))
