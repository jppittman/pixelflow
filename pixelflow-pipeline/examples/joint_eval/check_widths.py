"""Identify the schedules by matching emitted code to forced legal widths."""
import json
from pathlib import Path
import subprocess
import sys

from compare import digest, require, save


def probe(benchmark, ablation, out):
    out.mkdir()
    rows = {1: "interleave.single", 2: "interleave.pair", 4: "interleave.quad"}
    base = (ablation / "0.tsv").read_text()
    policy = json.loads(base) if base.lstrip().startswith("{") else None
    results = {}
    for i, shader in enumerate(json.loads((benchmark / "summary.json").read_text())["shaders"]):
        forced = {}
        if policy is not None:
            # Materialize this shader's actual prices before changing any widths.
            first = json.loads((ablation / f"{i}-0-0/run.json").read_text())
            enabled = set(first["choices"])
            require(not (policy["live_keys"] and enabled & {"exploration.rule", "exploration.binding"}),
                    "a fixed table cannot reproduce live callbacks")
            stock = ["matrix_row\tcolumn\tweight"]
            stock.extend(f"{r}\t{c}\t{b if r in enabled else a}" for r,c,a,b in policy["values"])
            expected = first["hashes"]
        else:
            stock = base.splitlines()
            expected = shader["stock"]["digests"]
        for width in rows:
            table = out / (f"{i}-{width}.tsv" if policy is not None else f"{width}.tsv")
            if policy is not None or i == 0:
                with table.open("x") as f:
                    for line in stock:
                        row, col, price = line.split("\t")
                        if row in rows.values():
                            price = str(int(col == "fixed" and row != rows[width]))
                        print(row, col, price, file=f, sep="\t")
            folder = out / f"{i}-{width}"
            log = json.loads(subprocess.check_output(
                [str(benchmark / "stock"), "learned", str(i), "1", "1",
                 str(folder), str(table)], text=True))
            require(log["stop"] != "Timeout", "width probe timed out")
            for k in ("source", "uniforms", "term"):
                require(digest(folder / k) == expected[k], f"changed {k}")
            forced[width] = digest(folder / "image")
        found = []
        for mask in range(4):
            image = digest(ablation / f"{i}-0-{mask}" / "image")
            compatible = [w for w in rows if forced[w] == image]
            require(compatible, f"no forced width reproduces {i} mask {mask}")
            found.append(compatible)
        print(shader["name"], found)
        results[shader["name"]] = found
    save(out / "matches.json", results)


if __name__ == "__main__":
    probe(*(Path(s).resolve() for s in sys.argv[1:]))
