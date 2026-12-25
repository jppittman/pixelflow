"""Split a fixed candidate into the budget rows and their complement."""
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "joint"))
from decision_registry import prices, schema_for_keys


def split(root, candidate, dest):
    base, learned = prices(root), prices(candidate)
    if list(base) != list(learned):
        raise ValueError("misaligned labels")
    schema = schema_for_keys(base)
    for chosen, label in [(schema.budget, "budget"), (schema.free, "fixed")]:
        with (dest / f"{label}.tsv").open("x") as out:
            print("matrix_row\tcolumn\tweight", file=out)
            for key in base:
                price = learned[key] if key[0] in chosen else base[key]
                print(*key, price, sep="\t", file=out)


if __name__ == "__main__":
    split(*map(Path, sys.argv[1:]))
