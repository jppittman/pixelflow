"""Read the compiler's registry once. PF_DECISION_SCHEMA pins an offline export."""
from dataclasses import dataclass
from functools import cache
import os
from pathlib import Path
import subprocess


@dataclass(frozen=True)
class Schema:
    version: int
    keys: frozenset
    rows: frozenset
    budget: frozenset

    @property
    def free(self):
        return self.rows - self.budget

    @property
    def indices(self):
        return {r: i for i, r in enumerate(sorted(self.rows))}

    def accepts_width(self, width):
        # A legacy checkpoint may run on a newer worker with defaulted rows.
        return any(s.version >= self.version and len(s.keys) == width for s in schemas())


def parse_registry(text):
    header, *lines = text.splitlines()
    if header != "since\tmatrix_row\tcolumn\tbudget" or not lines:
        raise ValueError("invalid decision registry")
    keys, meta = set(), {}
    for line in lines:
        since, row, column, role = line.split("\t")
        if not row or not column or (row, column) in keys or role not in ("true", "false"):
            raise ValueError(f"invalid or duplicate registry entry {line!r}")
        entry = (int(since), role == "true")
        if entry[0] <= 0 or meta.setdefault(row, entry) != entry:
            raise ValueError(f"inconsistent metadata for {row}")
        keys.add((row, column))
    result = []
    for version in sorted({v for v, _ in meta.values()}):
        rows = frozenset(r for r, (v, _) in meta.items() if v <= version)
        result.append(Schema(version, frozenset(k for k in keys if k[0] in rows),
                             rows, frozenset(r for r in rows if meta[r][1])))
    return tuple(result)


@cache
def schemas():
    if "PF_DECISION_SCHEMA" in os.environ:
        text = Path(os.environ["PF_DECISION_SCHEMA"]).read_text()
    else:
        text = subprocess.check_output(
            ["cargo", "run", "--quiet", "--release", "--locked", "-p",
             "pixelflow-search", "--example", "decision_schema"],
            cwd=Path(__file__).resolve().parents[3], text=True)
    return parse_registry(text)


def schema_for_rows(rows):
    names = set(rows)
    for s in schemas():
        if s.rows == names:
            return s
    raise ValueError("incomplete or unknown decision rows")


def schema_for_setup(setup):
    s = schema_for_rows(setup["eligible"])
    train, valid = setup["training"], setup["validation"]
    if not train or not valid or len(set(train + valid)) != len(train) + len(valid):
        raise ValueError("missing or overlapping training and validation cases")
    if ("band/lanterns" in train) != ("bands.cover" in s.rows):
        raise ValueError("wrong band training case for checkpoint")
    return s


def schema_for_keys(keys):
    keys = set(keys)
    s = schema_for_rows(r for r, _ in keys)
    if keys != s.keys:
        raise ValueError(f"missing {s.keys - keys}, unknown {keys - s.keys}")
    return s


def policy_schema(policy):
    s = schema_for_rows(policy["columns"])
    if policy["version"] != s.version or [(r, c) for r, c, _, _ in policy["values"]] != sorted(s.keys):
        raise ValueError("checkpoint version or ordered decision labels disagree with compiler")
    return s


def prices(path):
    header, *lines = path.read_text().splitlines()
    if header != "matrix_row\tcolumn\tweight":
        raise ValueError(f"invalid price header in {path}")
    result = {}
    for line in lines:
        row, col, raw = line.split("\t")
        if (row, col) in result or not (raw.isascii() and raw.isdecimal() and int(raw) < 2**32):
            raise ValueError(f"invalid or duplicate price in {path}: {line!r}")
        result[row, col] = int(raw)
    schema_for_keys(result)
    return result
