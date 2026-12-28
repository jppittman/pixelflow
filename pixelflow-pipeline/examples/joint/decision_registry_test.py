"""Run with python3 -B pixelflow-pipeline/examples/joint/decision_registry_test.py."""
import itertools
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import decision_registry as registry


class DecisionRegistryTest(unittest.TestCase):
    def test_compiler_revisions_are_strict_extensions(self):
        versions = registry.schemas()
        for schema in versions:
            self.assertEqual(registry.schema_for_keys(schema.keys), schema)
            self.assertEqual(schema.budget | schema.free, schema.rows)
            self.assertFalse(schema.budget & schema.free)
            self.assertTrue(schema.accepts_width(len(versions[-1].keys)))
            self.assertEqual(list(schema.indices), sorted(schema.rows))
        for old, new in zip(versions, versions[1:]):
            self.assertLess(old.rows, new.rows)
            self.assertLess(old.keys, new.keys)
            self.assertFalse(new.accepts_width(len(old.keys)))

    def test_new_rows_and_caps_flow_to_all_consumers(self):
        # Insert a row before an existing one in lexical order.
        text = ("since\tmatrix_row\tcolumn\tbudget\n"
                "1\told\tprice\tfalse\n"
                "2\tadded\tone\tfalse\n"
                "2\tadded\ttwo\tfalse\n"
                "2\tcap\tlimit\ttrue\n")
        old, new = registry.parse_registry(text)
        with patch.object(registry, "schemas", return_value=(old, new)):
            self.assertEqual(registry.schema_for_rows(["old"]).indices, {"old": 0})
            self.assertEqual(new.indices, {"added": 0, "cap": 1, "old": 2})
            self.assertEqual(list(itertools.combinations(sorted(new.free), 2)), [("added", "old")])
            with self.assertRaises(ValueError):
                registry.schema_for_keys(new.keys - {("added", "two")})
            with self.assertRaises(ValueError):
                registry.schema_for_keys((new.keys - {("added", "two")}) | {("added", "wrong")})
            with self.assertRaises(ValueError):
                registry.parse_registry(text + "2\tadded\tother\ttrue\n")

    def test_dense_prices_and_ordered_policy(self):
        s = registry.schemas()[-1]
        values = [[r, c, 0, 1] for r, c in sorted(s.keys)]
        policy = dict(version=s.version, columns=dict.fromkeys(s.rows), values=values)
        self.assertEqual(registry.policy_schema(policy), s)
        with self.assertRaises(ValueError):
            registry.policy_schema(dict(policy, version=0))
        with self.assertRaises(ValueError):
            registry.policy_schema(dict(policy, values=values[::-1]))
        header = "matrix_row\tcolumn\tweight\n"
        lines = [f"{r}\t{c}\t1\n" for r, c in sorted(s.keys)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.tsv"
            path.write_text(header + "".join(lines))
            self.assertEqual(registry.prices(path).keys(), s.keys)
            for damaged in (lines + lines[:1], lines[:-1]+["bad\tprice\t1\n"],
                            [lines[0].replace("\t1\n", "\t-1\n")] + lines[1:]):
                path.write_text(header + "".join(damaged))
                with self.assertRaises(ValueError):
                    registry.prices(path)


if __name__ == "__main__":
    unittest.main()
