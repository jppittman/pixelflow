"""Check the factorization at the comparator and batch boundaries."""
import unittest
from itertools import product
from random import Random

import boolean_moons as bm


class BooleanMoonsTests(unittest.TestCase):
    def test_comparator_ports(self):
        # Exercise all four ways a single shared input can touch a pair
        # of score bits. No model or parameter list is involved.
        for a, b, bit, u, v in product(range(16), range(16), range(4), range(2), range(2)):
            changed = (a ^ (u << bit)) >= (b ^ (v << bit))
            expected = (a >= b) ^ changed
            actual = dict(bm.backward(a, b, u, v, 4)).get(bit, 0)
            self.assertEqual(actual, expected, (a, b, bit, u, v))

    def test_shared_bit_is_the_only_correction(self):
        # Keys 101 and 110. Either exclusive column makes a tie.
        self.assertEqual(list(bm.backward(1, 0, 5, 6, 1)), [(0, 4)])

    def test_bit_sliced_votes(self):
        rng = Random(93)
        for _ in range(100):
            votes = [(rng.randint(-200, 200), rng.randrange(1, 1024)) for _ in range(40)]
            counts = {}
            for weight, mask in votes:
                for bit in range(mask.bit_length()):
                    if mask & (1 << bit):
                        counts[bit] = counts.get(bit, 0) + weight
            winner = max(counts, key=lambda i: (counts[i], -i))
            self.assertEqual(bm.peak(votes), 1 << winner)
        self.assertEqual(bm.peak([(7, 6), (-7, 6)]), 2)
        with self.assertRaises(ValueError):
            bm.peak([])

    def test_gain_and_splits(self):
        for split in ("points", "cells"):
            trace, train, test = bm.experiment(23, split)
            self.assertFalse({p[:2] for p in train} & {p[:2] for p in test})
            if split == "cells":
                self.assertFalse({bm.cell(*p[:2]) for p in train}
                                 & {bm.cell(*p[:2]) for p in test})
            self.assertIn("mistake", {m.source for _, _, m in trace if m})
            self.assertTrue(any(m and m.bit == 1 for _, _, m in trace))
            for (model, loss, move), (after, new_loss, _) in zip(trace, trace[1:]):
                self.assertEqual(loss - new_loss, move.gain)
                self.assertGreater(move.gain, 0)
                i, j = move.bit, move.row
                self.assertEqual(model[i][j] ^ after[i][j], 1 << move.column)
            final, loss, stop = trace[-1]
            self.assertIsNone(stop)
            # Check the selected model independently with scalar dot products
            # over active inputs only, without perturbing any weights.
            def scalar(q, key):
                code = 0
                for plane in reversed(final):
                    value = sum((row & key).bit_count() for i, row in enumerate(plane)
                                if (q >> i) & 1)
                    code = 2 * code + value % 2
                return code

            errors = 0
            for x, y, label in train:
                q, u, v = bm.encode(x, y)
                a, b = scalar(q, u), scalar(q, v)
                errors += (a <= b) if label else (a >= b)
            self.assertEqual(loss, errors)


if __name__ == "__main__":
    unittest.main()
