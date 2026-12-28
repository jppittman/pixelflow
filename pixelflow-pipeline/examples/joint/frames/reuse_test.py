"""Exercise the local cache trainer without compiler binaries or benchmark data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from overfit import capacity, cohort
from reuse import GateSearch, calibrate, benefit, grad, inputs, mask, mixed, prices, project, train, trials


class ReuseTests(unittest.TestCase):

    def test_ordered_ports_include_shared_producers(self):
        graphs = [
            dict(ops=[5, 7, 9], edges=[[1, 2], [2], []]),
            dict(ops=[5, 7, 9], edges=[[2, 1], [2], []]),
        ]
        columns, _ = project(graphs)
        self.assertEqual(mask(graphs, ((0, ), 7)), 1)
        self.assertEqual(mask(graphs, ((1, ), 7)), 2)
        self.assertEqual(mask(graphs, ((1, 0), 9)), 2)
        for support, key in columns.items():
            self.assertEqual(support, mask(graphs, key))
        with self.assertRaises(ValueError):
            project([dict(ops=[1], edges=[[-1]])])

    def test_interaction_matches_exact_pair_gain(self):
        gains = [31, -35, 26, 0, -19]
        for a in range(32):
            for b in range(32):
                self.assertEqual(grad(gains, a ^ b),
                                 grad(gains, a) + grad(gains, b) + mixed(gains, a, b))

    def test_pair_can_help_when_both_single_edits_lose(self):
        gains = [5, -20, 6]
        active, selected, steps = train([gains, gains], ['a', 'b', 'c'], {3: 'left', 6: 'right'})
        self.assertEqual(active, 5)
        self.assertEqual(selected, [3, 6])
        self.assertEqual(steps[0]['mixed'], [40, 40])

    def test_reject_a_gain_from_one_document_or_window(self):
        self.assertEqual(train([[10, 10], [10, 10]], ['a', 'a'], {3: 'both'})[0], 0)
        self.assertEqual(train([[10, 10], [-10, -10]], ['a', 'b'], {3: 'both'})[0], 0)

    def test_structure_can_win_even_when_every_static_price_loses(self):
        # Identical geometry and sizes, two profitable kernels share one key.
        def trial(time):
            return dict(grid=[8, 8],
                        sizes=[[[4, 4]], [[8, 8]]],
                        nodes=12,
                        bytes=[16, 32],
                        setup=[[1], [3]],
                        samples=[[10, 10], [time, time]],
                        tie=False)

        rows = [trial(5), trial(5), trial(30)]
        with TemporaryDirectory() as d, patch('reuse.policy',
                                              return_value={}), patch('reuse.load',
                                                                      return_value={}):
            fit = calibrate([rows, rows], ['a', 'b', 'c'], {7: None, 3: ((0, ), 1)}, 16, Path(d))
        self.assertEqual(fit['static_count'], 0)
        self.assertEqual(fit['conditioned_count'], 2)

    def test_final_profile_check_is_independent_of_gate_updates(self):
        # One training document has an unambiguous gain in the first window.
        # Only the fully relaxed fit may select it, and only on agreement.
        def trial(time):
            return dict(grid=[8, 8],
                        sizes=[[[4, 4]], [[8, 8]]],
                        nodes=12,
                        bytes=[16, 32],
                        setup=[[1], [3]],
                        samples=[[10, 10], [time, time]],
                        tie=False)

        def counts(hold_profile, second):
            search = GateSearch(updates=8, withhold_best=False, withhold_profile=hold_profile)
            with TemporaryDirectory() as d, patch('reuse.policy',
                                                  return_value={}), patch('reuse.load',
                                                                          return_value={}):
                fit = calibrate([[trial(5)], [trial(second)]], ['a'], {1: None}, 16, Path(d),
                                search)
            return fit['static_count'], fit['conditioned_count']

        self.assertEqual(counts(True, 5), (0, 0))
        self.assertEqual(counts(False, 5), (1, 1))
        self.assertEqual(counts(False, 30), (0, 0))

    def test_last_single_document_correction_is_for_fit_diagnostics_only(self):
        # A lone missed kernel cannot improve the ordinary leave-one-out score.
        windows = [[7, -1], [5, -3]]
        docs = ['a', 'b']
        columns = {1: 'first'}
        self.assertEqual(train(windows, docs, columns)[0], 0)
        active, _, log = train(windows, docs, columns, GateSearch(withhold_best=False))
        self.assertEqual(active, 1)
        self.assertEqual(log[0]['confirmed_without_top_document'], 0)
        self.assertEqual(
            train([[7, -1], [-5, -3]], docs, columns, GateSearch(withhold_best=False))[0], 0)

    def test_more_updates_can_remove_residual_without_changing_columns(self):
        gains = [9, 8, 7, 6, 5]
        columns = {1 << i: i for i in range(5)}
        args = ([gains, gains], list('abcde'), columns)
        self.assertEqual(train(*args, GateSearch(withhold_best=False))[0].bit_count(), 4)
        self.assertEqual(train(*args, GateSearch(updates=3, withhold_best=False))[0].bit_count(), 5)
        with self.assertRaises(ValueError):
            GateSearch(updates=0)

    def test_capacity_distinguishes_unreachable_labels_from_search_misses(self):
        self.assertEqual(capacity([3, 5, 6], 6), (2, True))
        self.assertEqual(capacity([3, 5, 6], 1), (2, False))
        self.assertEqual(capacity([3, 5, 6, 7], 1), (3, True))

    def test_overfit_cohort_balances_repeatable_winners(self):

        def row(t):
            return dict(setup=[[1], [1]], samples=[[10, 10], [t, t]], tie=False)

        windows = [[row(t) for t in times] for times in ([1, 3, 20, 25], [15, 3, 30, 26])]
        self.assertEqual(cohort([1, 2, 3, 4], windows, 10, 1), [2, 4])
        with self.assertRaisesRegex(ValueError, 'stable labels'):
            cohort([1, 2, 3, 4], windows, 10, 2)

    def test_price_threshold_includes_ties(self):
        rows = [
            dict(grid=[w, 4], sizes=[[[4, 4]], [[8, 4]]], nodes=3, bytes=[16, 20])
            for w in [5, 6, 7, 8]
        ]
        options = prices(rows)
        self.assertTrue(options)
        for support, (f, r, u, v) in options.items():
            actual = sum(1 << i for i, (fresh, reuse) in enumerate(map(inputs, rows))
                         if u * fresh[f] <= v * reuse[r])
            self.assertEqual(actual, support)
        self.assertEqual(inputs(rows[0])[1]['duplicated'], 12)

    def test_cost_includes_setup_and_does_not_reward_duplicate_execution(self):
        row = dict(setup=[[10], [40]], samples=[[20, 20], [10, 10]], tie=False)
        self.assertLess(benefit(row, 1), 0)
        self.assertGreater(benefit(row, 4), 0)
        row['tie'] = True
        self.assertLess(benefit(row, 1024), 0)

    def test_missing_ids_and_lost_controls_are_errors(self):
        with TemporaryDirectory() as d:
            path = Path(d) / 'data'
            path.write_text(json.dumps(dict(id=0, padded=[True, True])))
            with self.assertRaisesRegex(ValueError, 'incomplete window'):
                trials(path, [0, 1])
            with self.assertRaisesRegex(ValueError, 'lost price control'):
                trials(path, [0])


if __name__ == '__main__':
    unittest.main()
