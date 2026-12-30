#!/usr/bin/env python3
"""Fixtures for check_signatures.py: what each rule catches, and what it leaves."""
import unittest

import check_signatures as check


def rules(source, path="crate/src/lib.rs"):
    return [(name, rule) for _, name, rule in check.violations(path, source)]


class Signatures(unittest.TestCase):
    def test_four_arguments_fail_and_three_do_not(self):
        self.assertEqual(rules("fn f(a: A, b: B, c: C) {}"), [])
        self.assertEqual(rules("fn f(a: A, b: B, c: C, d: D) {}"), [("f", "arguments")])

    def test_self_is_free_however_it_is_written(self):
        for receiver in ("self", "&self", "&mut self", "&'a mut self", "mut self", "self: Arc<Self>"):
            self.assertEqual(rules(f"fn f({receiver}, a: A, b: B, c: C) {{}}"), [], receiver)

    def test_a_tuple_pattern_counts_its_parts(self):
        self.assertEqual(rules("fn f(a: A, (b, c): (B, C), d: D) {}"), [("f", "arguments")])
        self.assertEqual(rules("fn f((a, b): (A, B), c: C) {}"), [])
        self.assertEqual(rules("fn f(&mut self, (): ()) {}"), [])

    def test_like_parameters(self):
        self.assertEqual(rules("fn f(x: f32, y: f32) {}"), [])
        self.assertEqual(rules("fn f(x: f32, y: f32, z: f32) {}"), [("f", "like")])
        self.assertEqual(rules("fn f(x: f32, y: u8, z: f32) {}"), [])
        self.assertEqual(rules("fn f(a: &'a str, b: &str, c: &'b str) {}"), [("f", "like")])

    def test_commas_and_arrows_inside_types_do_not_split(self):
        self.assertEqual(rules("fn f<F: Fn(A, B) -> C>(m: Map<K, V>, g: impl Fn(A, B) -> C) {}"), [])

    def test_comments_and_literals_are_not_code(self):
        self.assertEqual(rules("// fn f(a: A, b: B, c: C, d: D)"), [])
        self.assertEqual(rules('const S: &str = r#"fn f(a: A, b: B, c: C, d: D)"#;'), [])

    def test_tests_and_foreign_signatures_are_skipped(self):
        wide = "fn f(a: A, b: B, c: C, d: D) {}"
        self.assertEqual(rules("#[cfg(test)]\nmod t { " + wide + " }"), [])
        self.assertEqual(rules('extern "C" ' + wide), [])
        declared = 'unsafe extern "C" { fn f(a: A, b: B, c: C, d: D); }'
        self.assertEqual(rules(declared), [])
        self.assertEqual(rules(declared + "\n" + wide), [("f", "arguments")])
        for path in ("crate/tests/t.rs", "crate/benches/b.rs", "crate/src/x/tests.rs"):
            self.assertEqual(rules(wide, path), [], path)

    def test_code_after_a_test_module_is_read(self):
        source = "#[cfg(test)]\nmod t { fn g() {} }\nfn f(a: A, b: B, c: C, d: D) {}"
        self.assertEqual(rules(source), [("f", "arguments")])

    def test_ignored_doctests_fail_everywhere(self):
        for fence in ("/// ```ignore", "//! ```rust,ignore", "    /// ```ignore"):
            self.assertEqual(rules(fence, "crate/tests/t.rs"), [("-", "doctest")], fence)
        for fence in ("/// ```", "/// ```text", "/// ```no_run", "/// ```should_panic"):
            self.assertEqual(rules(fence), [], fence)


class Baseline(unittest.TestCase):
    def test_a_second_overload_of_a_listed_name_is_new(self):
        listed = check.read_baseline("# note\na.rs f like\n")
        now = check.Counter({"a.rs f like": 2})
        self.assertEqual(now - listed, check.Counter({"a.rs f like": 1}))


if __name__ == "__main__":
    unittest.main()
