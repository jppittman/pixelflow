#!/usr/bin/env python3
"""Fixtures for check_platform_seams.py: what a seam is, and what a platform cfg is."""
import unittest

import check_platform_seams as check


def cfgs(source):
    return [line for _, line in check.platform_cfgs(source)]


class Seams(unittest.TestCase):
    def test_a_seam_is_one_file_or_everything_under_a_directory(self):
        for path in (
            "pixelflow-codegen/src/mod.rs",
            "pixelflow-core/src/lattice/mod.rs",
            "pixelflow-core/src/lattice/backend/metal.rs",
            "pixelflow-runtime/src/platform/web/mod.rs",
            "pixelflow-runtime/src/engine_troupe/launch/mod.rs",
        ):
            self.assertTrue(check.in_seam(path), path)

    def test_a_neighbor_of_a_seam_is_not_one(self):
        for path in (
            "pixelflow-codegen/src/mod.rs.bak",
            "pixelflow-codegen/src/isa/mod.rs",
            "pixelflow-core/src/lattice.rs",
            "pixelflow-runtime/src/platform.rs",
            "pixelflow-graphics/src/render/scene.rs",
        ):
            self.assertFalse(check.in_seam(path), path)


class PlatformCfgs(unittest.TestCase):
    def test_every_shape_counts(self):
        for line in (
            '#[cfg(target_os = "macos")]',
            '#![cfg(target_arch = "wasm32")]',
            '#[cfg(all(feature = "metal", target_os = "macos"))] mod metal;',
            '#[cfg_attr(target_os = "wasi", allow(dead_code))]',
            'if cfg!(target_arch = "aarch64") { 1 } else { 2 }',
            '#[cfg_attr(test, cfg(target_os = "macos"))]',
            "#[cfg(unix)]",
            "#[cfg(wasi)]",
        ):
            self.assertEqual(cfgs(line), [line], line)

    def test_a_predicate_spread_over_lines_is_reported_where_it_starts(self):
        source = '#[cfg(any(\n    feature = "x",\n    target_os = "linux",\n))]\nfn f() {}'
        self.assertEqual(cfgs(source), ["#[cfg(any("])

    def test_the_opt_out_comment_of_the_shape_check_does_not_apply(self):
        line = '#[cfg(target_os = "macos")] // cfg-encapsulation: reviewed'
        self.assertEqual(cfgs(line), [line])

    def test_a_cfg_that_names_no_platform_is_not_one(self):
        for line in (
            "#[cfg(test)]",
            '#[cfg(feature = "wasm32")]',
            "#[cfg(use_cocoa_display)]",
            'let s = "#[cfg(target_os)]";',
            '// #[cfg(target_os = "macos")]',
            "fn target_os() {}",
        ):
            self.assertEqual(cfgs(line), [], line)


if __name__ == "__main__":
    unittest.main()
