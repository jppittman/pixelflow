#!/usr/bin/env python3
"""Unit tests for scripts/check_pixelflow_exports.py."""
import unittest

import check_pixelflow_exports as checker


class TestCheckPixelflowExports(unittest.TestCase):
    def test_ignores_pub_crate_and_private(self):
        src = """
        pub(crate) mod codegen;
        pub(super) mod helper;
        pub(in crate::ir) struct Internal;
        mod private_mod;
        struct PrivateStruct;
        pub use ir::Kernel;
        """
        self.assertEqual(checker.extract_top_level_pub_exports(src), ["Kernel"])

    def test_extracts_nested_use_trees_and_aliases(self):
        src = """
        pub use ir::contraction::{self, Algebra, inner_product as dot};
        pub use ir::{
            Bits,
            nested::{Foo, Bar as Baz, Ignored as _},
        };
        pub mod lattice;
        #[doc(hidden)]
        pub mod __private {
            pub use crate::ir::HiddenInner;
        }
        """
        self.assertEqual(
            checker.extract_top_level_pub_exports(src),
            ["contraction", "Algebra", "dot", "Bits", "Foo", "Baz", "lattice", "__private"],
        )

    def test_ignores_comments_strings_and_cfg_attributes(self):
        src = """
        // pub use fake::LineComment;
        /* pub use fake::BlockComment; /* nested pub struct Nope; */ */
        const S: &str = "pub struct InString;";
        #[cfg(all(feature = "metal", target_os = "macos"))]
        pub use backend::Metal;
        """
        self.assertEqual(checker.extract_top_level_pub_exports(src), ["Metal"])

    def test_expands_registered_glob_and_rejects_other_globs(self):
        lib = """
        pub use ir::Kernel;
        pub use lattice::exports::*;
        """
        lattice_mod = """
        #[doc(hidden)]
        pub mod exports {
            #[cfg(target_os = "macos")]
            pub use super::Metal;
            pub use super::native_exports::*;
            pub use super::uniform::UniformBlock;
        }
        """
        native = "pub use super::manifold::Manifold;"
        exports, globs = checker.collect_file_exports(
            "pixelflow/src/lib.rs",
            lib,
            {"lattice::exports::*": lambda: checker.expand_lattice_exports(lattice_mod, native)},
        )
        self.assertEqual(globs, [])
        self.assertEqual(exports, ["Kernel", "Manifold", "Metal", "UniformBlock"])

    def test_rejects_unexpected_glob(self):
        lib = "pub use ir::*;"
        exports, globs = checker.collect_file_exports("pixelflow/src/lib.rs", lib, {})
        self.assertEqual(exports, [])
        self.assertEqual(globs, ["ir::*"])

    def test_extracts_pub_items_of_all_kinds(self):
        src = """
        pub struct Alpha;
        pub enum Beta { A }
        pub trait Gamma {}
        pub type Delta = u32;
        pub fn epsilon() {}
        pub const ZETA: u32 = 1;
        pub static ETA: u32 = 2;
        """
        self.assertEqual(
            checker.extract_top_level_pub_exports(src),
            ["Alpha", "Beta", "Gamma", "Delta", "epsilon", "ZETA", "ETA"],
        )


if __name__ == "__main__":
    unittest.main()
