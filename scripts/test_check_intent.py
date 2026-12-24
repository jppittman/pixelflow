"""Exercise the real intent checker in small, isolated Git working trees."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CHECK = Path(__file__).resolve().with_name("check_intent.py")
CRATE = "app/intent.md"
MODULE = "app/tests/common/intent.md"
NOTE = """# Example

**Is.** A test fixture.

## Owns
## Never
## Contract
## Enforced by
## Behind
## Decided in
"""
INDEX = """# Map
[Crate](../app/intent.md) [Test support](../app/tests/common/intent.md)
[Paths](COMPILER_PATHS.md#compiled-rows)
"""
CHILD = """[Code](mod.rs#L1-L2) [Parent](../../intent.md) [Map](../../../docs/MODULES.md#map)
"""


class IntentTests(unittest.TestCase):
    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # The staged hook exports GIT_DIR and GIT_WORK_TREE for its snapshot.
        # Inheriting those here would reinitialize the caller's repository.
        local = subprocess.check_output(["git", "rev-parse", "--local-env-vars"], text=True).splitlines()
        self.env = {name: value for name, value in os.environ.items() if name not in local}
        subprocess.run(["git", "init", "-q"], cwd=self.root, env=self.env, check=True)
        top = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"], cwd=self.root, env=self.env, text=True
        )
        self.assertEqual(Path(top.strip()).resolve(), self.root.resolve())
        self.write("Cargo.toml", '[workspace]\nmembers = ["app"]\n')
        self.write("app/Cargo.toml", '[package]\nname = "app"\n')
        self.write("app/src/lib.rs", "pub fn run() {}\n")
        self.write("app/tests/common/mod.rs", "// Support.\npub fn fixture() {}\n")
        self.write("docs/MODULES.md", INDEX)
        self.write("docs/COMPILER_PATHS.md", "# Compiled `rows`\n[Map](MODULES.md)\n")
        self.write(CRATE, NOTE + "[Map](../docs/MODULES.md) [Source](src/lib.rs)\n")
        self.write(MODULE, NOTE + CHILD)
        self.write(".gitignore", "target/\n")
        subprocess.run(["git", "add", "."], cwd=self.root, env=self.env, check=True)

    def check(self, *expected_errors):
        result = subprocess.run(
            [sys.executable, "-B", str(CHECK)], cwd=self.root, env=self.env, text=True, capture_output=True
        )
        self.assertEqual(result.returncode, int(bool(expected_errors)), result.stdout + result.stderr)
        for message in expected_errors:
            self.assertIn(message, result.stderr)

    def test_healthy_graph_ignores_build_output_external_links_and_code_examples(self):
        self.write("target/generated/mod.rs", "")
        self.write(MODULE, NOTE + CHILD + "[External](https://example.com/#anything)\n"
                   "`[Inline](absent.rs)`\n```\n[Example](absent.rs)\n```\n")
        self.check()

    def test_crate_tracked_test_and_untracked_example_all_need_notes(self):
        (self.root / CRATE).unlink()
        (self.root / MODULE).unlink()
        self.write("app/examples/demo/mod.rs", "")
        self.check(f"{CRATE}: missing", f"{MODULE}: missing", "app/examples/demo/intent.md: missing")

    def test_each_direction_and_own_source_are_required(self):
        self.write("docs/MODULES.md", INDEX.replace("[Test support](../app/tests/common/intent.md)", ""))
        self.write(MODULE, NOTE + "[Other code](../../src/lib.rs)\n")
        self.check(f"docs/MODULES.md: missing link to {MODULE}",
                   f"{MODULE}: missing link to docs/MODULES.md",
                   f"{MODULE}: missing link to app/tests/common/mod.rs",
                   f"{MODULE}: missing link to {CRATE}")

    def test_parent_is_the_closest_enclosing_module_even_through_a_gap(self):
        self.write("app/tests/common/extra/deep/mod.rs", "")
        self.write("app/tests/common/extra/deep/intent.md", NOTE +
                   "[Source](mod.rs) [Map](../../../../../docs/MODULES.md) [Crate](../../../../intent.md)")
        self.write("docs/MODULES.md", INDEX + "[Deep](../app/tests/common/extra/deep/intent.md)")
        self.check(f"deep/intent.md: missing link to {MODULE}")

    def test_duplicate_basename_does_not_rescue_wrong_paths(self):
        self.write(MODULE, NOTE + CHILD + "[Source](lib.rs)\n`wrong/mod.rs`\n")
        self.check("no local target for 'lib.rs'", "names `wrong/mod.rs`")

    def test_heading_and_line_anchors_are_checked_in_both_map_pages(self):
        self.write("docs/MODULES.md", INDEX + "[Bad](#missing-section)\n")
        self.write("docs/COMPILER_PATHS.md", "# Compiled rows\n[Map](MODULES.md)\n"
                   "[Zero](../app/src/lib.rs#L0) [Long](../app/src/lib.rs#L1-L2)\n")
        self.check("docs/MODULES.md:4:", "#missing-section", "docs/COMPILER_PATHS.md:3:",
                   "lib.rs#L0", "lib.rs#L1-L2")

    def test_shape_and_backtick_guards_still_apply(self):
        self.write(MODULE, NOTE.replace("## Owns", "## Contract").replace("**Is.**", "") +
                   CHILD + "`absent.rs`\n" + "\n" * 80)
        self.check("the template asks for a page", "no `**Is.**`", "heading `## Owns` appears 0",
                   "heading `## Contract` appears 2", "names `absent.rs`")


if __name__ == "__main__":
    unittest.main()
