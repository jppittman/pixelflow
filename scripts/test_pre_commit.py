"""Regression tests for scripts/check-pre-commit.sh index-snapshot isolation.

Verifies that commit/staged runs inspect the git index snapshot rather than the
working tree (including partially staged Rust files, unrelated unstaged edits,
and unstaged formatting fixes), while `--all` runs against the whole working
tree.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
CHECK_PRE_COMMIT = REPO_ROOT / "scripts" / "check-pre-commit.sh"
PRE_COMMIT_HOOK = REPO_ROOT / ".githooks" / "pre-commit"
CHECK_BIN_DECL = REPO_ROOT / "scripts" / "check-bin-declarations.sh"
CHECK_CFG_ENCAP_SH = REPO_ROOT / "scripts" / "check-cfg-encapsulation.sh"
CHECK_CFG_ENCAP_PY = REPO_ROOT / "scripts" / "check_cfg_encapsulation.py"
BASELINE_RATCHET_PY = REPO_ROOT / "scripts" / "baseline_ratchet.py"
BASELINE_RATCHET_TEST = REPO_ROOT / "scripts" / "test_baseline_ratchet.py"
BASH = shutil.which("bash")


def run(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    # These repos have no origin/main; the baseline ratchet compares with HEAD.
    merged_env["CHARTER_BASE"] = "HEAD"
    if env:
        merged_env.update(env)
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=merged_env,
        text=True,
        capture_output=True,
    )


class PreCommitIndexSnapshotTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name)

        # Initialize an isolated git repo with native .githooks enabled.
        r = run(["git", "init", "-q"], self.repo)
        self.assertEqual(r.returncode, 0, r.stderr)
        run(["git", "config", "user.email", "test@example.com"], self.repo)
        run(["git", "config", "user.name", "Test User"], self.repo)
        run(["git", "config", "core.hooksPath", ".githooks"], self.repo)

        # Minimal Cargo package + scripts needed for staged Rust checks.
        (self.repo / "src").mkdir()
        (self.repo / "scripts").mkdir()
        (self.repo / ".githooks").mkdir()

        (self.repo / "Cargo.toml").write_text(
            '[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2021"\n',
            encoding="utf-8",
        )
        (self.repo / "src" / "lib.rs").write_text(
            "pub mod other;\n\npub fn alpha() -> i32 {\n    1\n}\n\npub fn beta() -> i32 {\n    2\n}\n",
            encoding="utf-8",
        )
        (self.repo / "src" / "other.rs").write_text(
            "pub fn gamma() -> i32 {\n    3\n}\n",
            encoding="utf-8",
        )

        # Copy the real hook and scripts under test; stub the remaining scripts
        # referenced by --all so --all can be exercised in this minimal repo.
        shutil.copy2(PRE_COMMIT_HOOK, self.repo / ".githooks" / "pre-commit")
        shutil.copy2(CHECK_PRE_COMMIT, self.repo / "scripts" / "check-pre-commit.sh")
        shutil.copy2(CHECK_BIN_DECL, self.repo / "scripts" / "check-bin-declarations.sh")
        shutil.copy2(CHECK_CFG_ENCAP_SH, self.repo / "scripts" / "check-cfg-encapsulation.sh")
        shutil.copy2(CHECK_CFG_ENCAP_PY, self.repo / "scripts" / "check_cfg_encapsulation.py")
        shutil.copy2(BASELINE_RATCHET_PY, self.repo / "scripts" / "baseline_ratchet.py")
        shutil.copy2(BASELINE_RATCHET_TEST, self.repo / "scripts" / "test_baseline_ratchet.py")
        (self.repo / "scripts" / "cfg_encapsulation_baseline.txt").write_text(
            "", encoding="utf-8"
        )
        for stub in (
            "check-driver-cfg-coverage.sh",
            "check-intent.sh",
            "check-emit-boundary.sh",
            "check-doc-paths.sh",
            "check-signatures.sh",
            "check-platform-seams.sh",
            "check-script-portability.sh",
            "check-charter-jobs.sh",
        ):
            p = self.repo / "scripts" / stub
            p.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            p.chmod(0o755)
        (self.repo / "scripts" / "check_author_docs.py").write_text("", encoding="utf-8")

        r = run(["git", "add", "."], self.repo)
        self.assertEqual(r.returncode, 0, r.stderr)
        r = run(["git", "commit", "--no-verify", "-q", "-m", "chore: initial"], self.repo)
        self.assertEqual(r.returncode, 0, r.stderr)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_check(self, *args: str) -> subprocess.CompletedProcess[str]:
        assert BASH is not None
        return run([BASH, "scripts/check-pre-commit.sh", *args], self.repo)

    def test_unrelated_unstaged_edit_does_not_block_commit(self) -> None:
        # Stage a properly formatted change in src/lib.rs.
        (self.repo / "src" / "lib.rs").write_text(
            "pub mod other;\n\npub fn alpha() -> i32 {\n    10\n}\n\npub fn beta() -> i32 {\n    2\n}\n",
            encoding="utf-8",
        )
        run(["git", "add", "src/lib.rs"], self.repo)

        # Leave an unrelated, badly formatted unstaged edit in src/other.rs.
        (self.repo / "src" / "other.rs").write_text(
            "pub fn gamma()->i32{   3   }\n",
            encoding="utf-8",
        )

        # Staged check / commit must pass because the index snapshot is clean.
        r = run(["git", "commit", "-q", "-m", "feat: update alpha"], self.repo)
        self.assertEqual(r.returncode, 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}")

        # Manual --all run inspects the working tree and must catch src/other.rs.
        r_all = self._run_check("--all")
        self.assertNotEqual(r_all.returncode, 0, "expected --all to fail on unstaged bad fmt")
        self.assertIn("other.rs", r_all.stdout + r_all.stderr)

    def test_unstaged_formatting_fix_does_not_mask_bad_staged_version(self) -> None:
        # Stage badly formatted src/lib.rs.
        (self.repo / "src" / "lib.rs").write_text(
            "pub mod other;\n\npub fn alpha()->i32{  10  }\n\npub fn beta() -> i32 {\n    2\n}\n",
            encoding="utf-8",
        )
        run(["git", "add", "src/lib.rs"], self.repo)

        # Fix formatting in the working tree WITHOUT re-staging.
        (self.repo / "src" / "lib.rs").write_text(
            "pub mod other;\n\npub fn alpha() -> i32 {\n    10\n}\n\npub fn beta() -> i32 {\n    2\n}\n",
            encoding="utf-8",
        )

        # Commit must FAIL because the staged version in the index is unformatted.
        r = run(["git", "commit", "-q", "-m", "feat: bad staged fmt"], self.repo)
        self.assertNotEqual(r.returncode, 0, "expected commit to fail on unformatted index version")
        self.assertIn("lib.rs", r.stdout + r.stderr)

        # Manual --all inspects the working tree (which is formatted) and passes.
        r_all = self._run_check("--all")
        self.assertEqual(r_all.returncode, 0, f"stdout:\n{r_all.stdout}\nstderr:\n{r_all.stderr}")

    def test_partially_staged_rust_file_good_staged_hunk_bad_unstaged_hunk(self) -> None:
        # Stage a cleanly formatted edit to alpha().
        (self.repo / "src" / "lib.rs").write_text(
            "pub mod other;\n\npub fn alpha() -> i32 {\n    42\n}\n\npub fn beta() -> i32 {\n    2\n}\n",
            encoding="utf-8",
        )
        run(["git", "add", "src/lib.rs"], self.repo)

        # Now add an unstaged, badly formatted edit to beta() in the SAME file.
        (self.repo / "src" / "lib.rs").write_text(
            "pub mod other;\n\npub fn alpha() -> i32 {\n    42\n}\n\npub fn beta()->i32{   99   }\n",
            encoding="utf-8",
        )

        # The staged hunk in the index is formatted; commit must succeed.
        r = run(["git", "commit", "-q", "-m", "feat: staged alpha only"], self.repo)
        self.assertEqual(r.returncode, 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}")

        # Meanwhile --all checks the whole working tree and catches the unstaged hunk.
        r_all = self._run_check("--all")
        self.assertNotEqual(r_all.returncode, 0, "expected --all to catch unstaged hunk in lib.rs")
        self.assertIn("lib.rs", r_all.stdout + r_all.stderr)

    def test_partially_staged_rust_file_bad_staged_hunk_good_unstaged_hunk(self) -> None:
        # Stage a badly formatted edit to alpha().
        (self.repo / "src" / "lib.rs").write_text(
            "pub mod other;\n\npub fn alpha()->i32{  42  }\n\npub fn beta() -> i32 {\n    2\n}\n",
            encoding="utf-8",
        )
        run(["git", "add", "src/lib.rs"], self.repo)

        # Fix alpha() in the working tree and also edit beta() cleanly (both unstaged).
        (self.repo / "src" / "lib.rs").write_text(
            "pub mod other;\n\npub fn alpha() -> i32 {\n    42\n}\n\npub fn beta() -> i32 {\n    99\n}\n",
            encoding="utf-8",
        )

        # Commit must fail because the index still has the unformatted alpha().
        r = run(["git", "commit", "-q", "-m", "feat: bad staged hunk"], self.repo)
        self.assertNotEqual(r.returncode, 0, "expected commit to fail on unformatted staged hunk")
        self.assertIn("lib.rs", r.stdout + r.stderr)

    def test_commit_only_uses_temporary_index_snapshot(self) -> None:
        # Edit src/lib.rs cleanly and src/other.rs badly, without staging either.
        (self.repo / "src" / "lib.rs").write_text(
            "pub mod other;\n\npub fn alpha() -> i32 {\n    7\n}\n\npub fn beta() -> i32 {\n    2\n}\n",
            encoding="utf-8",
        )
        (self.repo / "src" / "other.rs").write_text(
            "pub fn gamma()->i32{   3   }\n",
            encoding="utf-8",
        )

        # `git commit --only src/lib.rs` runs pre-commit with a temporary GIT_INDEX_FILE.
        r = run(["git", "commit", "-q", "-m", "feat: only lib", "--only", "src/lib.rs"], self.repo)
        self.assertEqual(r.returncode, 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}")

    def test_unstaged_static_check_violation_does_not_block_commit(self) -> None:
        # Stage a benign Cargo.toml change (triggers check-bin-declarations.sh).
        (self.repo / "Cargo.toml").write_text(
            '[package]\nname = "demo"\nversion = "0.1.1"\nedition = "2021"\n',
            encoding="utf-8",
        )
        run(["git", "add", "Cargo.toml"], self.repo)

        # Create an untracked undeclared src/bin/scratch.rs in the working tree.
        (self.repo / "src" / "bin").mkdir()
        (self.repo / "src" / "bin" / "scratch.rs").write_text(
            "fn main() {}\n", encoding="utf-8"
        )

        # Commit must succeed because src/bin/scratch.rs is not in the index.
        r = run(["git", "commit", "-q", "-m", "chore: bump version"], self.repo)
        self.assertEqual(r.returncode, 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}")

        # Manual --all checks the working tree and catches the undeclared bin.
        r_all = self._run_check("--all")
        self.assertNotEqual(r_all.returncode, 0, "expected --all to fail on undeclared bin")
        self.assertIn("scratch.rs", r_all.stdout + r_all.stderr)


if __name__ == "__main__":
    unittest.main()
