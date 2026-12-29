"""Run the actual receiver against a local artifact and a strict fake gh command."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import zipfile


class HandoffTests(unittest.TestCase):
    def test_handoff(self):
        original = Path("CoreTerm.app/Contents")
        executable = original / "MacOS/CoreTerm"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in [".github/receive_core_term.sh", ".github/assemble_core_term.py",
                         ".github/core-term.plist", "core-term/Info.plist",
                         "assets/icons/icon.icns", "pixelflow-graphics/assets/NotoSansMono-Regular.ttf"]:
                dest = root / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                source = Path(name)
                if source.suffix in (".ttf", ".icns"):
                    source = original / "Resources" / source.name
                shutil.copyfile(source, dest)

            with zipfile.ZipFile(root / "artifact.zip", "w", zipfile.ZIP_DEFLATED) as archive:
                archive.write(executable, "CoreTerm")
            stub = root / "gh"
            stub.write_text("""#!/bin/bash
set -eu
endpoint=repos/test/repo/actions/artifacts/42
case "$*" in
  "api $endpoint --jq .workflow_run.id") echo 123 ;;
  "api $endpoint --jq .name") echo macos-input-2 ;;
  "api $endpoint/zip") cat artifact.zip ;;
  *) echo "Unexpected request $*" >&2; exit 1 ;;
esac
""")
            stub.chmod(0o755)

            def git_value(arg):
                return subprocess.check_output(["git", "rev-parse", arg], text=True).strip()

            env = dict(PATH=f"{root}:/usr/bin:/bin:/opt/homebrew/bin", TMPDIR=directory,
                       GIT_DIR=git_value("--absolute-git-dir"), GIT_WORK_TREE=str(root),
                       GITHUB_SHA=git_value("HEAD"), GITHUB_REPOSITORY="test/repo",
                       GITHUB_RUN_ID="123", GITHUB_RUN_ATTEMPT="2", ARTIFACT="42",
                       DIGEST=hashlib.sha256(executable.read_bytes()).hexdigest(),
                       RUNNER_TEMP=str(root))
            command = ["bash", ".github/receive_core_term.sh"]
            for invalid in [dict(GITHUB_RUN_ID="456"), dict(GITHUB_RUN_ATTEMPT="1"),
                            dict(ARTIFACT="../42"), dict(GITHUB_SHA="wrong"),
                            dict(DIGEST="0"*64)]:
                with self.subTest(invalid=invalid):
                    result = subprocess.run(command, cwd=root, env=env | invalid, capture_output=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse((root / "payload").exists())
            subprocess.run(command, cwd=root, env=env, check=True)
            rebuilt = root / "payload/CoreTerm.app/Contents"
            subprocess.run(["diff", "-r", original, rebuilt], check=True)
            loads = subprocess.check_output(["otool", "-l", rebuilt / "MacOS/CoreTerm"])
            self.assertTrue(loads)
            self.assertNotIn(b"LC_CODE_SIGNATURE", loads)


if __name__ == "__main__":
    unittest.main()
