"""Offline checks. Run python3 -B .github/test_release.py from the workspace root."""
import hashlib
import io
from pathlib import Path
import stat
import unittest
import zipfile

from assemble_core_term import binary
from release_gate import check_release, check_run


class ReleaseTests(unittest.TestCase):
    def test_notification(self):
        run = dict(event="release", conclusion="success", head_branch="v1.2.3",
                   path=".github/workflows/core-term-published.yaml",
                   head_repository={"full_name": "owner/repo"}, head_sha="trusted")

        def gate(**changes):
            return check_run(dict(action="completed", workflow_run=run | changes),
                             "owner/repo", "trusted")

        self.assertEqual(gate(), "v1.2.3")
        sha = "a" * 40
        rolling = run | dict(head_sha=sha, head_branch="rolling-" + sha)
        event = dict(action="completed", workflow_run=rolling)
        self.assertEqual(check_run(event, "owner/repo", sha), "rolling-" + sha)
        for tag in ["latest", "rolling", "rolling-" + sha[:8], "rolling-" + "b"*40]:
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                check_run(event | {"workflow_run": rolling | dict(head_branch=tag)},
                          "owner/repo", sha)
        for change in [dict(event="pull_request"), dict(event="pull_request_target"),
                       dict(conclusion="skipped"), dict(path="other.yml"),
                       dict(head_repository={"full_name": "fork/repo"}),
                       dict(head_sha="older"), dict(head_branch="v1.0.0/evil"),
                       dict(head_branch="v1.0.0-rc")]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                gate(**change)

    def test_metadata(self):
        release = dict(tag_name="v1.2.3", draft=False, prerelease=False, published_at="date")
        check_release("v1.2.3", release, "trusted", "trusted")
        for change in [dict(draft=True), dict(prerelease=True), dict(tag_name="other"),
                       dict(published_at=None)]:
            with self.assertRaises(ValueError):
                check_release("v1.2.3", release | change, "trusted", "trusted")
        with self.assertRaises(ValueError):
            check_release("v1.2.3", release, "moved", "trusted")

    def test_package(self):
        data = Path("CoreTerm.app/Contents/MacOS/CoreTerm").read_bytes()
        digest = hashlib.sha256(data).hexdigest()

        def archive(*names, mode=stat.S_IFREG, content=data):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as package:
                for name in names:
                    entry = zipfile.ZipInfo(name)
                    entry.external_attr = mode << 16
                    package.writestr(entry, content)
            return buf

        self.assertEqual(binary(archive("CoreTerm"), digest), data)
        for bad in [archive("../CoreTerm"), archive("/CoreTerm"), archive("CoreTerm", "extra"),
                    archive("CoreTerm", mode=stat.S_IFLNK), archive("CoreTerm", content=data+b"x")]:
            with self.assertRaises(ValueError):
                binary(bad, digest)
        with self.assertRaises(ValueError):
            binary(archive("CoreTerm", content=b"script"), hashlib.sha256(b"script").hexdigest())


if __name__ == "__main__":
    unittest.main()
