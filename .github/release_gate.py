"""Authorize only a published version or immutable rolling tag at this default-branch workflow revision."""
import json
import os
import re
import subprocess
from pathlib import Path


def check_run(event, repo, sha):
    run = event["workflow_run"]
    tag = run["head_branch"]
    if not (
        event["action"] == "completed"
        and run["event"] == "release"
        and run["conclusion"] == "success"
        and run["path"] == ".github/workflows/core-term-published.yaml"
        and run["head_repository"]["full_name"] == repo
        and run["head_sha"] == sha
        and (re.fullmatch(r"v[0-9]+[.][0-9]+[.][0-9]+", tag)
             or (re.fullmatch(r"[0-9a-f]{40}", sha) and tag == "rolling-" + sha))
    ):
        raise ValueError("Untrusted release notification")
    return tag


def check_release(tag, release, commit, sha):
    if (release["tag_name"] != tag or release["draft"] is not False
            or release["prerelease"] is not False or not release["published_at"]
            or commit != sha):
        raise ValueError("Release metadata or tag revision mismatch")


def api(path):
    return json.loads(subprocess.check_output(["gh", "api", path]))


if __name__ == "__main__":
    repo = os.environ["GITHUB_REPOSITORY"]
    sha = os.environ["GITHUB_SHA"]
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    tag = check_run(event, repo, sha)
    release = api(f"repos/{repo}/releases/tags/{tag}")
    commit = api(f"repos/{repo}/commits/refs/tags/{tag}")["sha"]
    check_release(tag, release, commit, sha)
    print(f"Validated {tag} at {sha}")
