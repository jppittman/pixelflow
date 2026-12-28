"""Build only the evaluator's fixture declarations with main's Rust macro.

Usage from the integration checkout
python3 -B pixelflow-pipeline/examples/joint_eval/build_paired.py PATH_TO_MAIN_COMPILER_DYLIB
The integrated driver still links its own runtime search and code generation.
"""
from contextlib import ExitStack
from pathlib import Path
import hashlib
import subprocess
import sys


def substitute(source, old, new):
    s = source.read_text()
    if s.count(old) != 1:
        raise ValueError(f"expected one {old} in {source}")
    return s.replace(old, new)


def build(main_compiler):
    root = Path("pixelflow-pipeline/examples")
    fixtures = substitute(root / "support/lattice_fixtures.rs",
                          "use pixelflow_compiler::kernel;", "use upstream_compiler::kernel;")
    driver = substitute(root / "joint_eval.rs", 'path = "support/lattice_fixtures.rs"',
                        'path = "joint_eval/paired_fixtures.rs"')
    print(main_compiler, hashlib.sha256(main_compiler.read_bytes()).hexdigest(), flush=True)
    with ExitStack() as cleanup:
        for path, content in [(root / "joint_eval/paired_fixtures.rs", fixtures),
                              (root / "paired_eval.rs", driver)]:
            with path.open("x") as out:
                cleanup.callback(path.unlink)
                out.write(content)
        subprocess.run(["cargo", "rustc", "--release", "--locked", "-p", "pixelflow-pipeline",
                        "--example", "paired_eval", "--", "--extern",
                        f"upstream_compiler={main_compiler}"], check=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve(strict=True))
