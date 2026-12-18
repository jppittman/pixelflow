"""Build the signing input from reviewed files and one digest-bound Mach-O."""
import hashlib
import os
from pathlib import Path
import plistlib
import re
import stat
import subprocess
import zipfile


def binary(archive, digest):
    with zipfile.ZipFile(archive) as package:
        entry, = package.infolist()
        mode = stat.S_IFMT(entry.external_attr >> 16)
        if (entry.orig_filename != "CoreTerm" or mode not in (0, stat.S_IFREG)
                or not 0 < entry.file_size <= 128 * 1024 * 1024):
            raise ValueError("Expected one regular CoreTerm executable")
        data = package.read(entry)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Executable digest mismatch")
    if data[:16] != bytes.fromhex("cffaedfe 0c000001 00000000 02000000"):
        raise ValueError("Expected a thin arm64 Mach-O executable")
    return data


def assemble(root, data):
    contents = root / "CoreTerm.app/Contents"
    (contents / "MacOS").mkdir(parents=True)
    (contents / "Resources").mkdir()
    source = Path("core-term/build.rs").read_text()
    plist, = re.findall(r'let plist_content = r#"(.*?)"#;', source, re.S)
    info = plistlib.loads(plist.encode())
    if (info["CFBundleExecutable"] != "CoreTerm"
            or info["CFBundleIdentifier"] != "com.core-term.terminal"
            or info["CFBundlePackageType"] != "APPL"):
        raise ValueError("Unexpected application metadata")
    (contents / "Info.plist").write_text(plist)
    for path in ("assets/icons/icon.icns", "pixelflow-graphics/assets/NotoSansMono-Regular.ttf"):
        pointer = subprocess.check_output(["git", "show", "HEAD:" + path])
        asset = Path(path).read_bytes()
        if b"oid sha256:" + hashlib.sha256(asset).hexdigest().encode() not in pointer.splitlines():
            raise ValueError(f"Unverified LFS resource {path}")
        (contents / "Resources" / Path(path).name).write_bytes(asset)
    executable = contents / "MacOS/CoreTerm"
    executable.write_bytes(data)
    executable.chmod(0o755)


if __name__ == "__main__":
    temp = Path(os.environ["RUNNER_TEMP"])
    assemble(temp / "payload", binary(temp / "input.zip", os.environ["DIGEST"]))
