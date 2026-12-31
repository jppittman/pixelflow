"""Hermetic Debian bookworm (glibc 2.36) static X11 libraries + libasound for Linux linking."""

_BASE_URL = "https://deb.debian.org/debian/"

_PACKAGES = {
    "amd64": (
        "x86_64-linux-gnu",
        [
            ("libasound2", "pool/main/a/alsa-lib/libasound2_1.2.8-1+b1_amd64.deb", "44c77b076a7b11ae99712439022d822245b1994c435da564ebd320bb676faf4c"),
            ("libbsd-dev", "pool/main/libb/libbsd/libbsd-dev_0.11.7-2_amd64.deb", "788ec28ca78eab1ba14d2e1a50727efb7276c6b034163dca40931d8ab3d94aab"),
            ("libmd-dev", "pool/main/libm/libmd/libmd-dev_1.0.4-2_amd64.deb", "fc755a2552c03653cb51575bf70d1aa0874f78d86fbc8ff7fb246b1c9e7e31c5"),
            ("libx11-dev", "pool/main/libx/libx11/libx11-dev_1.8.4-2+deb12u2_amd64.deb", "8493220d4309af1907a1f2f6eeb204c8103dafcc368394fbc4a0858c28612ff9"),
            ("libxau-dev", "pool/main/libx/libxau/libxau-dev_1.0.9-1_amd64.deb", "d1a7f5d484e0879b3b2e8d512894744505e53d078712ce65903fef2ecfd824bb"),
            ("libxcb1-dev", "pool/main/libx/libxcb/libxcb1-dev_1.15-1_amd64.deb", "c078c024114fdada06d3158af1771d7ed8763ab434cfbcbe6a334aa8a9cae358"),
            ("libxdmcp-dev", "pool/main/libx/libxdmcp/libxdmcp-dev_1.1.2-3_amd64.deb", "c6733e5f6463afd261998e408be6eb37f24ce0a64b63bed50a87ddb18ebc1699"),
            ("libxext-dev", "pool/main/libx/libxext/libxext-dev_1.3.4-1+b1_amd64.deb", "591456aba90eeed7a1c1b044d469fd7704bf7d83af9dc574bbe2efc4a2fd1dba"),
        ],
    ),
    "arm64": (
        "aarch64-linux-gnu",
        [
            ("libasound2", "pool/main/a/alsa-lib/libasound2_1.2.8-1+b1_arm64.deb", "9fa889400fcee4b92c8f4a2fafbb7f2cd33444d9ec1665a71002ab67c06114bb"),
            ("libbsd-dev", "pool/main/libb/libbsd/libbsd-dev_0.11.7-2_arm64.deb", "3b9eccc9d720a74e0270e19d8b30bfab6c2be1d93529ae474ccbb0be29f5b032"),
            ("libmd-dev", "pool/main/libm/libmd/libmd-dev_1.0.4-2_arm64.deb", "de8e643485042fdec30591cde210a163891a6d673a4981d8ad49abb62f140fb3"),
            ("libx11-dev", "pool/main/libx/libx11/libx11-dev_1.8.4-2+deb12u2_arm64.deb", "34bfc833561de983cfb4475523fedc13abb4faee14a876300de659591779add8"),
            ("libxau-dev", "pool/main/libx/libxau/libxau-dev_1.0.9-1_arm64.deb", "21db3761a8f388fc83707c00fac645d4332737a859dd727571e1e6ede003b048"),
            ("libxcb1-dev", "pool/main/libx/libxcb/libxcb1-dev_1.15-1_arm64.deb", "87b5c3f1bb130727df68295ecfaadc305ee10c150afeb1a183e95b9150e18db5"),
            ("libxdmcp-dev", "pool/main/libx/libxdmcp/libxdmcp-dev_1.1.2-3_arm64.deb", "6fd0bc51f3a4e6b7f944f24f15524a4c4ba68a4b0aa136c18bdb96a2d36988f2"),
            ("libxext-dev", "pool/main/libx/libxext/libxext-dev_1.3.4-1+b1_arm64.deb", "07f5e3efeba9564071885b2d0d2ba277692fa309a9f05ef862688af0022b1fcf"),
        ],
    ),
}

# Ordered so static archive link order resolves:
# libXext -> libX11 -> libxcb -> libXau / libXdmcp -> libbsd -> libmd
_STATIC_LIBS = [
    ("libXext", "libXext.a"),
    ("libX11", "libX11.a"),
    ("libxcb", "libxcb.a"),
    ("libXau", "libXau.a"),
    ("libXdmcp", "libXdmcp.a"),
    ("libbsd", "libbsd.a"),
    ("libmd", "libmd.a"),
]

# Debian bookworm's libasound2-dev does not ship libasound.a.
_SHARED_LIBS = [
    ("libasound", "libasound.so.2", "libasound.so"),
]

def _find_lib(ctx, multiarch, filename):
    for prefix in ("root/usr/lib/" + multiarch, "root/lib/" + multiarch):
        candidate = ctx.path(prefix + "/" + filename)
        if candidate.exists:
            return candidate
    fail("Could not find {} under root/{{usr/lib,lib}}/{}".format(filename, multiarch))

def _linux_sysroot_repo_impl(ctx):
    arch = ctx.attr.arch
    multiarch, packages = _PACKAGES[arch]

    for pkg, rel_url, sha256 in packages:
        tmp_dir = "tmp_" + pkg
        deb_path = tmp_dir + "/" + pkg + ".deb"
        ctx.download(
            url = _BASE_URL + rel_url,
            sha256 = sha256,
            output = deb_path,
        )
        res = ctx.execute(["ar", "x", pkg + ".deb"], working_directory = tmp_dir)
        if res.return_code != 0:
            fail("Failed to unpack {}: {}".format(deb_path, res.stderr))
        extracted = False
        for name in ("data.tar.xz", "data.tar.zst", "data.tar.gz"):
            archive = ctx.path(tmp_dir + "/" + name)
            if archive.exists:
                ctx.extract(archive, output = "root")
                extracted = True
                break
        if not extracted:
            fail("No data.tar.* found in {}".format(deb_path))

    lines = [
        'load("@rules_cc//cc:defs.bzl", "cc_import", "cc_library")',
        "",
    ]
    static_inputs = []
    for _name, archive_name in _STATIC_LIBS:
        src = _find_lib(ctx, multiarch, archive_name)
        ctx.symlink(src, "lib/" + archive_name)
        static_inputs.append("lib/" + archive_name)

    deps = []
    for name, soname, link_name in _SHARED_LIBS:
        src = _find_lib(ctx, multiarch, soname)
        ctx.symlink(src, "lib/" + soname)
        ctx.symlink(src, "lib/" + link_name)
        lines.extend([
            "cc_import(",
            '    name = "{}",'.format(name),
            '    shared_library = "lib/{}",'.format(link_name),
            '    visibility = ["//visibility:public"],',
            ")",
            "",
        ])
        deps.append('":{}"'.format(name))

    lines.extend([
        "cc_library(",
        '    name = "display_libs",',
        "    additional_linker_inputs = [",
    ])
    for path in static_inputs:
        lines.append('        "{}",'.format(path))
    lines.extend([
        "    ],",
        "    linkopts = [",
    ])
    for path in static_inputs:
        lines.append('        "$(execpath {})",'.format(path))
    lines.extend([
        "    ],",
        "    deps = [",
    ])
    for d in deps:
        lines.append("        {},".format(d))
    lines.extend([
        "    ],",
        '    visibility = ["//visibility:public"],',
        ")",
        "",
    ])
    ctx.file("BUILD.bazel", "\n".join(lines))

_linux_sysroot_repo = repository_rule(
    implementation = _linux_sysroot_repo_impl,
    attrs = {
        "arch": attr.string(mandatory = True, values = ["amd64", "arm64"]),
    },
)

def _linux_sysroot_ext_impl(_ctx):
    _linux_sysroot_repo(name = "linux_sysroot_amd64", arch = "amd64")
    _linux_sysroot_repo(name = "linux_sysroot_arm64", arch = "arm64")

linux_sysroot = module_extension(
    implementation = _linux_sysroot_ext_impl,
)
