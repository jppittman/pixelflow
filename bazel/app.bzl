"""Build one application with the native and threaded WASI Rust toolchains."""

load("@rules_rust//rust:defs.bzl", "rust_binary")

_NODE = Label("@rules_nodejs//nodejs:toolchain_type")

def _node(ctx):
    binary = ctx.toolchains[_NODE].nodeinfo.node
    return [DefaultInfo(files = depset([binary]), runfiles = ctx.runfiles(files = [binary]))]

runtime_node = rule(
    implementation = _node,
    toolchains = [_NODE],
)

def _package_impl(ctx):
    static = ctx.files.runtime + ctx.files.page
    outputs = []
    for src in static:
        dst = ctx.actions.declare_file("web_dist/" + src.basename)
        ctx.actions.symlink(output = dst, target_file = src)
        outputs.append(dst)
    payload = [ctx.actions.declare_file("web_dist/" + name) for name in [
        "play.wasm.gz",
        "layout.json",
        "pixelflow-license.txt",
    ]]
    ctx.actions.run_shell(
        inputs = [ctx.file.packager, ctx.file.image, ctx.file.license],
        outputs = payload,
        arguments = [
            ctx.file.packager.path,
            ctx.file.image.path,
            payload[0].dirname,
            ctx.file.license.path,
            str(ctx.attr.width),
            str(ctx.attr.height),
            ctx.attr.platform_init,
        ],
        command = 'exec bash "$@"',
        mnemonic = "PixelFlowWeb",
    )
    return [DefaultInfo(files = depset(outputs + payload))]

_package = rule(
    implementation = _package_impl,
    attrs = {
        "image": attr.label(allow_single_file = True, mandatory = True),
        "runtime": attr.label(default = Label("//:web_runtime")),
        "page": attr.label_list(allow_files = True, mandatory = True),
        "license": attr.label(default = Label("//:LICENSE.md"), allow_single_file = True),
        "packager": attr.label(default = Label("//pixelflow-runtime:src/platform/web/package.sh"), allow_single_file = True),
        "width": attr.int(mandatory = True),
        "platform_init": attr.string(),
        "height": attr.int(mandatory = True),
    },
)

def _wasm_flags(platform_init):
    # Rust's threaded WASI binary exports __main_void. Use the reactor
    # startup object so the page owns the session after main returns.
    crt = "$(RUST_SYSROOT)/lib/rustlib/wasm32-wasip1-threads/lib/self-contained"
    flags = [
        "-Clink-self-contained=no",
        "-Lnative=" + crt,
        "-Clink-arg=" + crt + "/crt1-reactor.o",
        "-Clink-arg=--entry=_initialize",
        "-Clink-arg=--export=__stack_pointer",
        "-Cstrip=symbols",
    ]
    if platform_init == None:
        return flags
    if type(platform_init) != "dict" or platform_init.keys() != ["setMemoryLimit"]:
        fail("expected a setMemoryLimit platform message")
    payload = platform_init["setMemoryLimit"]
    if type(payload) != "dict" or payload.keys() != ["bytes"]:
        fail("setMemoryLimit requires exactly one bytes field")
    limit = payload["bytes"]
    if type(limit) != "int" or limit <= 0 or limit > 4294967296 or limit % 65536:
        fail("wasm32 memory limit must be 1..65536 whole 64 KiB pages")
    return flags + ["-Clink-arg=--max-memory=" + str(limit)]

def pixelflow_reactor(name, platform_init = None, **kwargs):
    """Build an application for the platform runtime's reactor ABI."""
    rust_binary(
        toolchains = [Label("@rules_rust//rust/toolchain:current_rust_toolchain")],
        name = name,
        platform = Label("//:wasi_threads"),
        rustc_flags = _wasm_flags(platform_init),
        **kwargs
    )

def pixelflow_application(name, web, crate_name, page, width, height, platform_init = None, **kwargs):
    """Pair a native binary and a packaged reactor from the same Rust inputs."""
    rust_binary(name = name, crate_name = crate_name, visibility = ["//visibility:public"], **kwargs)
    image = web + "_wasm"
    pixelflow_reactor(name = image, crate_name = crate_name, platform_init = platform_init, **kwargs)
    _package(
        name = web,
        image = ":" + image,
        page = page,
        width = width,
        height = height,
        platform_init = json.encode(platform_init) if platform_init != None else "",
        visibility = ["//visibility:public"],
    )
