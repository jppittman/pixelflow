"""Build an application and its linked programs for native and threaded WASI."""

load("@rules_rust//rust:defs.bzl", "rust_binary", "rust_shared_library")
load("//:bazel/scene.bzl", "pixelflow_scene")

def _export_impl(ctx):
    out = ctx.actions.declare_directory(ctx.label.name)
    ctx.actions.run(
        executable = ctx.executable.exporter,
        arguments = [arg.replace("{output}", out.path) for arg in ctx.attr.arguments],
        outputs = [out],
        mnemonic = "PixelFlowAssets",
    )
    return [DefaultInfo(files = depset([out]))]

_export = rule(
    implementation = _export_impl,
    attrs = {
        "exporter": attr.label(executable = True, cfg = "exec", mandatory = True),
        "arguments": attr.string_list(mandatory = True),
    },
)

# Transition the data action itself, so the native and WASI consumers share
# one directory. An exec-configured exporter alone still runs once per target.
def _assets_impl(ctx):
    out = ctx.actions.declare_directory(ctx.label.name)
    ctx.actions.symlink(output = out, target_file = ctx.file.generator)
    return [DefaultInfo(files = depset([out]))]

_assets = rule(
    implementation = _assets_impl,
    attrs = {"generator": attr.label(cfg = "exec", allow_single_file = True, mandatory = True)},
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
        "packager": attr.label(default = Label("//:pixelflow-runtime/src/platform/web/package.sh"), allow_single_file = True),
        "width": attr.int(mandatory = True),
        "platform_init": attr.string(),
        "height": attr.int(mandatory = True),
    },
)

def _wasm_flags(platform_init):
    flags = ["-Clink-arg=--export=__stack_pointer", "-Cstrip=symbols"]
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

def pixelflow_application(name, web, crate_name, crate_root, srcs, compile_data, deps, proc_macro_deps, crate_features, page, width, height, scenes, soundtrack = None, assets = None, platform_init = None):
    """Build one application with a common set of linked programs on every target.

    The exporter receives a scene.rs path and the selected program name.
    Optional target-independent assets are produced once by the host tool.
    """
    shared = dict(
        edition = "2024",
        crate_root = crate_root,
        srcs = srcs,
        proc_macro_deps = proc_macro_deps,
    )
    compiler = name + "_export"
    rust_binary(
        name = compiler,
        compile_data = compile_data,
        crate_features = crate_features + ["export-scenes"],
        deps = deps + [Label("//:scene_build")],
        rustc_flags = ["-Adead_code"],
        **shared
    )
    programs = []
    for entry in scenes + ([soundtrack] if soundtrack else []):
        pixelflow_scene(
            name = entry,
            entry = entry,
            exporter = ":" + compiler,
            deps = [Label("//:pixelflow_runtime")] if entry == soundtrack else [],
        )
        programs.append(":" + entry)

    env = {}
    if assets:
        data = name + "_assets"
        _export(name = data + "_host", exporter = ":" + compiler, arguments = ["{output}", assets])
        _assets(name = data, generator = ":" + data + "_host")
        compile_data = compile_data + [":" + data]
        env["PIXELFLOW_BUILD"] = "$(execpath :" + data + ")"

    app = dict(
        shared,
        compile_data = compile_data,
        crate_features = crate_features + ["linked-scenes"],
        deps = deps + programs,
        rustc_env = env,
    )
    rust_binary(
        name = name,
        crate_name = crate_name,
        visibility = ["//visibility:public"],
        **app
    )
    image = web + "_wasm"
    rust_shared_library(
        name = image,
        platform = Label("//:wasi_threads"),
        rustc_flags = _wasm_flags(platform_init),
        **app
    )
    _package(
        name = web,
        image = ":" + image,
        page = page,
        width = width,
        height = height,
        platform_init = json.encode(platform_init) if platform_init != None else "",
        visibility = ["//visibility:public"],
    )
