"""Build a threaded WASI application and pair it with its PixelFlow host."""

load("@rules_rust//rust:defs.bzl", "rust_shared_library")

def _audio_impl(ctx):
    out = ctx.actions.declare_directory(ctx.label.name)
    ctx.actions.run(
        executable = ctx.executable.exporter,
        arguments = ["--export-audio", out.path + "/audio.pfl"],
        outputs = [out],
        mnemonic = "PixelFlowAudio",
    )
    return [DefaultInfo(files = depset([out]))]

_audio = rule(
    implementation = _audio_impl,
    attrs = {"exporter": attr.label(executable = True, cfg = "exec", mandatory = True)},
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
        "height": attr.int(mandatory = True),
    },
)

def pixelflow_web(name, exporter, crate_root, srcs, compile_data, deps, proc_macro_deps, crate_features, page, width, height):
    """Compile the game with a host audio exporter and the threaded WASI toolchain."""
    audio = name + "_audio"
    image = name + "_wasm"
    _audio(name = audio, exporter = exporter)
    rust_shared_library(
        name = image,
        crate_root = crate_root,
        srcs = srcs,
        crate_features = crate_features,
        compile_data = compile_data + [":" + audio],
        deps = deps,
        proc_macro_deps = proc_macro_deps,
        platform = Label("//:wasi_threads"),
        rustc_env = {"PIXELFLOW_BUILD": "$(execpath :" + audio + ")"},
        rustc_flags = ["-Clink-arg=--export=__stack_pointer", "-Cstrip=symbols"],
        edition = "2024",
    )
    _package(
        name = name,
        image = ":" + image,
        page = page,
        width = width,
        height = height,
        visibility = ["//visibility:public"],
    )
