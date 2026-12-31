"""Build a Rust scene library with its consuming target’s ABI."""

load("@rules_rust//rust:defs.bzl", "rust_library")

_NODE = Label("@rules_nodejs//nodejs:toolchain_type")

def _node(ctx):
    binary = ctx.toolchains[_NODE].nodeinfo.node
    return [DefaultInfo(files = depset([binary]), runfiles = ctx.runfiles(files = [binary]))]

scene_node = rule(
    implementation = _node,
    toolchains = [_NODE],
)

def _bake(ctx):
    args = [ctx.outputs.source.path]
    if ctx.attr.entry:
        args.append(ctx.attr.entry)
    if ctx.file.node:
        ctx.actions.run(
            executable = ctx.file.node,
            inputs = [ctx.executable.exporter, ctx.file._runner, ctx.file._imports],
            outputs = [ctx.outputs.source, ctx.outputs.image, ctx.outputs.text],
            arguments = ["--experimental-wasm-type-reflection", ctx.file._runner.path, ctx.executable.exporter.path] + args,
            mnemonic = "PixelFlowSceneWasi",
        )
        return
    ctx.actions.run(
        executable = ctx.executable.exporter,
        outputs = [ctx.outputs.source, ctx.outputs.image, ctx.outputs.text],
        arguments = args,
        mnemonic = "PixelFlowScene",
        # The exporter observes the local CPU tier. Neither a remote worker
        # nor an action cache shared across CPU tiers can choose it for us.
        execution_requirements = {"no-remote": "1", "no-cache": "1"},
    )

_scene = rule(
    implementation = _bake,
    attrs = {
        "entry": attr.string(),
        "node": attr.label(allow_single_file = True, cfg = "exec"),
        "_runner": attr.label(default = Label("//:bazel/scene.mjs"), allow_single_file = True),
        "_imports": attr.label(default = Label("//pixelflow-runtime:src/platform/web/wasi.js"), allow_single_file = True),
        "exporter": attr.label(executable = True, cfg = "target", mandatory = True),
        "image": attr.output(mandatory = True),
        "source": attr.output(mandatory = True),
        "text": attr.output(mandatory = True),
    },
)

def pixelflow_scene(name, exporter, visibility = None, entry = "", deps = []):
    """Bake one scene with an exporter calling scene_build::write."""
    source = name + "/scene.rs"
    image = name + "/scene.bin"
    text = name + "/scene.text"
    _scene(
        name = name + "_bake",
        exporter = exporter,
        entry = entry,
        node = select({
            Label("@platforms//os:wasi"): Label("//:scene_node"),
            "//conditions:default": None,
        }),
        source = source,
        image = image,
        text = text,
    )
    rust_library(
        name = name,
        srcs = [source],
        crate_root = source,
        compile_data = [image, text],
        proc_macro_deps = [Label("//pixelflow-compiler:pixelflow_compiler")],
        edition = "2024",
        deps = [Label("//pixelflow-codegen:pixelflow_codegen"), Label("//pixelflow-core:pixelflow_core"), Label("//pixelflow-graphics:pixelflow_graphics")] + deps,
        visibility = visibility,
    )
