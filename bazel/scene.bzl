"""Build a Rust scene library with its consuming target’s ABI."""

load("@rules_rust//rust:defs.bzl", "rust_library")

def _bake(ctx):
    if ctx.target_platform_has_constraint(ctx.attr._wasi[platform_common.ConstraintValueInfo]):
        ctx.actions.run_shell(
            inputs = [ctx.executable.exporter, ctx.file._runner, ctx.file._imports],
            outputs = [ctx.outputs.source, ctx.outputs.image, ctx.outputs.text],
            arguments = [ctx.file._runner.path, ctx.executable.exporter.path, ctx.outputs.source.path],
            command = 'exec node "$@"',
            use_default_shell_env = True,
            mnemonic = "PixelFlowSceneWasi",
        )
        return
    ctx.actions.run(
        executable = ctx.executable.exporter,
        outputs = [ctx.outputs.source, ctx.outputs.image, ctx.outputs.text],
        arguments = [ctx.outputs.source.path],
        mnemonic = "PixelFlowScene",
        # The exporter observes the local CPU tier. Neither a remote worker
        # nor an action cache shared across CPU tiers can choose it for us.
        execution_requirements = {"no-remote": "1", "no-cache": "1"},
    )

_scene = rule(
    implementation = _bake,
    attrs = {
        "_wasi": attr.label(default = Label("@platforms//os:wasi")),
        "_runner": attr.label(default = Label("//:bazel/scene.mjs"), allow_single_file = True),
        "_imports": attr.label(default = Label("//:pixelflow-runtime/src/platform/web/wasi.js"), allow_single_file = True),
        "exporter": attr.label(executable = True, cfg = "target", mandatory = True),
        "image": attr.output(mandatory = True),
        "source": attr.output(mandatory = True),
        "text": attr.output(mandatory = True),
    },
)

def pixelflow_scene(name, exporter, visibility = None):
    """Bake one scene with an exporter calling scene_build::write."""
    source = name + "/scene.rs"
    image = name + "/scene.bin"
    text = name + "/scene.text"
    _scene(
        name = name + "_bake",
        exporter = exporter,
        source = source,
        image = image,
        text = text,
    )
    rust_library(
        name = name,
        srcs = [source],
        crate_root = source,
        compile_data = [image, text],
        edition = "2024",
        deps = [Label("//:pixelflow_codegen"), Label("//:pixelflow_graphics")],
        visibility = visibility,
    )
