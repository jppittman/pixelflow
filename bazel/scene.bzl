"""Build a native Rust scene library with the same CPU ABI as its exporter."""

load("@rules_rust//rust:defs.bzl", "rust_library")

def _bake(ctx):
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
        "exporter": attr.label(executable = True, cfg = "target", mandatory = True),
        "image": attr.output(mandatory = True),
        "source": attr.output(mandatory = True),
        "text": attr.output(mandatory = True),
    },
)

def pixelflow_scene(name, exporter, visibility = None):
    """Bake one scene with a native exporter calling scene_build::write."""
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
