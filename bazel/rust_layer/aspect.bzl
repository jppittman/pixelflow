"""Bazel aspect enforcing layer visibility boundaries on Rust source files."""

load("@rules_rust//rust:defs.bzl", "rust_common")

def _layer_visibility_aspect_impl(target, ctx):
    if rust_common.crate_info not in target:
        return []
    if ctx.label.workspace_name != "":
        return []

    crate_info = target[rust_common.crate_info]
    srcs = [f for f in crate_info.srcs.to_list() if f.is_source and f.extension == "rs"]
    if not srcs:
        return []

    out = ctx.actions.declare_file(ctx.label.name + ".layer_visibility.ok")
    args = ctx.actions.args()
    args.add("check-visibility")
    args.add(out)
    args.add_all(srcs)
    ctx.actions.run(
        inputs = srcs,
        outputs = [out],
        executable = ctx.executable._tool,
        arguments = [args],
        mnemonic = "RustLayerVisibility",
    )
    return [OutputGroupInfo(layer_visibility_checks = depset([out]))]

layer_visibility_aspect = aspect(
    implementation = _layer_visibility_aspect_impl,
    attr_aspects = ["deps"],
    attrs = {
        "_tool": attr.label(
            default = Label("//bazel/rust_layer:rust_layer_tool"),
            executable = True,
            cfg = "exec",
        ),
    },
)
