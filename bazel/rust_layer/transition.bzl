"""Platform transition rule for multi-platform builds and cross-target lints."""

def _platform_transition_impl(_settings, attr):
    return {
        "//command_line_option:platforms": str(attr.platform),
    }

_platform_transition = transition(
    implementation = _platform_transition_impl,
    inputs = [],
    outputs = ["//command_line_option:platforms"],
)

def _platform_build_impl(ctx):
    files = depset(transitive = [t[DefaultInfo].files for t in ctx.attr.target])
    return [DefaultInfo(files = files)]

platform_build = rule(
    implementation = _platform_build_impl,
    attrs = {
        "target": attr.label(
            cfg = _platform_transition,
            mandatory = True,
        ),
        "platform": attr.label(mandatory = True),
        "_allowlist_function_transition": attr.label(
            default = "@bazel_tools//tools/allowlists/function_transition_allowlist",
        ),
    },
)
