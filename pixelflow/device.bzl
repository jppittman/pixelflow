"""A proc macro consumes the kernel language without owning a graphics device."""

load("@rules_rust//rust:defs.bzl", "rust_common", "rust_proc_macro")

def _role_impl(_ctx):
    return []

role = rule(implementation = _role_impl, build_setting = config.string())

_ROLE = str(Label("//pixelflow:role"))

def _compiler_impl(_settings, _attr):
    return {_ROLE: "compiler"}

_compiler = transition(implementation = _compiler_impl, inputs = [], outputs = [_ROLE])

def _macro_impl(ctx):
    macro = ctx.attr.actual
    return [macro[DefaultInfo], macro[rust_common.crate_info], macro[rust_common.dep_info]]

_macro = rule(
    implementation = _macro_impl,
    cfg = _compiler,
    attrs = {
        "actual": attr.label(mandatory = True),
        "_allowlist_function_transition": attr.label(default = "@bazel_tools//tools/allowlists/function_transition_allowlist"),
    },
)

def kernel_proc_macro(name, visibility, **kwargs):
    """Build a kernel-language proc macro and its dependencies in compiler mode."""
    rust_proc_macro(name = name + "_impl", crate_name = name, **kwargs)
    _macro(name = name, actual = ":" + name + "_impl", visibility = visibility)
