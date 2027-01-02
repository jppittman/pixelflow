"""Compile submodules of a Rust crate as independent Bazel rust_library targets.

All Bazel-specific crate boundaries are generated in bazel-bin/ via the syn-based
`//:rust_layer_tool` so the source tree stays 100% plain Rust (no #[cfg(bazel_split)]
and no visibility macros) and Cargo continues to compile the crate as a single unit.
"""

load("@rules_rust//rust:defs.bzl", "rust_library", "rust_test")

def _rel_to_pkg(ctx, file):
    pkg = ctx.label.package
    rel = file.short_path
    if pkg and rel.startswith(pkg + "/"):
        return rel[len(pkg) + 1:]
    return rel

_RUSTFMT = Label("@rules_rust//rust/rustfmt:toolchain_type")

def _promote_mod_rs_impl(ctx):
    formatter = ctx.toolchains[_RUSTFMT]
    mod_rel = _rel_to_pkg(ctx, ctx.file.mod_root)
    out = ctx.actions.declare_file(mod_rel)
    args = ctx.actions.args()
    args.add("promote-mod")
    args.add(ctx.file.mod_root)
    args.add(out)
    args.add(formatter.rustfmt)
    ctx.actions.run(
        inputs = [ctx.file.mod_root],
        tools = [formatter.all_files],
        outputs = [out],
        executable = ctx.executable._tool,
        arguments = [args],
        mnemonic = "RustLayerMod",
    )
    return [DefaultInfo(files = depset([out]))]

_promote_mod_rs = rule(
    implementation = _promote_mod_rs_impl,
    toolchains = [_RUSTFMT],
    attrs = {
        "mod_root": attr.label(allow_single_file = [".rs"], mandatory = True),
        "_tool": attr.label(
            default = Label("//bazel/rust_layer:rust_layer_tool"),
            executable = True,
            cfg = "exec",
        ),
    },
)

def _layer_root_impl(ctx):
    out = ctx.actions.declare_file(ctx.attr.name + ".rs")
    mod_rel = _rel_to_pkg(ctx, ctx.file.mod_root)

    lines = [
        "#![allow(dead_code, unused_imports)]",
        "extern crate alloc;",
        "",
    ]
    for mod_name, crate_name in ctx.attr.layer_deps.items():
        lines.append("pub(crate) use {} as {};".format(crate_name, mod_name))
    if ctx.attr.layer_deps:
        lines.append("")
    lines.extend([
        '#[path = "{}"]'.format(mod_rel),
        "pub mod {};".format(ctx.attr.mod_name),
        "pub use {}::*;".format(ctx.attr.mod_name),
        "",
    ])
    lines.extend(ctx.attr.extra_items)
    if ctx.attr.extra_items:
        lines.append("")
    ctx.actions.write(output = out, content = "\n".join(lines))
    return [DefaultInfo(files = depset([out]))]

_layer_root = rule(
    implementation = _layer_root_impl,
    attrs = {
        "mod_name": attr.string(mandatory = True),
        "mod_root": attr.label(allow_single_file = [".rs"], mandatory = True),
        "layer_deps": attr.string_dict(default = {}),
        "extra_items": attr.string_list(default = []),
    },
)

def _facade_lib_rs_impl(ctx):
    lib_rel = _rel_to_pkg(ctx, ctx.file.lib_root)
    slash = lib_rel.rfind("/")
    dir_prefix = lib_rel[:slash + 1] if slash >= 0 else ""
    out_name = dir_prefix + ctx.attr.name + ".rs" if ctx.attr.strip_mods else lib_rel
    out = ctx.actions.declare_file(out_name)
    args = ctx.actions.args()
    args.add("facade")
    args.add(ctx.file.lib_root)
    args.add(out)
    for mod_name, crate_name in ctx.attr.layer_deps.items():
        args.add("--map", "{}={}".format(mod_name, crate_name))
    for item in ctx.attr.extra_reexports:
        args.add("--reexport", item)
    for mod_name in ctx.attr.strip_mods:
        args.add("--strip-mod", mod_name)
    ctx.actions.run(
        inputs = [ctx.file.lib_root],
        outputs = [out],
        executable = ctx.executable._tool,
        arguments = [args],
        mnemonic = "RustLayerFacade",
    )
    return [DefaultInfo(files = depset([out]))]

_facade_lib_rs = rule(
    implementation = _facade_lib_rs_impl,
    attrs = {
        "lib_root": attr.label(allow_single_file = [".rs"], mandatory = True),
        "layer_deps": attr.string_dict(mandatory = True),
        "extra_reexports": attr.string_list(default = []),
        "strip_mods": attr.string_list(default = []),
        "_tool": attr.label(
            default = Label("//bazel/rust_layer:rust_layer_tool"),
            executable = True,
            cfg = "exec",
        ),
    },
)

def rust_layer(
        name,
        mod_name,
        mod_root,
        srcs,
        promote_srcs = [],
        layer_deps = {},
        extra_items = [],
        deps = [],
        **kwargs):
    """Define a private Bazel rust_library for a submodule of a Rust crate."""
    promoted_targets = []
    promoted_set = {mod_root: True}
    all_promote = [mod_root] + [s for s in promote_srcs if s != mod_root]
    for i, src in enumerate(all_promote):
        promoted_set[src] = True
        target = "_{}_mod".format(name) if i == 0 else "_{}_promote_{}".format(name, i)
        _promote_mod_rs(
            name = target,
            mod_root = src,
        )
        promoted_targets.append(":" + target)
    root_target = "_" + name + "_root"
    _layer_root(
        name = root_target,
        mod_name = mod_name,
        mod_root = mod_root,
        layer_deps = layer_deps,
        extra_items = extra_items,
    )
    filtered_srcs = [s for s in srcs if s not in promoted_set]
    rust_library(
        name = name,
        srcs = filtered_srcs + promoted_targets + [":" + root_target],
        crate_root = ":" + root_target,
        deps = deps,
        visibility = ["//visibility:private"],
        **kwargs
    )

def rust_layer_facade(
        name,
        lib_root,
        srcs,
        layer_deps,
        extra_reexports = [],
        deps = [],
        **kwargs):
    """Define the public facade rust_library that re-exports split rust_layer crates."""
    facade_target = "_" + name + "_lib"
    _facade_lib_rs(
        name = facade_target,
        lib_root = lib_root,
        layer_deps = layer_deps,
        extra_reexports = extra_reexports,
    )
    filtered_srcs = [s for s in srcs if s != lib_root]
    rust_library(
        name = name,
        srcs = filtered_srcs + [":" + facade_target],
        crate_root = ":" + facade_target,
        deps = deps,
        **kwargs
    )

def rust_layer_facade_test(
        name,
        lib_root,
        srcs,
        layer_deps,
        extra_reexports = [],
        strip_mods = [],
        deps = [],
        **kwargs):
    """Define a rust_test for the facade layer against prebuilt rust_layer crates."""
    facade_target = "_" + name + "_lib"
    _facade_lib_rs(
        name = facade_target,
        lib_root = lib_root,
        layer_deps = layer_deps,
        extra_reexports = extra_reexports,
        strip_mods = strip_mods,
    )
    filtered_srcs = [s for s in srcs if s != lib_root]
    rust_test(
        name = name,
        srcs = filtered_srcs + [":" + facade_target],
        crate_root = ":" + facade_target,
        deps = deps,
        **kwargs
    )
