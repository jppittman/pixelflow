"""Pinned registry sources for native and threaded WASI applications."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")

def _labels(names):
    return ["@pf_" + name + "//:lib" for name in names]

def _crate(name, version, checksum, edition, features = [], deps = [], macros = [], build_deps = [], build = False, proc_macro = False, repo_name = None):
    crate = name.replace("-", "_")
    archive = name + "-" + version
    rule = "rust_proc_macro" if proc_macro else "rust_library"
    content = 'load("@rules_rust//rust:defs.bzl", "' + rule + '")\n'
    if build:
        content += """
load("@rules_rust//cargo:defs.bzl", "cargo_build_script")
cargo_build_script(
    name = "build_script",
    srcs = glob(["*.rs"]),
    crate_root = "build.rs",
    data = glob(["src/**", "build/**", "Cargo.toml"], allow_empty = True),
    edition = {edition},
    crate_features = {features},
    pkg_name = {name},
    version = {version},
    deps = {deps},
)
""".format(edition = repr(edition), features = features, name = repr(name), version = repr(version), deps = _labels(build_deps))
    content += """
{rule}(
    name = "lib",
    crate_name = {crate},
    srcs = glob(["src/**/*.rs"]),
    compile_data = glob(["src/**", "*.md", "Cargo.toml"], allow_empty = True),
    crate_root = "src/lib.rs",
    edition = {edition},
    crate_features = {features},
    version = {version},
    deps = {deps},
    proc_macro_deps = {macros},
    rustc_flags = {flags},
    visibility = ["//visibility:public"],
)
""".format(
        rule = rule,
        crate = repr(crate),
        edition = repr(edition),
        features = features,
        version = repr(version),
        deps = _labels(deps) + ([":build_script"] if build else []),
        macros = _labels(macros),
        flags = ["--cap-lints=warn"] if name == "serde_core" else [],
    )
    http_archive(
        name = "pf_" + (repo_name or crate),
        urls = ["https://static.crates.io/crates/" + name + "/" + archive + ".crate"],
        sha256 = checksum,
        strip_prefix = archive,
        type = "tar.gz",
        build_file_content = content,
    )

def _pinned(_ctx):
    _crate("adler2", "2.0.1", "320119579fcad9c21884f5c4861d16174d0e06250625266f50fe6898340abefa", "2021")
    _crate("anyhow", "1.0.104", "330a5ed07fa54e4702c9d6c4174f74427fc0ef6e214bbd677ae50a5099946470", "2021", features = ["default", "std"], build = True)
    _crate("arrayref", "0.3.9", "76a2e8124351fda1ef8aaaa3bbd7ebbcb486bbcd4225aca0aa0d84bb2db8fecb", "2015")
    _crate("arrayvec", "0.7.9", "47a64a0fd06e123e9e3cf3ad01432af17dcab8185e8023edcf184fe696f9675d", "2018")
    _crate("autocfg", "1.5.0", "c08606f8c3cbf4ce6ec8e28fb0014a2c086708fe954eaa885384a6165172e7e8", "2015")
    _crate("bitflags", "2.11.0", "843867be96c8daad0d758b57df9392b6d8d271134fce549de6ce169ff98a92af", "2021", features = ["serde", "serde_core"], deps = ["serde_core"])
    _crate("bytemuck", "1.25.2", "95832e849adfb21180ccb6826a99da14e5d266ae5c2e668e1602cf234f153797", "2018")
    _crate("cfg-if", "1.0.5", "4e7648175b45a9a48536d676f68d918270699102aa8dab5496df06904c914600", "2018")
    _crate("crc32fast", "1.5.0", "9481c1c90cbf2ac953f07c8d4a58aa3945c425b7185c9154d67a65e4230da511", "2021", deps = ["cfg_if"], build = True)
    _crate("data-url", "0.3.2", "be1e0bca6c3637f992fc1cc7cbc52a78c1ef6db076dbf1059c4323d6a2048376", "2018", features = ["alloc", "default", "std"])
    _crate("enum_dispatch", "0.3.13", "aa18ce2bc66555b3218614519ac839ddb759a7d6720732f979ef8d13be147ecd", "2018", deps = ["once_cell", "proc_macro2", "quote", "syn"], proc_macro = True)
    _crate("equivalent", "1.0.2", "877a4ace8713b0bcf2a4e7eec82529c029f1d0619886d18145fea96c3ffe5c0f", "2015")
    _crate("euclid", "0.22.14", "f1a05365e3b1c6d1650318537c7460c6923f1abdd272ad6842baa2b509957a06", "2021", features = ["std"], deps = ["num_traits"])
    _crate("filtra_types", "0.1.1", "41f1c187a92e1ee39a2e70ca7c569d53302c13ed721cce8deefe834595263d9f", "2024")
    _crate("float-cmp", "0.9.0", "98de4bbd547a563b716d8dfa9aad1cb19bfab00f4fa09a6a4ed21dbcf44ce9c4", "2018", features = ["std"])
    # Keep Cargo's distinct hashbrown versions for object, indexmap and the IR.
    _crate("foldhash", "0.1.5", "d9c4f5dac5e15c24eb999c26181a6ca40b39fe946cbe4c263c7209467bc83af2", "2021", repo_name = "foldhash_01")
    _crate("foldhash", "0.2.0", "77ce24cb58228fbb8aa041425bb1050850ac19177686ea6e0f41a70416f56fdb", "2021")
    _crate("hashbrown", "0.15.5", "9229cfe53dfd69f0609a49f65461bd93001ea1ef889cd5529dd176593f5338a1", "2021", features = ["default-hasher"], deps = ["foldhash_01"], repo_name = "hashbrown_015")
    _crate("hashbrown", "0.16.1", "841d1cc9bed7f9236f321df977030373f4a4163ae1a7dbfe1a51a2c1a51d9100", "2021", features = ["default-hasher"], deps = ["foldhash"])
    _crate("hashbrown", "0.17.1", "ed5909b6e89a2db4456e54cd5f673791d7eca6732202bbf2a9cc504fe2f9b84a", "2024", repo_name = "hashbrown_017")
    _crate("imagesize", "0.15.0", "65b27460c2c92b037f3f94c538ed9a3342f3fdf923606781629ccb35f82d042a", "2021", features = ["aesprite", "astc", "atc", "bmp", "dds", "default", "eac", "etc2", "exr", "farbfeld", "gif", "hdr", "heif", "ico", "ilbm", "jpeg", "jxl", "ktx2", "mod", "png", "pnm", "psd", "pvrtc", "qoi", "tga", "tiff", "vtf", "webp"])
    _crate("indexmap", "2.14.2", "cc4e190f5d26ca7051642629da2c52fc03bde85a03197c99408dcd291734c855", "2024", deps = ["equivalent", "hashbrown_017"])
    _crate("itoa", "1.0.15", "4a5f13b858c8d314ee3e8f639011f7ccefe71f97f96e50151fb991f267928e2c", "2018")
    _crate("kurbo", "0.13.2", "d81955189231c3ba88324091588384f55ff31b2b651958892675a852cc0237ed", "2024", features = ["default", "std"], deps = ["arrayvec", "euclid", "polycool", "smallvec"])
    _crate("leb128fmt", "0.1.0", "09edd9e8b54e49e587e4f6295a7d29c3ea94d469cb40ab8ca70b288248a81db2", "2021")
    _crate("libc", "0.2.183", "b5b646652bf6661599e1da8901b3b9522896f01e736bad5f723fe7a3a27f899d", "2021", features = ["default", "std"], build = True)
    _crate("libm", "0.2.15", "f9fbbcab51052fe104eb5e5d351cf728d30a5be1fe14d9be8a3b097481fb97de", "2021", features = ["arch", "default"], build = True)
    _crate("log", "0.4.27", "13dc2df351e3202783a1fe0d44375f7295ffb4049267b0f3018346dc122a1d94", "2021", features = ["std"])
    _crate("memchr", "2.7.4", "78ca9ab1a0babb1e7d5695e3530886289c18cf2f87ec19a575a0abdce112e3a3", "2021", features = ["alloc", "std"])
    _crate("miniz_oxide", "0.8.9", "1fa76a2c86f704bdb222d66965fb3d63269ce38518b83cb0575fca855ebb6316", "2021", features = ["default", "with-alloc"], deps = ["adler2"])
    _crate("num-traits", "0.2.19", "071dfc062690e90b734c0b2273ce72ad0ffa95f0c74596bc250dcfd960262841", "2021", features = ["std"], build_deps = ["autocfg"], build = True)
    _crate("object", "0.37.3", "ff76201f031d8863c38aa7f905eca4f53abbfa15f609db4277d44cd8938f33fe", "2018", features = ["elf", "macho", "write_core"], deps = ["crc32fast", "hashbrown_015", "indexmap", "memchr"], build = True)
    _crate("once_cell", "1.21.4", "9f7c3e4beb33f85d45ae3e3a1792185706c8e16d043238c593331cc7cd313b50", "2021", features = ["alloc", "default", "race", "std"])
    _crate("pico-args", "0.5.0", "5be167a7af36ee22fe3115051bc51f6e6c7054c9348e28deb4f49bd6f705a315", "2018", features = ["default", "eq-separator"])
    _crate("pkg-config", "0.3.32", "7edddbd0b52d732b21ad9a5fab5c704c14cd949e5e9a1ec5929a24fded1b904c", "2018")
    _crate("polycool", "0.4.0", "50596ddc09eb5ad5f75cacd40209568e66df71baf86e1499a0e99c4cff12a5a6", "2024", features = ["std"], deps = ["arrayvec"])
    _crate("proc-macro2", "1.0.95", "02b3e5e68a3a1a02aad3ec490a98007cbc13c37cbe84a3cd7b8e406d76e7f778", "2021", features = ["default", "proc-macro"], deps = ["unicode_ident"], build = True)
    _crate("quote", "1.0.47", "1fbf4db142a473a8d80c26bbf18454ed458bf8d26c8219c331daecfdbd079001", "2021", features = ["default", "proc-macro"], deps = ["proc_macro2"], build = True)
    _crate("roxmltree", "0.21.3", "4a9cd7b33b8883867a277a43930e18c9ba8a6e0c4950fddc95e4bab50609787a", "2021", features = ["default", "positions", "std"], deps = ["memchr"])
    _crate("rustc-hash", "2.1.3", "6b1e7f9a428571be2dc5bc0505c13fb6bf936822b894ec87abf8a08a4e51742d", "2021", features = ["std"])
    _crate("serde", "1.0.228", "9a8e94ea7f378bd32cbbd37198a4a91436180c5bb472411e48b5ec2e2124ae9e", "2021", features = ["default", "derive", "serde_derive", "std"], deps = ["serde_core"], macros = ["serde_derive"], build = True)
    _crate("serde_core", "1.0.228", "41d385c7d4ca58e59fc732af25c3983b67ac852c1a25000afe1175de458b67ad", "2021", features = ["result", "std"], build = True)
    _crate("serde_derive", "1.0.228", "d540f220d3187173da220f885ab66608367b6574e925011a9353e4badda91d79", "2021", features = ["default"], deps = ["proc_macro2", "quote", "syn"], proc_macro = True)
    _crate("serde_json", "1.0.157", "debc07d7854b58dfc9e9b75c1ed833dbc8fa7e5a1458fc0c7e33d217567eb9cc", "2021", features = ["default", "std"], deps = ["itoa", "memchr", "serde_core", "zmij"], build = True)
    _crate("simplecss", "0.2.2", "7a9c6883ca9c3c7c90e888de77b7a5c849c779d25d74a1269b0218b14e8b136c", "2021", features = ["default", "std"], deps = ["log"])
    _crate("siphasher", "1.0.5", "54b968a05db2b6e4775083dace666558c5ebb5fce602385006c48dfe8d68454e", "2018", features = ["default", "std"])
    _crate("smallvec", "1.16.6", "3244542535d5de959d90ec55d1b5ff0fd2bb7b1310223907d5f11932847f7b59", "2018", features = ["const_generics", "const_new"])
    _crate("strict-num", "0.1.1", "6637bab7722d379c8b41ba849228d680cc12d0a45ba1fa2b48f2a30577a06731", "2018", features = ["approx-eq", "default", "float-cmp"], deps = ["float_cmp"])
    _crate("svgtypes", "0.16.2", "9f12b12995e3638c70618c1facb1ce65302f6a6f706b675f07c58a5d7391120e", "2024", features = ["default", "std"], deps = ["kurbo", "siphasher"])
    _crate("syn", "2.0.101", "8ce2b7fc941b3a24138a0a7cf8e858bfc6a992e7978a068a5c760deb0ed43caf", "2021", features = ["clone-impls", "default", "derive", "extra-traits", "full", "parsing", "printing", "proc-macro"], deps = ["proc_macro2", "quote", "unicode_ident"])
    _crate("tiny-skia-path", "0.12.0", "edca365c3faccca67d06593c5980fa6c57687de727a03131735bb85f01fdeeb9", "2021", features = ["default", "std"], deps = ["arrayref", "bytemuck", "strict_num"])
    _crate("unicode-ident", "1.0.18", "5a5f39404a5da50712a4c1eecf25e90dd62b613502b7e925fd4e4d19b5c96512", "2018")
    _crate("usvg", "0.51.0", "df9fda038c83cfdaa2e872e0ca3256df6e5c31961285e316e642520c66d72074", "2024", deps = ["data_url", "filtra_types", "imagesize", "kurbo", "log", "pico_args", "roxmltree", "simplecss", "siphasher", "strict_num", "svgtypes", "tiny_skia_path"])
    _crate("wasm-encoder", "0.240.0", "06d642d8c5ecc083aafe9ceb32809276a304547a3a6eeecceb5d8152598bc71f", "2021", deps = ["leb128fmt"], build = True)
    _crate("x11", "2.21.0", "502da5464ccd04011667b11c435cb992822c2c0dbde1770c988480d312a0db2e", "2021", deps = ["libc"], build_deps = ["pkg_config"], build = True)
    _crate("zmij", "1.0.23", "29666d0abbfad1e3dc4dcf6144730dd3a3ab225bbbdac83319345b1b44ccfc1b", "2021", build = True)

crates = module_extension(implementation = _pinned)
