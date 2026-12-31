fn main() {
    println!("cargo:rerun-if-changed=../MODULE.bazel");
    if std::path::Path::new("../MODULE.bazel")
        .try_exists()
        .expect("check for the PixelFlow Bazel module")
    {
        println!(
            "cargo:warning=Direct Cargo builds of PixelFlow reuse less cache across worktrees. \
             Please use Bazel for supported targets (bazel build //:pixelflow_codegen). See BAZEL.md."
        );
    }

    #[cfg(feature = "metal")]
    if std::env::var("CARGO_CFG_TARGET_OS").expect("Cargo target OS") == "macos" {
        println!("cargo:rerun-if-changed=src/codegen/metal/device.m");
        cc::Build::new()
            .file("src/codegen/metal/device.m")
            .flag("-fobjc-arc")
            .compile("pf_metal");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=IOSurface");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
}
