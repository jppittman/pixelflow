fn main() {
    #[cfg(feature = "metal")]
    if std::env::var("CARGO_CFG_TARGET_OS").expect("Cargo target OS") == "macos" {
        println!("cargo:rerun-if-changed=src/metal/device.m");
        cc::Build::new()
            .file("src/metal/device.m")
            .flag("-fobjc-arc")
            .compile("pf_metal");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=IOSurface");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
}
