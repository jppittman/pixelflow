// build.rs

/// This build script determines which display driver to use based on:
/// 1. DISPLAY_DRIVER environment variable (highest priority)
/// 2. Enabled Cargo features (display_cocoa, display_x11)
/// 3. Target OS defaults (fallback)
///
/// It emits cfg flags for conditional compilation and handles platform-specific setup.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=assets/icons/icon.icns");
    println!("cargo:rerun-if-env-changed=DISPLAY_DRIVER");

    // Declare custom cfg names to avoid warnings
    println!("cargo::rustc-check-cfg=cfg(use_cocoa_display)");
    println!("cargo::rustc-check-cfg=cfg(use_x11_display)");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS")
        .expect("CARGO_CFG_TARGET_OS is not set, cannot determine target platform.");

    // Determine which display driver to use
    let display_driver = determine_display_driver(&target_os);

    // Emit appropriate cfg flag for the selected display driver
    match display_driver.as_str() {
        "cocoa" => {
            println!("cargo:rustc-cfg=use_cocoa_display");
            println!("cargo:warning=Building with Cocoa display driver");
        }
        "x11" => {
            println!("cargo:rustc-cfg=use_x11_display");
            println!("cargo:warning=Building with X11 display driver");
            // Probe for X11 libraries using pkg-config
            let required_libs = ["x11"];
            for lib in required_libs {
                if let Err(e) = pkg_config::probe_library(lib) {
                    eprintln!("Warning: Failed to find library `{}`: {}", lib, e);
                    eprintln!("X11 display driver may not work correctly.");
                }
            }
        }
        _ => {
            panic!("Unknown display driver: {}", display_driver);
        }
    }
}

/// Determines which display driver to use based on environment and features
fn determine_display_driver(target_os: &str) -> String {
    // 1. Check DISPLAY_DRIVER environment variable (highest priority)
    if let Ok(driver) = std::env::var("DISPLAY_DRIVER") {
        let driver_lower = driver.to_lowercase();
        match driver_lower.as_str() {
            "cocoa" | "x11" => {
                println!(
                    "cargo:warning=Using display driver from DISPLAY_DRIVER env: {}",
                    driver_lower
                );
                return driver_lower;
            }
            _ => {
                panic!(
                    "Invalid DISPLAY_DRIVER value: '{}'. Must be one of: cocoa, x11",
                    driver
                );
            }
        }
    }

    // 2. Check which display features are enabled
    let has_cocoa =
        cfg!(feature = "display_cocoa") || std::env::var("CARGO_FEATURE_DISPLAY_COCOA").is_ok();
    let has_x11 =
        cfg!(feature = "display_x11") || std::env::var("CARGO_FEATURE_DISPLAY_X11").is_ok();

    // If a specific feature is enabled, use it
    if has_x11 {
        return "x11".to_string();
    }
    if has_cocoa {
        return "cocoa".to_string();
    }

    // 3. Fall back to sensible platform defaults
    match target_os {
        "macos" => "cocoa".to_string(),
        "linux" => "x11".to_string(),
        _ => panic!(
            "Unsupported target OS '{}': no display driver available.",
            target_os
        ),
    }
}
