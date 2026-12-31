//! End-to-end integration tests for the `pfc` standalone `.pf` AOT compiler CLI.
//!
//! Exercises:
//! 1. Cross-format `.o` emission (`--emit obj --format elf --arch x86_64`)
//!    producing a valid `\x7fELF` relocatable object.
//! 2. Cross-format and cross-arch `--emit shared` validation.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use pixelflow::__private::linker::{ObjectArch, ObjectFormat};

fn host_format() -> ObjectFormat {
    match std::env::consts::OS {
        "macos" => ObjectFormat::MachO,
        _ => ObjectFormat::Elf,
    }
}

fn host_arch() -> ObjectArch {
    match std::env::consts::ARCH {
        "aarch64" => ObjectArch::AArch64,
        _ => ObjectArch::X86_64,
    }
}

fn shared_ext(format: ObjectFormat) -> &'static str {
    match format {
        ObjectFormat::MachO => "dylib",
        ObjectFormat::Elf => "so",
    }
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("pfc_e2e_{label}_{pid}_{id}"));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_dir_all(&self.path) {
            eprintln!("failed to clean up temp dir {}: {err}", self.path.display());
        }
    }
}

const RING_PF: &str = r#"
pub fn ring(cx: f32, cy: f32, r: f32) -> f32 {
    let dx = X - cx;
    let dy = Y - cy;
    ((dx * dx + dy * dy).sqrt() - r).abs()
}
"#;

#[test]
fn emit_obj_elf_x86_64_produces_valid_elf_header() {
    let dir = TempDir::new("elf_x86_64");
    let pf_path = dir.path.join("ring.pf");
    let obj_path = dir.path.join("ring.o");
    std::fs::write(&pf_path, RING_PF).expect("write ring.pf");

    let output = Command::new(env!("CARGO_BIN_EXE_pfc"))
        .arg(&pf_path)
        .arg("--emit")
        .arg("obj")
        .arg("--format")
        .arg("elf")
        .arg("--arch")
        .arg("x86_64")
        .arg("--extent")
        .arg("16x8")
        .arg("-o")
        .arg(&obj_path)
        .output()
        .expect("invoke pfc");
    assert!(
        output.status.success(),
        "pfc --emit obj --format elf --arch x86_64 failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let bytes = std::fs::read(&obj_path).expect("read ring.o");
    assert!(bytes.len() >= 64, "ELF object unexpectedly small");
    assert_eq!(&bytes[0..4], b"\x7fELF", "expected ELF64 magic header");
}

#[test]
fn emit_shared_links_requested_arch_or_refuses_loudly() {
    let dir = TempDir::new("shared_arch_check");
    let pf_path = dir.path.join("ring.pf");
    std::fs::write(&pf_path, RING_PF).expect("write ring.pf");

    // 1. Cross-format `--emit shared` must always fail loudly and never emit a bogus library.
    let foreign_format = match host_format() {
        ObjectFormat::MachO => "elf",
        ObjectFormat::Elf => "macho",
    };
    let bad_out = dir.path.join("libforeign.out");
    let output = Command::new(env!("CARGO_BIN_EXE_pfc"))
        .arg(&pf_path)
        .arg("--emit")
        .arg("shared")
        .arg("--format")
        .arg(foreign_format)
        .arg("--extent")
        .arg("8x8")
        .arg("-o")
        .arg(&bad_out)
        .output()
        .expect("invoke pfc");
    assert!(
        !output.status.success(),
        "cross-format --emit shared must fail loudly"
    );
    assert!(
        !bad_out.exists(),
        "failed --emit shared must not leave an output file behind"
    );

    // 2. Cross-architecture `--emit shared` on host format:
    //    - On Mach-O (macOS), Apple `cc -dynamiclib -arch <arch>` links a real library of the
    //      requested architecture (never an empty host-arch dylib).
    //    - On ELF (Linux), host `cc` cannot link a foreign arch and must fail loudly.
    let other_arch = match host_arch() {
        ObjectArch::AArch64 => "x86_64",
        ObjectArch::X86_64 => "aarch64",
    };
    let cross_out = dir
        .path
        .join(format!("libcross.{}", shared_ext(host_format())));
    let output = Command::new(env!("CARGO_BIN_EXE_pfc"))
        .arg(&pf_path)
        .arg("--emit")
        .arg("shared")
        .arg("--arch")
        .arg(other_arch)
        .arg("--extent")
        .arg("8x8")
        .arg("-o")
        .arg(&cross_out)
        .output()
        .expect("invoke pfc cross-arch shared");

    match host_format() {
        ObjectFormat::MachO => {
            assert!(
                output.status.success(),
                "macOS --emit shared --arch {other_arch} failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let bytes = std::fs::read(&cross_out).expect("read cross-arch Mach-O dylib");
            assert!(bytes.len() >= 32);
            let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
            let cputype = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
            assert_eq!(magic, 0xfeed_facf, "expected 64-bit Mach-O magic");
            let expected_cputype = match other_arch {
                "x86_64" => 0x0100_0007u32,  // CPU_TYPE_X86_64
                "aarch64" => 0x0100_000Cu32, // CPU_TYPE_ARM64
                _ => unreachable!(),
            };
            assert_eq!(
                cputype, expected_cputype,
                "linked Mach-O dylib must match requested --arch {other_arch}"
            );
        }
        ObjectFormat::Elf => {
            assert!(
                !output.status.success(),
                "cross-arch ELF --emit shared must fail loudly on host cc"
            );
            assert!(!cross_out.exists());
        }
    }
}
