//! Offline Metal driver. The loader consumes the library and archive together.
use super::super::*;
use crate::codegen::{backend::Backend, msl};
pub(crate) type Code = (&'static [u8], &'static [u8], [u32; 2], u32);
#[derive(Clone, Copy)]
pub struct Metal(pub(super) ObjectArch);
impl Driver for Metal {
    fn link(
        self,
        Input { selections, sort }: &mut Input<'_>,
        image: &mut Image,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut metal = |target: msl::Metal| -> Result<_, Box<dyn std::error::Error>> {
            let linked = msl::Linked::new(selections.kernel, &target, Some(&mut Vec::new()))?;
            let (source, grid) = selections.emit(&linked, msl::TILE, linked.search_model())?;
            package(self.0, &source, grid.dispatch_geometry())
        };
        let (plane, surface) = match sort {
            Sort::Real => (metal(msl::Metal::indices())?, None),
            Sort::Word => (
                metal(msl::Metal::words())?,
                Some(metal(msl::Metal {
                    destination: msl::Destination::Texture,
                    ..msl::Metal::words()
                })?),
            ),
            Sort::Mask => {
                return Err("a predicate must select an output value before tabulation".into());
            }
        };

        let surface = match surface {
            Some(code) => quote!(Some(#code)),
            None => quote!(None),
        };
        image
            .entries
            .extend(quote!(, device: Some((#plane, #surface))));
        Ok(())
    }
}

use std::{
    fs, io,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

fn run(command: &mut Command) -> io::Result<Vec<u8>> {
    let output = command
        .output()
        .map_err(|e| io::Error::other(format!("{command:?}: {e}")))?;
    if !output.status.success() {
        return Err(io::Error::other(format!(
            "{command:?} failed ({}): {}{}",
            output.status,
            String::from_utf8_lossy(&output.stderr),
            String::from_utf8_lossy(&output.stdout)
        )));
    }
    Ok(output.stdout)
}

fn tools() -> io::Result<PathBuf> {
    let result =
        run(Command::new("/usr/bin/xcrun").args(["--sdk", "macosx", "--find", "metallib"]))?;
    let path = std::str::from_utf8(&result)
        .map_err(io::Error::other)?
        .trim();
    Path::new(path)
        .parent()
        .map(Path::to_owned)
        .ok_or_else(|| io::Error::other("missing Metal toolchain directory"))
}

// The descriptor is the offline counterpart of the driver's single compute
// entry. The translator packages all supported GPU slices for this target.
const PIPELINE: &str = r#"{
    "libraries":{"paths":[{"label":"field","path":"./field.metallib"}]},
    "pipelines":{"compute_pipelines":[{"compute_function":"alias:field#collapse"}]}
}"#;

fn binaries(arch: ObjectArch, dir: &Path, source: &str) -> io::Result<(Vec<u8>, Vec<u8>)> {
    let bin = tools()?;
    let sdk = run(Command::new("/usr/bin/xcrun").args(["--sdk", "macosx", "--show-sdk-path"]))?;
    let sdk = std::str::from_utf8(&sdk).map_err(io::Error::other)?.trim();
    let tool = |name: &str| {
        let mut cmd = Command::new(bin.join(name));
        cmd.current_dir(dir).env("SDKROOT", sdk);
        cmd
    };
    fs::write(dir.join("field.metal"), source)?;
    fs::write(dir.join("field.mtlp-json"), PIPELINE)?;
    let mut translator = tool("metal-tt");
    // The SDK's minor version is not the deployment minimum. Target the
    // base release of its macOS generation. A newer minimum excludes earlier
    // point releases, and an older generation can select an incompatible
    // native translator plugin even for the same GPU and pipeline key.
    let sdk_version =
        run(Command::new("/usr/bin/xcrun").args(["--sdk", "macosx", "--show-sdk-version"]))?;
    let major = std::str::from_utf8(&sdk_version)
        .map_err(io::Error::other)?
        .trim()
        .split('.')
        .next()
        .expect("split yields at least one component")
        .parse::<u32>()
        .map_err(io::Error::other)?;
    let mut config = tool("metal-config");
    let generation = match arch {
        ObjectArch::AArch64 => {
            config.arg("--gpu-family=apple7");
            major
        }
        ObjectArch::X86_64 => major.min(26), // Last macOS generation targeting Intel Macs.
    };
    let floor = format!("{generation}.0");
    let families = run(config.args(["--native-archs-supported=macos", &floor]))?;
    let families = std::str::from_utf8(&families).map_err(io::Error::other)?;
    let targets: Vec<_> = families
        .split_whitespace()
        .filter(|id| match arch {
            ObjectArch::AArch64 => true,
            ObjectArch::X86_64 => !id.starts_with("applegpu_"),
        })
        .collect();
    if targets.is_empty() {
        return Err(io::Error::other(format!(
            "no Metal GPU slices for {arch:?}"
        )));
    }
    for &id in &targets {
        translator.args(["-arch", id]);
    }
    // Generate AIR and native slices for the same platform version.
    let archive_target = format!("air64-apple-macos{floor}");
    run(tool("metal").args([
        "-target",
        &archive_target,
        "-c",
        "field.metal",
        "-o",
        "field.air",
    ]))?;
    run(tool("metallib").args(["field.air", "-o", "field.metallib"]))?;
    run(translator.args([
        "-target",
        &archive_target,
        "field.metallib",
        "field.mtlp-json",
        "-o",
        "field.binary.metallib",
    ]))?;
    let slices = run(tool("metal-lipo").args(["-archs", "field.binary.metallib"]))?;
    let slices = std::str::from_utf8(&slices).map_err(io::Error::other)?;
    for id in targets {
        if !slices.split_whitespace().any(|arch| arch == id) {
            return Err(io::Error::other(format!(
                "Metal archive omitted {id}: {slices}"
            )));
        }
    }
    let library = fs::read(dir.join("field.metallib"))?;
    let archive = fs::read(dir.join("field.binary.metallib"))?;
    if !library.starts_with(b"MTLB") || archive.is_empty() || archive == library {
        return Err(io::Error::other(
            "invalid Metal library or missing GPU archive",
        ));
    }
    Ok((library, archive))
}

fn package(
    arch: ObjectArch,
    source: &str,
    ([x, y], lanes): ([u32; 2], u32),
) -> Result<TokenStream, Box<dyn std::error::Error>> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "pixelflow-metal-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir)?;
    let result = binaries(arch, &dir, source);
    fs::remove_dir_all(&dir)?;
    let (library, archive) = result?;
    let library = Literal::byte_string(&library);
    let archive = Literal::byte_string(&archive);
    Ok(quote!((#library,#archive,[#x,#y],#lanes)))
}
