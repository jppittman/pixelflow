//! Standalone ahead-of-time compiler CLI for PixelFlow (`.pf`) sources.
//!
//! Wires `pixelflow-frontend` directly into `pixelflow-codegen::linker`
//! (`v1alpha4`) to emit native relocatable `.o` objects or linked
//! `.dylib`/`.so` shared libraries without touching Rust's proc-macro runtime.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};

use pixelflow::__private::aot;
use pixelflow::__private::frontend::{
    CompiledEntry, CompiledModule, EntryOutput, UniformKind, compile_pf_source, macro_tier,
};
use pixelflow::__private::linker::{
    ExportBinding, ObjectArch, ObjectFormat, ObjectTarget, ObjectUnit, UniformSort,
    link_shared_object, param_bindings_for_kernel, write_object,
};

const USAGE: &str = "\
Usage: pfc <input.pf> -o <output> --extent <W>x<H> [OPTIONS]

Options:
  -o, --output <path>        Output file path (.o, .dylib, or .so)
  --extent <W>x<H>           Lattice extent specialization (e.g. 16x8)
  --emit <obj|shared>        Artifact kind to emit (default: obj)
  --format <macho|elf>       Object container format (default: host)
  --arch <aarch64|x86_64>    Target 64-bit architecture (default: host)
  --no-ir                    Emit native units without embedded WireIr (default)
  --embed-ir                 Keep WireIr for further inlining
  -h, --help                 Print this help message";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EmitKind {
    Obj,
    Shared,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IrMode {
    Embed,
    Opaque,
}

#[derive(Debug)]
struct CliArgs {
    input: PathBuf,
    output: PathBuf,
    extent: [u32; 2],
    emit: EmitKind,
    format: ObjectFormat,
    arch: ObjectArch,
    ir_mode: IrMode,
}

enum ParseOutcome {
    Run(CliArgs),
    Help,
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let args = match parse_args(&raw_args) {
        Ok(ParseOutcome::Help) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Ok(ParseOutcome::Run(args)) => args,
        Err(err) => {
            eprintln!("pfc: {err}\n\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };

    if let Err(err) = run(&args) {
        eprintln!("pfc: {err}");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}

fn run(args: &CliArgs) -> Result<(), String> {
    let source = fs::read_to_string(&args.input)
        .map_err(|e| format!("failed to read `{}`: {e}", args.input.display()))?;

    let module = compile_pf_source(&source, macro_tier())
        .map_err(|e| format!("failed to compile `{}`: {e}", args.input.display()))?;

    let units = compile_module_units(&module, args)?;
    let target = ObjectTarget {
        format: args.format,
        arch: args.arch,
    };

    match args.emit {
        EmitKind::Obj => write_object(&args.output, target, &units)
            .map_err(|e| format!("failed to emit object `{}`: {e}", args.output.display())),
        EmitKind::Shared => emit_shared_object(&args.output, target, &units),
    }
}

fn compile_module_units(
    module: &CompiledModule,
    args: &CliArgs,
) -> Result<Vec<ObjectUnit>, String> {
    if module.entries.is_empty() {
        return Err(String::from("input module contains no entry functions"));
    }

    let mut units = Vec::new();
    for entry in &module.entries {
        let declared = declared_uniforms(entry);
        match &entry.output {
            EntryOutput::F32(kernel) | EntryOutput::U32(kernel) => {
                let meta = EntryMeta {
                    entry_name: entry.name.clone(),
                    declared: &declared,
                };
                units.push(compile_kernel_unit(meta, kernel, args)?);
            }
            EntryOutput::Record { fields, .. } => {
                let base_name = entry.name.as_deref().unwrap_or("<closure>");
                for (field_name, kernel) in fields {
                    let meta = EntryMeta {
                        entry_name: Some(format!("{base_name}.{field_name}")),
                        declared: &declared,
                    };
                    units.push(compile_kernel_unit(meta, kernel, args)?);
                }
            }
        }
    }

    Ok(units)
}

fn declared_uniforms(entry: &CompiledEntry) -> Vec<(String, UniformSort)> {
    entry
        .uniforms
        .iter()
        .map(|u| match &u.kind {
            UniformKind::Param(name) => (name.clone(), UniformSort::Real),
            UniformKind::Count(name) => (name.clone(), UniformSort::Count),
            UniformKind::RecordField { param, field } => {
                (format!("{param}.{field}"), UniformSort::Real)
            }
        })
        .collect()
}

struct EntryMeta<'a> {
    entry_name: Option<String>,
    declared: &'a [(String, UniformSort)],
}

fn compile_kernel_unit(
    meta: EntryMeta<'_>,
    kernel: &pixelflow::__private::ir::Kernel,
    args: &CliArgs,
) -> Result<ObjectUnit, String> {
    let label = meta.entry_name.as_deref().unwrap_or("<closure>");
    let aot_artifact = pixelflow::Lattice::new(args.extent)
        .on(aot::Platform::Cpu(args.arch))
        .compile(kernel)
        .map_err(|e| format!("AOT compilation of `{label}` failed: {e}"))?;
    let params = param_bindings_for_kernel(kernel, meta.declared)
        .map_err(|e| format!("parameter binding for `{label}` failed: {e}"))?;
    let mut export = ExportBinding::anonymous().with_parameters(params);
    if let Some(name) = meta.entry_name {
        export = export.with_entry_name(name);
    }
    let entries = aot_artifact.code_entries(args.arch);

    let unit = match args.ir_mode {
        IrMode::Embed => ObjectUnit::from_static_artifact(
            aot_artifact.to_static_artifact(kernel),
            aot_artifact.digest,
            entries,
        ),
        IrMode::Opaque => ObjectUnit::opaque(
            aot_artifact.contract().clone(),
            aot_artifact.digest,
            entries,
        ),
    }
    .with_export(export);
    Ok(unit)
}

struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    fn new(prefix: &str, ext: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = env::temp_dir().join(format!("{prefix}_{pid}_{id}.{ext}"));
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_file(&self.path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            eprintln!(
                "pfc: failed to remove temp file `{}`: {err}",
                self.path.display()
            );
        }
    }
}

fn emit_shared_object(
    output: &Path,
    target: ObjectTarget,
    units: &[ObjectUnit],
) -> Result<(), String> {
    let temp_obj = TempFileGuard::new("pfc_stage", "o");
    write_object(temp_obj.path(), target, units)
        .map_err(|e| format!("failed to emit intermediate object: {e}"))?;
    link_shared_object(target, temp_obj.path(), output)
        .map_err(|e| format!("failed to link shared object `{}`: {e}", output.display()))
}

struct ArgCursor<'a> {
    args: &'a [String],
    index: usize,
}

impl<'a> ArgCursor<'a> {
    const fn new(args: &'a [String]) -> Self {
        Self { args, index: 0 }
    }

    fn next(&mut self) -> Option<&'a str> {
        let val = self.args.get(self.index).map(String::as_str)?;
        self.index += 1;
        Some(val)
    }

    fn take_value(&mut self, flag: &str, inline_val: Option<&'a str>) -> Result<&'a str, String> {
        if let Some(val) = inline_val {
            return Ok(val);
        }
        self.next()
            .ok_or_else(|| format!("missing value for `{flag}`"))
    }
}

fn set_once<T>(slot: &mut Option<T>, flag: &str, value: T) -> Result<(), String> {
    if slot.is_some() {
        return Err(format!("duplicate `{flag}` option"));
    }
    *slot = Some(value);
    Ok(())
}

fn parse_args(args: &[String]) -> Result<ParseOutcome, String> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut extent: Option<[u32; 2]> = None;
    let mut emit: Option<EmitKind> = None;
    let mut format: Option<ObjectFormat> = None;
    let mut arch: Option<ObjectArch> = None;
    let mut ir_mode: Option<IrMode> = None;

    let mut cursor = ArgCursor::new(args);
    while let Some(arg) = cursor.next() {
        let (flag, inline_val) = split_flag(arg);

        match flag {
            "-h" | "--help" => return Ok(ParseOutcome::Help),
            "--embed-ir" => {
                if inline_val.is_some() {
                    return Err(String::from("`--embed-ir` does not take a value"));
                }
                set_once(&mut ir_mode, "--embed-ir", IrMode::Embed)?;
            }
            "--no-ir" => {
                if inline_val.is_some() {
                    return Err(String::from("`--no-ir` does not take a value"));
                }
                set_once(&mut ir_mode, "--no-ir", IrMode::Opaque)?;
            }
            "-o" | "--output" => {
                let val = cursor.take_value(flag, inline_val)?;
                set_once(&mut output, "-o/--output", PathBuf::from(val))?;
            }
            "--extent" => {
                let val = cursor.take_value(flag, inline_val)?;
                set_once(&mut extent, "--extent", parse_extent(val)?)?;
            }
            "--emit" => {
                let val = cursor.take_value(flag, inline_val)?;
                set_once(&mut emit, "--emit", parse_emit(val)?)?;
            }
            "--format" => {
                let val = cursor.take_value(flag, inline_val)?;
                set_once(&mut format, "--format", parse_format(val)?)?;
            }
            "--arch" => {
                let val = cursor.take_value(flag, inline_val)?;
                set_once(&mut arch, "--arch", parse_arch(val)?)?;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option `{other}`"));
            }
            positional => {
                if input.is_some() {
                    return Err(format!("unexpected extra input `{positional}`"));
                }
                input = Some(PathBuf::from(positional));
            }
        }
    }

    let input = input.ok_or_else(|| String::from("missing required `<input.pf>` argument"))?;
    let output = output.ok_or_else(|| String::from("missing required `-o <output>` option"))?;
    let extent =
        extent.ok_or_else(|| String::from("missing required `--extent <W>x<H>` option"))?;

    Ok(ParseOutcome::Run(CliArgs {
        input,
        output,
        extent,
        emit: emit.unwrap_or(EmitKind::Obj),
        format: format.unwrap_or_else(default_format),
        arch: arch.unwrap_or_else(default_arch),
        ir_mode: ir_mode.unwrap_or(IrMode::Opaque),
    }))
}

fn default_format() -> ObjectFormat {
    match std::env::consts::OS {
        "macos" => ObjectFormat::MachO,
        _ => ObjectFormat::Elf,
    }
}

fn default_arch() -> ObjectArch {
    match std::env::consts::ARCH {
        "aarch64" => ObjectArch::AArch64,
        _ => ObjectArch::X86_64,
    }
}

fn split_flag(arg: &str) -> (&str, Option<&str>) {
    if !arg.starts_with('-') {
        return (arg, None);
    }
    match arg.split_once('=') {
        Some((flag, val)) => (flag, Some(val)),
        None => (arg, None),
    }
}

fn parse_extent(raw: &str) -> Result<[u32; 2], String> {
    let (w_str, h_str) = raw
        .split_once('x')
        .or_else(|| raw.split_once('X'))
        .ok_or_else(|| format!("invalid `--extent` `{raw}`: expected `<W>x<H>`"))?;
    let w: u32 = w_str
        .parse()
        .map_err(|_| format!("invalid extent width `{w_str}` in `{raw}`"))?;
    let h: u32 = h_str
        .parse()
        .map_err(|_| format!("invalid extent height `{h_str}` in `{raw}`"))?;
    if w == 0 || h == 0 {
        return Err(format!("extent dimensions must be non-zero, got `{raw}`"));
    }
    Ok([w, h])
}

fn parse_emit(raw: &str) -> Result<EmitKind, String> {
    match raw {
        "obj" => Ok(EmitKind::Obj),
        "shared" => Ok(EmitKind::Shared),
        _ => Err(format!(
            "invalid `--emit` `{raw}`: expected `obj` or `shared`"
        )),
    }
}

fn parse_format(raw: &str) -> Result<ObjectFormat, String> {
    match raw {
        "macho" => Ok(ObjectFormat::MachO),
        "elf" => Ok(ObjectFormat::Elf),
        _ => Err(format!(
            "invalid `--format` `{raw}`: expected `macho` or `elf`"
        )),
    }
}

fn parse_arch(raw: &str) -> Result<ObjectArch, String> {
    match raw {
        "aarch64" => Ok(ObjectArch::AArch64),
        "x86_64" => Ok(ObjectArch::X86_64),
        _ => Err(format!(
            "invalid `--arch` `{raw}`: expected `aarch64` or `x86_64`"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_strings(slice: &[&str]) -> Vec<String> {
        slice.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn parses_full_cli_flags() {
        let raw = to_strings(&[
            "ring.pf",
            "-o",
            "libring.so",
            "--extent",
            "16x8",
            "--emit",
            "shared",
            "--format",
            "elf",
            "--arch",
            "x86_64",
            "--no-ir",
        ]);
        let ParseOutcome::Run(parsed) = parse_args(&raw).expect("valid args") else {
            panic!("expected Run");
        };
        assert_eq!(parsed.input, PathBuf::from("ring.pf"));
        assert_eq!(parsed.output, PathBuf::from("libring.so"));
        assert_eq!(parsed.extent, [16, 8]);
        assert_eq!(parsed.emit, EmitKind::Shared);
        assert_eq!(parsed.format, ObjectFormat::Elf);
        assert_eq!(parsed.arch, ObjectArch::X86_64);
        assert_eq!(parsed.ir_mode, IrMode::Opaque);
    }

    #[test]
    fn rejects_duplicate_output_flag() {
        let raw = to_strings(&["ring.pf", "-o", "a.o", "-o", "b.o", "--extent", "8x8"]);
        let err = parse_args(&raw).err().expect("duplicate -o must fail");
        assert!(err.contains("duplicate"), "{err}");
    }

    #[test]
    fn rejects_zero_extent() {
        let raw = to_strings(&["ring.pf", "-o", "ring.o", "--extent=0x8"]);
        assert!(parse_args(&raw).is_err());
    }
}
