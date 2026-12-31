//! Direct `.pf` AOT frontend: source `&str` → `crate::ir::Kernel`s in memory,
//! without Rust token emission or the proc-macro runtime.

use crate::frontend::ast::{Callable, KernelDef, Name, Role};
use crate::frontend::lower::{Expansion, Value};
use crate::frontend::sema::{AnalyzedKernel, ConstValue, Parameter, Scalar};
use crate::frontend::{parser, sema};
use crate::ir::Kernel;
use crate::ir::arena::{ExprArena, ExprId};
use crate::ir::optimize::Optimize;
use proc_macro2::{Span, TokenStream};
use std::fmt;

/// A failure during lexing, parsing, semantic analysis, or lowering of `.pf` source.
#[derive(Debug)]
pub struct CompileError {
    message: String,
    span: Option<Span>,
}

impl CompileError {
    /// The diagnostic text produced by the failing stage.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// The source span where the error occurred, when available.
    #[must_use]
    pub fn span(&self) -> Option<Span> {
        self.span
    }
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CompileError {}

impl From<proc_macro2::LexError> for CompileError {
    fn from(err: proc_macro2::LexError) -> Self {
        Self {
            message: err.to_string(),
            span: Some(err.span()),
        }
    }
}

impl From<syn::Error> for CompileError {
    fn from(err: syn::Error) -> Self {
        Self {
            message: err.to_string(),
            span: Some(err.span()),
        }
    }
}

/// A compiled `.pf` module: its record schemas, evaluated constants, and lowered entries.
pub struct CompiledModule {
    /// Declared `struct` records in declaration order.
    pub records: Vec<RecordSchema>,
    /// Evaluated `const` items in declaration order.
    pub consts: Vec<CompiledConst>,
    /// Lowered and optimized entry functions in declaration order.
    pub entries: Vec<CompiledEntry>,
}

impl CompiledModule {
    /// Look up a named entry (`pub fn name(...)`) by name.
    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&CompiledEntry> {
        self.entries
            .iter()
            .find(|entry| entry.name.as_deref() == Some(name))
    }
}

/// Schema of a `struct` record declared in a `.pf` module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordSchema {
    /// Record name.
    pub name: String,
    /// Named `f32` fields in declaration order.
    pub fields: Vec<String>,
}

/// An evaluated `const` item from a `.pf` module.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledConst {
    /// Constant name.
    pub name: String,
    /// Whether the constant was declared `pub`.
    pub is_pub: bool,
    /// The evaluated value.
    pub value: ConstVal,
}

/// The value of a `const` item.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConstVal {
    /// An `f32` constant.
    F32(f32),
    /// A `usize` count constant.
    Usize(u64),
}

/// A single lowered entry from a `.pf` module.
pub struct CompiledEntry {
    /// Entry name (`Some("name")` for `pub fn name(...)`, `None` for closure form).
    pub name: Option<String>,
    /// Declared parameters in declaration order.
    pub params: Vec<ParamDescriptor>,
    /// Flattened uniform schema in exact `ExprArena` uniform slot order.
    pub uniforms: Vec<UniformDescriptor>,
    /// Output type and compiled `crate::ir::Kernel`(s).
    pub output: EntryOutput,
}

impl CompiledEntry {
    /// The compiled scalar or word [`Kernel`], or `None` if this entry returns a record.
    #[must_use]
    pub fn kernel(&self) -> Option<&Kernel> {
        match &self.output {
            EntryOutput::F32(kernel) | EntryOutput::U32(kernel) => Some(kernel),
            EntryOutput::Record { .. } => None,
        }
    }
}

/// One declared parameter of a `.pf` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamDescriptor {
    /// Parameter name.
    pub name: String,
    /// Declared parameter type.
    pub ty: ParamType,
}

/// The type of a `.pf` entry parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParamType {
    /// A scalar `f32` uniform.
    F32,
    /// A `usize` count uniform.
    Usize,
    /// A declared record struct (flattened into one `f32` uniform per field).
    Record(String),
}

/// One uniform slot in a compiled entry's IR environment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UniformDescriptor {
    /// Zero-based positional uniform slot index.
    pub slot: usize,
    /// The parameter or record field this slot corresponds to.
    pub kind: UniformKind,
}

/// Which parameter or record field backs a uniform slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UniformKind {
    /// Scalar `f32` parameter.
    Param(String),
    /// Count `usize` parameter (passed as `f32`).
    Count(String),
    /// One field of a record parameter.
    RecordField {
        /// Parameter name.
        param: String,
        /// Field name.
        field: String,
    },
}

/// The output of a compiled `.pf` entry: its type and its lowered [`Kernel`]s.
pub enum EntryOutput {
    /// Scalar `f32` field.
    F32(Kernel),
    /// Packed `u32` word field.
    U32(Kernel),
    /// Named record of `f32` fields, each sharing the entry's uniform environment.
    Record {
        /// Record type name.
        name: String,
        /// `(field_name, field_kernel)` pairs in declaration order.
        fields: Vec<(String, Kernel)>,
    },
}

#[derive(Clone, Copy)]
enum EntryResultKind {
    ScalarOrRecord,
    Word,
}

struct EntrySpec<'a> {
    name: Option<String>,
    callable: Callable<'a>,
    result_kind: EntryResultKind,
}

/// Compile plain `.pf` source text directly into lowered, optimized
/// [`crate::ir::Kernel`]s in memory.
///
/// Runs `lex -> parse -> sema -> lower -> optimize` without emitting Rust
/// tokens or touching the proc-macro runtime. Pass [`crate::frontend::macro_tier()`] for
/// standard e-graph optimization or [`crate::ir::Identity`] for unoptimized
/// lowering.
///
/// # Errors
///
/// Returns [`CompileError`] if lexing, parsing, semantic analysis, or lowering
/// fails, or if an entry uses a Rust host-only construct (kernel-typed
/// higher-order parameter, contracted host guard, or host library field return type).
pub fn compile_pf_source(
    source: &str,
    optimizer: impl Optimize,
) -> Result<CompiledModule, CompileError> {
    let tokens: TokenStream = source.parse()?;
    compile_pf_tokens(tokens, optimizer)
}

/// Compile a pre-tokenized `.pf` [`TokenStream`] directly into a [`CompiledModule`].
///
/// # Errors
///
/// Same failure conditions as [`compile_pf_source`].
pub fn compile_pf_tokens(
    tokens: TokenStream,
    mut optimizer: impl Optimize,
) -> Result<CompiledModule, CompileError> {
    let analyzed = parser::parse(tokens).and_then(sema::analyze)?;
    lower_module(&analyzed, &mut optimizer)
}

fn lower_module(
    analyzed: &AnalyzedKernel,
    optimizer: &mut dyn Optimize,
) -> Result<CompiledModule, CompileError> {
    match &analyzed.def {
        KernelDef::Closure(entry) => {
            let spec = EntrySpec {
                name: None,
                callable: entry.callable(),
                result_kind: EntryResultKind::ScalarOrRecord,
            };
            let compiled = lower_single_entry(spec, analyzed, optimizer)?;
            Ok(CompiledModule {
                records: Vec::new(),
                consts: Vec::new(),
                entries: vec![compiled],
            })
        }
        KernelDef::Items {
            records,
            consts,
            fns,
            ..
        } => {
            let record_schemas = records
                .iter()
                .map(|record| RecordSchema {
                    name: record.name.to_string(),
                    fields: record.fields.iter().map(|f| f.name.to_string()).collect(),
                })
                .collect();

            let compiled_consts = consts
                .iter()
                .map(|item| {
                    let value = match analyzed.consts[&Name::of(&item.name)] {
                        ConstValue::F32(v) => ConstVal::F32(v),
                        ConstValue::Usize(v) => ConstVal::Usize(v),
                    };
                    CompiledConst {
                        name: item.name.to_string(),
                        is_pub: !matches!(item.vis, syn::Visibility::Inherited),
                        value,
                    }
                })
                .collect();

            let mut entries = Vec::new();
            for entry in fns.iter().filter(|f| f.role() == Role::Entry) {
                if entry.requirement.is_some() {
                    return Err(syn::Error::new(
                        entry.name.span(),
                        "contracted entries require host guard emission and cannot be lowered standalone",
                    )
                    .into());
                }
                if let Some(field) = entry.field_result(&analyzed.def) {
                    return Err(syn::Error::new(
                        field.span(),
                        format!(
                            "library field return type `{field}` requires Rust host macro \
                             expansion and cannot be lowered standalone"
                        ),
                    )
                    .into());
                }
                let result_kind = if entry.returns_word() {
                    EntryResultKind::Word
                } else {
                    EntryResultKind::ScalarOrRecord
                };
                let spec = EntrySpec {
                    name: Some(entry.name.to_string()),
                    callable: entry.callable(),
                    result_kind,
                };
                entries.push(lower_single_entry(spec, analyzed, optimizer)?);
            }

            Ok(CompiledModule {
                records: record_schemas,
                consts: compiled_consts,
                entries,
            })
        }
    }
}

fn lower_single_entry(
    spec: EntrySpec<'_>,
    analyzed: &AnalyzedKernel,
    optimizer: &mut dyn Optimize,
) -> Result<CompiledEntry, CompileError> {
    let lowered = Expansion::lower(spec.callable, analyzed)?;

    let params = analyzed
        .parameters(spec.callable.params)
        .into_iter()
        .map(|param| match param {
            Parameter::Scalar(ident, _) => ParamDescriptor {
                name: ident.to_string(),
                ty: ParamType::F32,
            },
            Parameter::Count(ident) => ParamDescriptor {
                name: ident.to_string(),
                ty: ParamType::Usize,
            },
            Parameter::Record { name, id, .. } => ParamDescriptor {
                name: name.to_string(),
                ty: ParamType::Record(analyzed.def.record(id).name.to_string()),
            },
        })
        .collect();

    let uniforms = lowered
        .scalars
        .iter()
        .enumerate()
        .map(|(slot, scalar)| UniformDescriptor {
            slot,
            kind: match scalar {
                Scalar::Param(p, _) => UniformKind::Param(p.to_string()),
                Scalar::Count(c) => UniformKind::Count(c.to_string()),
                Scalar::Field(p, f, _) => UniformKind::RecordField {
                    param: p.to_string(),
                    field: f.to_string(),
                },
            },
        })
        .collect();

    let output = match lowered.root {
        Value::Term(root) => {
            let (arena, root) = optimize_root(lowered.arena, root, optimizer);
            let kernel = Kernel::from_parts(arena, root);
            match spec.result_kind {
                EntryResultKind::Word => EntryOutput::U32(kernel),
                EntryResultKind::ScalarOrRecord => EntryOutput::F32(kernel),
            }
        }
        Value::Record(record_id, roots) => {
            let record = analyzed.def.record(record_id);
            let kernels = Kernel::from_roots(lowered.arena, &roots);
            let fields = record
                .fields
                .iter()
                .zip(kernels)
                .map(|(field, kernel)| (field.name.to_string(), kernel))
                .collect();
            EntryOutput::Record {
                name: record.name.to_string(),
                fields,
            }
        }
    };

    Ok(CompiledEntry {
        name: spec.name,
        params,
        uniforms,
        output,
    })
}

fn optimize_root(
    arena: ExprArena,
    root: ExprId,
    optimizer: &mut dyn Optimize,
) -> (ExprArena, ExprId) {
    match optimizer.optimize(&arena, root).into_changed() {
        Some((optimized, optimized_root)) if !arena.uniforms().is_empty() => {
            optimized.relink(optimized_root, arena.buffers(), arena.uniforms())
        }
        Some(changed) => changed,
        None => (arena, root),
    }
}
