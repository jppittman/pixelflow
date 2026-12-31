//! Feature-flagged saturation telemetry: one JSONL record per production
//! e-graph optimizer invocation, gated entirely behind the
//! `saturation-telemetry` cargo feature (std-only, default OFF).
//!
//! # Why a side channel, not a return value
//!
//! `EGraph::optimize_runtime` (this crate's [`crate::search::runtime`]) and
//! `pixelflow_compiler::optimize::optimize` keep their existing signatures
//! and return types unchanged — telemetry is never threaded through what
//! either function hands back. Each production call site calls
//! [`record`] itself, immediately after its own
//! [`crate::search::egraph::Optimizer::run`] + extract, only when this
//! feature is compiled in. With the feature off,
//! this module does not exist (see the `#[cfg]` on its declaration in
//! `lib.rs`) and there is nothing left in the binary to call.
//!
//! # Sink
//!
//! One JSON object per line, appended to the path named by the
//! `PIXELFLOW_SATURATION_TELEMETRY` environment variable. Set it to `-` for stderr.
//! Without a sink, no records are computed or emitted. Opening or writing the sink is a hard failure
//! (`panic!`) — a telemetry record that silently fails to land is
//! indistinguishable from "nothing happened", which is exactly the failure
//! mode this instrument exists to catch (see this workspace's no-silent-
//! failures rule).
//!
//! The macro tier's stderr output is a special case: it runs inside
//! rustc's own process at macro-expansion time, so that stderr IS rustc's
//! diagnostic stream, and a bare JSON object dropped onto it is valid
//! enough to be mistaken for a real compiler message under `cargo ...
//! --message-format=json` (see `write_line`'s doc comment). It is prefixed
//! with plain text there — never emitted bare — so it fails JSON parsing on
//! that path and cargo passes it through as an ordinary line instead of a
//! forwarded diagnostic. The file sink is unaffected either way: a file a
//! caller opted into via the env var is never read by cargo's own
//! diagnostic parser, so it stays pure JSONL for both tiers.
//!
//! # Usage
//!
//! ```text
//! PIXELFLOW_SATURATION_TELEMETRY=- cargo run -p core-term --features saturation-telemetry
//! PIXELFLOW_SATURATION_TELEMETRY=/tmp/sat.jsonl cargo run -p core-term --features saturation-telemetry
//! ```

use std::io::Write as _;
use std::time::Duration;

use crate::ir::ExprData;
use crate::ir::arena::{ExprArena, ExprId};
use crate::search::egraph::{
    CostModel, Declined, ExtractionReport, OptimizerStats, SaturationStop,
};

pub use crate::search::tier::Tier;

impl Tier {
    fn as_json_str(self) -> &'static str {
        match self {
            Tier::Runtime => "runtime",
            Tier::Macro => "macro",
        }
    }
}

/// Everything one production optimizer invocation — one
/// [`crate::search::egraph::Optimizer::run`] call plus the extraction that
/// followed it — knows about itself, for [`record`] to serialize.
pub struct SaturationInvocation<'a> {
    /// Which tier invoked saturation.
    pub tier: Tier,
    /// E-classes the input inserted to before any rewrite — what picked the
    /// tier and sized the classical cap (`config_for_input`).
    pub inserted_classes: usize,
    /// Which objective chose the extracted term, and what the sharing-aware
    /// pass cost — so a record above any budget can never be read as if it
    /// were on the production objective.
    pub extraction: ExtractionReport,
    /// What [`crate::search::egraph::Optimizer::run`] reported: the deterministic
    /// limits the run was held to, the rounds and applications it used, the
    /// e-class count it stopped at, and — the field this feature exists to
    /// surface — why it stopped.
    ///
    /// There is no `hard_timeout` here any more. The budget carries no
    /// clock, which is what makes a record comparable to one taken on
    /// another machine; a wall-clock ceiling exists on the optimizer but
    /// panics rather than truncating, so it can never be a stop reason.
    pub stats: &'a OptimizerStats,
    /// Class merges saturation performed
    /// ([`OptimizerStats::unions`], itself `SaturationStats::total_unions`) —
    /// counted unconditionally, so this feature never needs
    /// `provenance-journal` to compile. Was sourced from
    /// `Provenance::union_count()` (the journal) as an independent
    /// cross-check; that made the always-on `saturation-telemetry` feature
    /// transitively require the journal, which
    /// docs/archive/plans/2026-09-01-production-budget-determinism.md rules out —
    /// `pixelflow-compiler` and `core-term` must be able to enable
    /// `saturation-telemetry` without pulling `provenance-journal` in.
    pub union_count: usize,
    /// The arena and root this invocation extracted, so [`record`] can cost
    /// it under the static latency-prior model independently of whatever
    /// extraction policy actually chose it.
    pub extracted_arena: &'a ExprArena,
    pub extracted_root: ExprId,
    /// Wall-clock of saturate+extract together. Indicative only — see
    /// `AGENTS.md`'s floating-point-at-the-edges notes on why timing is a
    /// measurement, not a promised bound.
    pub wall_clock: Duration,
    /// A label for the kernel being optimized, when the call site has one
    /// (e.g. a named `kernel!`'s struct name, or a source span). Never
    /// invented: `None` when the call site genuinely has nothing to name
    /// (an anonymous kernel, or a runtime-composed `Kernel` with no source
    /// identity).
    pub kernel_label: Option<&'a str>,
}

/// Emit one JSONL telemetry record for `inv`. See the module docs for the
/// sink and its failure behavior.
pub fn record(inv: SaturationInvocation<'_>) {
    record_with_definitions(inv, 0);
}

/// Count distinct definition roots in the same search, excluding the caller.
/// Each search still contributes exactly one set of timing and budget fields.
pub(crate) fn record_with_definitions(inv: SaturationInvocation<'_>, definition_roots: usize) {
    let Some(sink) = std::env::var_os("PIXELFLOW_SATURATION_TELEMETRY") else {
        return;
    };
    let cost = latency_prior_cost(inv.extracted_arena, inv.extracted_root);
    let line = format!(
        "{{\"tier\":\"{tier}\",\"inserted_classes\":{inserted_classes},\
         \"definition_roots\":{definition_roots},\"max_iterations\":{max_iterations},\
         \"max_classes\":{max_minted},\"max_applications\":{max_applications},\
         \"stop_reason\":\"{stop_reason}\",\"iterations\":{iterations},\
         \"classes_at_stop\":{classes_at_stop},\"application_count\":{application_count},\
         \"union_count\":{union_count},\"extracted_latency_prior_cost\":{cost},\
         \"extraction_objective\":\"{objective}\",\"live_classes\":{live_classes},\
         \"shared_pass_bytes\":{shared_pass_bytes},\
         \"wall_clock_us\":{wall_clock_us},\"kernel_label\":{kernel_label}}}",
        tier = inv.tier.as_json_str(),
        inserted_classes = inv.inserted_classes,
        max_iterations = inv.stats.limits.iterations,
        max_minted = inv.stats.limits.minted,
        max_applications = json_opt_u64(inv.stats.limits.applications),
        stop_reason = stop_str(inv.stats.stop),
        iterations = inv.stats.iterations,
        classes_at_stop = inv.stats.classes,
        application_count = inv.stats.applications,
        union_count = inv.union_count,
        cost = cost,
        objective = inv.extraction.objective.as_str(),
        live_classes = json_opt_usize(inv.extraction.shared_pass.map(|p| p.live_classes)),
        shared_pass_bytes = json_opt_usize(inv.extraction.shared_pass.map(|p| p.reach_bytes)),
        wall_clock_us = inv.wall_clock.as_micros(),
        kernel_label = json_opt_str(inv.kernel_label),
    );
    write_line(&sink, inv.tier, &line);
}

/// Emit one JSONL record for a term the e-graph **declined**, saying why.
///
/// A decline is not an error — the term is compiled as written, which is
/// always correct — but it is an optimization that silently did not happen,
/// and under units it can happen per unit: one glyph holding a construct the
/// graph does not model is linked unoptimized while the rest of the font
/// optimizes (docs/language/2026-09-25-the-language-is-kernel.md §4, O1). So it
/// is a record, not a silence. Its shape differs from [`record`]'s — it has
/// no budget, no stop and no extraction — and the `declined` field is what
/// tells the two apart.
pub(crate) fn record_decline(tier: Tier, declined: Declined) {
    let Some(sink) = std::env::var_os("PIXELFLOW_SATURATION_TELEMETRY") else {
        return;
    };
    let line = format!(
        "{{\"tier\":\"{tier}\",\"declined\":\"{reason}\"}}",
        tier = tier.as_json_str(),
        reason = escape_json(&format!("{declined:?}")),
    );
    write_line(&sink, tier, &line);
}

fn stop_str(stop: SaturationStop) -> &'static str {
    match stop {
        SaturationStop::Quiesced => "quiesced",
        SaturationStop::MintedCap => "class_cap",
        SaturationStop::IterationCeiling => "iteration_ceiling",
        SaturationStop::ApplicationBudget => "application_budget",
    }
}

/// `null` when no sharing-aware pass ran (an external extractor), rather
/// than a zero that would read as a measurement.
fn json_opt_usize(v: Option<usize>) -> String {
    match v {
        Some(n) => n.to_string(),
        None => "null".to_string(),
    }
}

/// `null` for an uncapped dimension, rather than a sentinel number a reader
/// would have to know to interpret.
fn json_opt_u64(v: Option<u64>) -> String {
    match v {
        Some(n) => format!("{n}"),
        None => String::from("null"),
    }
}

fn json_opt_str(s: Option<&str>) -> String {
    match s {
        Some(s) => format!("\"{}\"", escape_json(s)),
        None => "null".to_string(),
    }
}

/// Full JSON string escaping (RFC 8259 §7): every control character
/// (U+0000-U+001F) plus `"` and `\`. `kernel_label` is `pub`, so a caller
/// can hand `record` a struct name or span text containing a tab, carriage
/// return, or other control byte — those are JSON-forbidden unescaped in a
/// string literal and would silently corrupt the JSONL line (not just
/// visually mangle it) if left through, the same way an all-ones mask read
/// as a float silently corrupts a value elsewhere in this codebase. This is
/// not "telemetry labels happen to be identifiers today" defended
/// defensively; it is the complete contract for what `pub kernel_label:
/// Option<&str>` promises to accept.
fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            _ => out.push(c),
        }
    }
    out
}

/// Sum of `CostModel::latency_prior()` over every node reachable from
/// `root`. Computed independently here rather than threaded out of
/// extraction because neither `Extraction` nor a materialized arena
/// carries a total cost of its own (extraction tracks per-e-class best cost
/// internally, not on the materialized arena) — this mirrors
/// `crate::search::runtime`'s own arena walk.
fn latency_prior_cost(arena: &ExprArena, root: ExprId) -> usize {
    let costs = CostModel::latency_prior();
    let mut seen = arena.dag().side_table(false);
    let mut stack = vec![arena.at(root)];
    let mut total = 0usize;
    while let Some(n) = stack.pop() {
        if core::mem::replace(&mut seen[n], true) {
            continue;
        }
        let op = match n.get() {
            ExprData::Op(op) => Some(*op),
            ExprData::Var(_)
            | ExprData::Placeholder(_)
            | ExprData::Const(_)
            | ExprData::Param(_)
            | ExprData::Buffer(_)
            | ExprData::Uniform(_) => None,
            // A unit: a leaf of the term this saturation held, its body
            // optimized and recorded by a saturation of its own
            // (`crate::search::runtime`'s units). The record is of this term, so the
            // unit costs nothing here — exactly as `CostModel` priced it to
            // the extraction being recorded — and its own record carries
            // what it costs.
            ExprData::Ref(_) => None,
            // A fold survives extraction; the legalizer unrolls it after.
            // Priced as the node it is, which is what `CostModel` says about
            // it — see `node_op_cost`'s note on why that is a sentinel.
            ExprData::Reduce(_) => Some(crate::ir::OpKind::Reduce),
            ExprData::Precision(_) => {
                panic!("latency_prior_cost: unresolved precision choice after extraction")
            }
            // An `Apply`: `insert` declines one, and the runtime tier
            // expands every `Apply` before it walks its units.
            ExprData::Apply(key) => panic!(
                "latency_prior_cost: {key:?} applied at a warp — insert declines an \
                 Apply, so one here means this arena never went through the pipeline"
            ),
        };
        if let Some(op) = op {
            total += costs.cost(op);
        }
        stack.extend(n.children());
    }
    total
}

/// Append to the requested file or write to stderr for `-`.
/// Emits the newline-terminated record with a single `write_all` rather than
/// `writeln!`, which is free to issue the line and the trailing newline as
/// two separate `write(2)` calls. Append mode (`O_APPEND`) only makes each
/// individual write atomic, not the pair — two parallel rustc processes (or
/// runtime threads) appending to the same path could otherwise interleave
/// their line and newline writes, corrupting the JSONL corpus with
/// concatenated objects or stray blank lines even though every process
/// respected append mode.
fn write_line(path: &std::ffi::OsStr, tier: Tier, line: &str) {
    let mut record = String::with_capacity(line.len() + 1);
    record.push_str(line);
    record.push('\n');

    if path != "-" {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .unwrap_or_else(|e| {
                panic!("saturation-telemetry: failed to open {path:?} for append: {e}")
            });
        file.write_all(record.as_bytes())
            .unwrap_or_else(|e| panic!("saturation-telemetry: failed to write to {path:?}: {e}"));
    } else {
        let stderr = std::io::stderr();
        let mut lock = stderr.lock();
        // The prefix, and why it is not decoration, is on
        // `Tier::stderr_prefix`. Empty for the runtime tier, so this one
        // write serves both.
        let write_result = write!(lock, "{}{record}", tier.stderr_prefix());
        write_result
            .unwrap_or_else(|e| panic!("saturation-telemetry: failed to write stderr: {e}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn require_an_explicit_sink_for_macro_records() {
        const CHILD: &str = "PF_TEST_TELEMETRY_CHILD";
        const SINK: &str = "PIXELFLOW_SATURATION_TELEMETRY";
        if std::env::var_os(CHILD).is_some() {
            record_decline(Tier::Macro, Declined::Op(crate::ir::OpKind::Dwrt));
            return;
        }
        // Give each case a fresh environment without mutating other tests.
        let run = |sink: Option<&str>| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "--exact",
                "search::telemetry::tests::require_an_explicit_sink_for_macro_records",
            ])
            .env(CHILD, "1")
            .env_remove(SINK);
            if let Some(value) = sink {
                cmd.env(SINK, value);
            }
            cmd.output().expect("run telemetry probe")
        };
        let quiet = run(None);
        assert!(
            quiet.status.success() && quiet.stderr.is_empty(),
            "{quiet:?}"
        );
        let verbose = run(Some("-"));
        assert!(verbose.status.success(), "{verbose:?}");
        assert!(
            verbose
                .stderr
                .starts_with(Tier::Macro.stderr_prefix().as_bytes())
        );
        let invalid = run(Some(""));
        assert!(!invalid.status.success());
        assert!(
            String::from_utf8(invalid.stdout)
                .unwrap()
                .contains("failed to open")
        );
    }
}
