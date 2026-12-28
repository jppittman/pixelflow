//! Interleaved measurements for programs that fill a rectangular lattice.
//!
//! Each program in a comparison sees the same extent, origin, repetition
//! count and session clock. The measured quantity is the time per output
//! of the whole binding, including the loop and stores. There is no
//! subtraction of the identity cost for a different shape.

use super::{
    BenchError, BenchProgram, BenchSession, LocalNs, SentinelContext, SessionNs, nanos_now,
};
use pixelflow_ir::{ExprArena, ExprId, Kernel, LatticeShape};
use pixelflow_search::egraph::decision::SearchModel;

/// Diagnostics for one candidate against the source on this lattice.
/// A screen detects mistakes. Only the algebra establishes equivalence.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Comparison {
    pub max_abs: f32,
    pub max_rel: f32,
    pub nonfinite_mismatches: usize,
    pub changed_outputs: usize,
}

impl Comparison {
    #[must_use]
    pub fn between(reference: &[f32], candidate: &[f32]) -> Self {
        assert_eq!(reference.len(), candidate.len(), "incomplete pixel buffer");
        let mut check = Self::default();
        for (&r, &c) in reference.iter().zip(candidate) {
            if r.to_bits() == c.to_bits() {
                continue;
            }
            check.changed_outputs += 1;
            if !r.is_finite() || !c.is_finite() {
                // Equal infinities already matched by bits above.
                if !(r.is_nan() && c.is_nan()) {
                    check.nonfinite_mismatches += 1;
                }
                continue;
            }
            let delta = (r - c).abs();
            check.max_abs = check.max_abs.max(delta);
            check.max_rel = check.max_rel.max(delta / (1. + r.abs().max(c.abs())));
        }
        check
    }
}

/// Measurements remain in collection order so the caller can reserve an
/// independent second interval before any program selection.
#[derive(Debug)]
pub struct LatticeTiming {
    pub num: Comparison,
    pub samples: Vec<SessionNs>,
    pub bytes: usize,
    /// Frame slots allocated. One slot can be reloaded many times.
    pub spill_count: u64,
    /// Static allocator events from the very image that was timed.
    /// Per-scope trip metadata preserves known versus estimated multiplicities.
    pub traffic: pixelflow_codegen::emit::EmitTraffic,
    pub frame_bytes: u64,
    pub hoisted_values: u64,
    /// Index of the first variant with exactly these code bytes and inputs.
    pub identical_to: usize,
}

impl LatticeTiming {
    /// Median and interquartile range in session ns per output. As for the
    /// other measurement modes, at least four observations are required.
    #[must_use]
    pub fn summarize(
        &self,
        range: impl std::slice::SliceIndex<[SessionNs], Output = [SessionNs]>,
    ) -> (f64, f64) {
        let mut values = self.samples[range]
            .iter()
            .map(|x| x.get())
            .collect::<Vec<_>>();
        assert!(
            values.len() >= 4,
            "need at least four rounds per measurement window"
        );
        values.sort_by(f64::total_cmp);
        let n = values.len();
        let median = if n.is_multiple_of(2) {
            values[n / 2 - 1].midpoint(values[n / 2])
        } else {
            values[n / 2]
        };
        (median, super::sorted_iqr(&values))
    }
}

/// Common output domain and interleave order for one comparison.
#[derive(Debug, Clone, Copy)]
pub struct Trial {
    pub shape: LatticeShape,
    pub seed: u64,
    pub rounds: usize,
}

#[derive(Debug)]
pub struct LatticeRun {
    pub shape: LatticeShape,
    pub timings: Vec<LatticeTiming>,
    pub reps: usize,
    pub source_nonfinite: usize,
    pub sentinel: SentinelContext,
}

fn run(program: &BenchProgram, out: &mut [f32], reps: usize) -> u64 {
    let start = nanos_now();
    for _ in 0..reps {
        program.call_at(&[0., 0.], out);
    }
    nanos_now()
        .checked_sub(start)
        .expect("benchmark clock moved backwards")
}

/// One price seen while allocating a measured image. A price alone
/// says nothing about which alternative eventually won.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AllocationScore {
    pub site: pixelflow_search::egraph::decision::Site,
    pub columns: &'static [&'static str],
    pub inputs: Box<[u128]>,
    pub score: u128,
    /// Final priority when this score participates in a scheduling decision.
    pub priority: Option<u128>,
}

/// Entry i in each vector belongs to the same native compilation.
/// All recording finishes before the first timed call.
pub struct AllocationRun {
    pub run: LatticeRun,
    pub scores: Vec<Vec<AllocationScore>>,
}

/// Whether the signed mixed difference cancels for every possible assignment
/// of costs to the four program identities. Equal diagonals alone do not cancel.
#[must_use]
pub fn mixed_cancels([a, b, c, d]: [usize; 4]) -> bool {
    (a == b && c == d) || (a == c && b == d)
}

enum Replicas {
    TimeAll,
    SkipCancelled,
}

impl BenchSession {
    /// Compile all candidates before timing. The first variant is the
    /// reference for the output comparison, argument slots and rep calibration.
    /// Every live uniform must come from that caller with the same declaration.
    pub fn interleave_lattice<'a>(
        &mut self,
        variants: impl IntoIterator<Item = (&'a ExprArena, ExprId)>,
        shape: LatticeShape,
        seed: u64,
        rounds: usize,
    ) -> Result<LatticeRun, BenchError> {
        let mut variants = variants.into_iter().peekable();
        let (caller, _) = *variants
            .peek()
            .expect("a lattice comparison needs a source");
        let compiled = variants
            .map(|(a, r)| {
                // Rewrite and extraction can reorder or prune arguments.
                // Emitting against each arm's private layout changes the
                // code we measure, even when all output values coincide.
                if a.uniforms() == caller.uniforms() {
                    return BenchProgram::for_lattice(a, r, shape);
                }
                let (linked, root) = a.relink(r, a.buffers(), caller.uniforms());
                BenchProgram::for_lattice(&linked, root, shape)
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.measure_lattice(
            compiled,
            Trial {
                shape,
                seed,
                rounds,
            },
            Replicas::TimeAll,
        )
    }

    /// Compare independently extracted programs in the original caller's
    /// slots. Each arm keeps its own scheduling, allocation and observer.
    /// Two arms compare first differences. Four arms are 00, 10, 01, 11.
    /// Skip clocks only when image and input identities cancel the contrast.
    pub fn interleave_selected<const N: usize>(
        &mut self,
        variants: [(&ExprArena, ExprId, &SearchModel); N],
        trial: Trial,
    ) -> Result<LatticeRun, BenchError> {
        let compiled = Self::prepare_portfolio(variants, trial.shape)?;
        self.measure_lattice(compiled, trial, Replicas::SkipCancelled)
    }

    /// Time every expression and schedule, including replicas. A mixed
    /// difference can vanish while one of the two main effects remains.
    /// The first term fixes the input layout for all programs.
    ///
    /// # Errors
    /// Fails on compilation or timing errors.
    ///
    /// # Panics
    /// Requires a nonempty batch with a single caller ABI.
    pub fn interleave_portfolio<'a>(
        &mut self,
        variants: impl IntoIterator<Item = (&'a ExprArena, ExprId, &'a SearchModel)>,
        trial: Trial,
    ) -> Result<LatticeRun, BenchError> {
        let compiled = Self::prepare_portfolio(variants, trial.shape)?;
        self.measure_lattice(compiled, trial, Replicas::TimeAll)
    }

    /// Verify every timed program against its compile-budget image.
    ///
    /// # Errors
    /// Propagates emission and timing failures.
    ///
    /// # Panics
    /// Rejects empty batches, mismatched inputs or changed machine code.
    pub fn interleave_checked<'a>(
        &mut self,
        variants: impl IntoIterator<Item = (&'a ExprArena, ExprId, &'a SearchModel)>,
        images: &[&[u8]],
        trial: Trial,
    ) -> Result<LatticeRun, BenchError> {
        let compiled = Self::prepare_portfolio(variants, trial.shape)?;
        assert_eq!(compiled.len(), images.len());
        for (i, (code, expected)) in compiled.iter().zip(images).enumerate() {
            assert!(
                code.image.code.as_bytes() == *expected,
                "timed code differs for arm {i}"
            );
        }

        self.measure_lattice(compiled, trial, Replicas::TimeAll)
    }

    fn prepare_portfolio<'a>(
        variants: impl IntoIterator<Item = (&'a ExprArena, ExprId, &'a SearchModel)>,
        shape: LatticeShape,
    ) -> Result<Vec<BenchProgram>, BenchError> {
        use pixelflow_codegen::jit_cache::FrameImages;
        let mut variants = variants.into_iter().peekable();
        let caller = variants.peek().expect("nonempty timing batch").0;
        variants
            .map(|(arena, root, model)| {
                assert_eq!(
                    arena.uniforms(),
                    caller.uniforms(),
                    "different caller slots"
                );
                BenchProgram::prepare_lattice(arena.term(root), shape, || {
                    FrameImages::new(Some(model)).profile_extracted(arena.term(root), shape)
                })
            })
            .collect()
    }

    /// Compile both complete row pipelines with their own search models.
    /// Keep the expanded declaration order used by native row compilation.
    /// Two arms compare first differences. Four arms are 00, 10, 01, 11.
    /// Skip clocks only when image and input identities cancel the contrast.
    pub fn interleave_rows<const N: usize>(
        &mut self,
        kernel: &Kernel,
        models: [&SearchModel; N],
        trial: Trial,
    ) -> Result<LatticeRun, BenchError> {
        use pixelflow_codegen::emit::compile_rows_with_schedule;

        // BenchProgram counts operations on a flat expression. This copy
        // supplies only the bound input layout and the operation count.
        // Compilation starts from the original caller, including its names.
        let shape = trial.shape;
        let slots = &kernel.link_signature().expanded;
        let mut arena = ExprArena::new();
        let root = arena.splice_term(kernel.linked().term());
        let (arena, root) = arena.relink(root, &slots.buffers, &slots.uniforms);
        let compiled = models
            .into_iter()
            .map(|model| {
                BenchProgram::prepare_lattice(arena.term(root), shape, || {
                    compile_rows_with_schedule(kernel, shape, model)
                })
            })
            .collect::<Result<_, _>>()?;
        self.measure_lattice(compiled, trial, Replicas::SkipCancelled)
    }

    /// Hold the extracted expression and all non-allocator decisions fixed.
    /// The first matrix is the reference. Verify that enabling the observer
    /// preserves each emitted image and its traffic. Only the unobserved
    /// compilation is timed. Include identical images in the comparison.
    pub fn interleave_allocations(
        &mut self,
        term: pixelflow_ir::Term<'_>,
        allocations: impl IntoIterator<Item = pixelflow_search::egraph::decision::allocation::Matrix>,
        trial: Trial,
    ) -> Result<AllocationRun, BenchError> {
        let models = allocations.into_iter().map(|matrix| {
            let mut model = pixelflow_codegen::platform_search_model().clone();
            model.allocation = matrix;
            model
        });
        self.interleave_schedules(term, models, trial)
    }

    /// Compare schedule callbacks on the same extracted expression. Only
    /// allocator rows are recorded. Callers isolating one decision must
    /// preserve all other priorities and check the recorded alternatives.
    pub fn interleave_schedules(
        &mut self,
        term: pixelflow_ir::Term<'_>,
        models: impl IntoIterator<Item = pixelflow_search::egraph::decision::SearchModel>,
        trial: Trial,
    ) -> Result<AllocationRun, BenchError> {
        use std::sync::{Arc, Mutex};
        let mut compiled = Vec::new();
        let shape = trial.shape;
        let mut scores = Vec::new();
        for model in models {
            let log = Arc::new(Mutex::new(Vec::new()));
            let write = log.clone();
            let measured = model.clone().observe(move |o| {
                if o.site.row().starts_with("allocation.") {
                    write
                        .lock()
                        .expect("allocation log poisoned")
                        .push(AllocationScore {
                            site: o.site,
                            columns: o.columns,
                            inputs: o.inputs.into(),
                            score: o.score,
                            priority: o.priority,
                        });
                }
            });
            compiled.push(BenchProgram::prepare_lattice(term, shape, || {
                use pixelflow_codegen::jit_cache::FrameImages;
                let traced = FrameImages::new(Some(&measured)).profile_extracted(term, shape)?;
                let plain = FrameImages::new(Some(&model)).profile_extracted(term, shape)?;
                assert!(
                    traced.code.as_bytes() == plain.code.as_bytes(),
                    "observer changed native image"
                );
                assert_eq!(
                    traced.traffic, plain.traffic,
                    "observer changed allocator traffic"
                );
                assert_eq!(traced.spill_count, plain.spill_count);
                assert_eq!(traced.frame_bytes, plain.frame_bytes);
                Ok(plain)
            })?);
            drop(measured);
            scores.push(
                Arc::into_inner(log)
                    .expect("allocator retained training observer")
                    .into_inner()
                    .expect("allocation log poisoned"),
            );
        }
        let run = self.measure_lattice(compiled, trial, Replicas::TimeAll)?;
        Ok(AllocationRun { run, scores })
    }

    // Keep the opening calibration across retries. Never rebase a clock
    // change into an apparently fast sample.
    fn intervention_clock(
        &self,
        attempt: usize,
        boundary: &str,
    ) -> Result<Option<SentinelContext>, BenchError> {
        let ns = super::measure_exec_code(&self.sentinel_code, 1, super::BenchMode::Throughput)?.ns;
        super::validate_median(ns)?;
        if super::sentinel_drift_exceeded(
            self.calibration_ns,
            ns,
            super::SENTINEL_REGIME_CHANGE_FRAC,
        ) {
            eprintln!(
                "Rejecting intervention block {boundary} timing at expression {} on attempt {attempt}: calibration {:.3} ns, observed {ns:.3} ns",
                self.exprs_benchmarked, self.calibration_ns
            );
            assert!(
                attempt < 8,
                "unstable intervention clock after {attempt} attempts"
            );
            std::thread::sleep(std::time::Duration::from_millis(50 << (attempt - 1)));
            // Let the thread return to steady state after the backoff.
            // This discarded burn-in never changes calibration or contributes
            // a time to any candidate. Retry with the original guard.
            let warm = std::time::Instant::now();
            while warm.elapsed().as_millis() < 20 {
                let ns =
                    super::measure_exec_code(&self.sentinel_code, 1, super::BenchMode::Throughput)?
                        .ns;
                super::validate_median(ns)?;
            }
            return Ok(None);
        }
        Ok(Some(SentinelContext {
            local_sentinel_ns: ns,
            calibration_ns: self.calibration_ns,
        }))
    }

    fn measure_lattice(
        &mut self,
        compiled: Vec<BenchProgram>,
        Trial {
            shape,
            seed,
            rounds,
        }: Trial,
        replicas: Replicas,
    ) -> Result<LatticeRun, BenchError> {
        assert!(rounds >= 4, "need at least four measurement rounds");
        let source = compiled.first().expect("missing measurement reference");
        let pixels = source.pixels();
        assert!(pixels > 0, "empty benchmark extent");
        let mut out = vec![0.; pixels];
        let mut reference = Vec::new();
        let mut timings: Vec<LatticeTiming> = Vec::with_capacity(compiled.len());
        for (i, p) in compiled.iter().enumerate() {
            run(p, &mut out, 2);
            if i == 0 {
                reference = out.clone();
            }
            let identical_to = compiled[..i]
                .iter()
                .position(|other| {
                    p.image.code.as_bytes() == other.image.code.as_bytes()
                        && p.uniforms
                            .iter()
                            .map(|v| v.to_bits())
                            .eq(other.uniforms.iter().map(|v| v.to_bits()))
                })
                .unwrap_or(i);
            let num = Comparison::between(&reference, &out);
            if identical_to != i {
                let mut control = vec![0.; pixels];
                run(&compiled[identical_to], &mut control, 1);
                assert!(
                    control
                        .iter()
                        .zip(&out)
                        .all(|(x, y)| x.to_bits() == y.to_bits()),
                    "code replica {i} differs from {identical_to}"
                );
            }
            timings.push(LatticeTiming {
                num,
                samples: Vec::with_capacity(rounds),
                identical_to,
                bytes: p.image.code.as_bytes().len(),
                spill_count: p.image.spill_count,
                traffic: p.image.traffic.clone(),
                frame_bytes: p.image.frame_bytes,
                hoisted_values: p.image.hoisted_values,
            });
        }
        let source_nonfinite = reference.iter().filter(|v| !v.is_finite()).count();
        if matches!(replicas, Replicas::SkipCancelled) {
            let ids: Vec<_> = timings.iter().map(|t| t.identical_to).collect();
            let cancelled = match ids.as_slice() {
                [a, b] => a == b,
                [a, b, c, d] => mixed_cancels([*a, *b, *c, *d]),
                _ => panic!("expected a pair or a factorial of interventions"),
            };
            if cancelled {
                return Ok(LatticeRun {
                    shape,
                    timings,
                    reps: 0,
                    source_nonfinite,
                    sentinel: self.sentinel_context(),
                });
            }
        }
        // A paired training label is consumed immediately. Bracket the
        // complete randomized block so a clock change cannot invalidate a
        // previous update. Ordinary benchmarks retain their session cadence.
        let paired = matches!(replicas, Replicas::SkipCancelled);
        if !paired {
            self.check_sentinel_if_due();
        }
        let mut attempt = 0;
        let (sentinel, reps) = loop {
            attempt += 1;
            let sentinel = if paired {
                let Some(clock) = self.intervention_clock(attempt, "before")? else {
                    continue;
                };
                clock
            } else {
                self.sentinel_context()
            };
            let drift = sentinel.normalization();
            let mut reps = 2;
            while run(source, &mut out, reps) < 300_000 && reps < 4096 {
                reps *= 2;
            }
            let mut order: Vec<_> = (0..compiled.len()).collect();
            // Consecutive seeds must not collapse to the same permutation.
            let mut rng = seed.checked_mul(2).expect("benchmark seed overflow") | 1;
            for _ in 0..rounds {
                for i in (1..order.len()).rev() {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    order.swap(i, (rng as usize) % (i + 1));
                }
                for &i in &order {
                    let elapsed = run(&compiled[i], &mut out, reps);
                    let ns = LocalNs::new(elapsed as f64 / (reps as f64 * pixels as f64))
                        .normalize(drift);
                    super::validate_median(ns.get())?;
                    if ns.get() == 0. {
                        return Err(BenchError::InvalidMeasurement(ns.get()));
                    }
                    timings[i].samples.push(ns);
                }
            }
            std::hint::black_box(&out);
            if paired {
                let Some(closing) = self.intervention_clock(attempt, "after")? else {
                    for t in &mut timings {
                        t.samples.clear();
                    }
                    continue;
                };
                self.exprs_at_last_sentinel = self.exprs_benchmarked + timings.len();
                self.sentinel_samples.push(super::SentinelSample {
                    expr_index: self.exprs_at_last_sentinel,
                    ns: closing.local_sentinel_ns,
                });
            }
            break (sentinel, reps);
        };
        self.exprs_benchmarked += timings.len();
        Ok(LatticeRun {
            shape,
            timings,
            reps,
            source_nonfinite,
            sentinel,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejected_intervention_does_not_rebase_the_session() {
        let mut session = BenchSession::new();
        session.calibration_ns = 1e9;
        let samples = session.sentinel_samples().len();
        assert!(session.intervention_clock(1, "before").unwrap().is_none());
        assert_eq!(session.sentinel_samples().len(), samples);
        assert_eq!(session.calibration_ns, 1e9);
    }

    #[test]
    #[should_panic(expected = "unstable intervention clock")]
    fn repeated_regime_changes_abort_the_fit() {
        let mut session = BenchSession::new();
        session.calibration_ns = 1e9;
        assert!(session.intervention_clock(8, "after").unwrap().is_none());
    }

    #[test]
    fn allocation_intervention_measures_its_own_native_image() {
        use pixelflow_ir::Kernel;
        let k = (0..40).fold(Kernel::x(), |sum, i| {
            let row = Kernel::y().add(&Kernel::constant(i as f32 + 1.5)).sqrt();
            sum.mul(&row).add(&Kernel::x()).sqrt()
        });
        let mut a = ExprArena::new();
        let root = a.splice_term(k.term());
        let shape = LatticeShape::new([64, 3]);
        let stock = pixelflow_codegen::platform_search_model();
        let no_carry = stock
            .reweighted([(("allocation.vector_reserve", "fixed"), 32)])
            .expect("registered allocator reserve");
        let run = BenchSession::new()
            .interleave_allocations(
                a.term(root),
                [stock.allocation, no_carry.allocation, stock.allocation],
                super::Trial {
                    shape,
                    seed: 31,
                    rounds: 4,
                },
            )
            .expect("pressure control");
        assert!(!run.scores[0].is_empty());
        assert_eq!(run.scores[0], run.scores[2]);
        assert_ne!(run.scores[0], run.scores[1]);
        let [first, alt, repeat] = run.run.timings.as_slice() else {
            panic!("three arms required")
        };
        let plain = pixelflow_codegen::jit_cache::FrameImages::new(None)
            .profile_extracted(a.term(root), shape)
            .expect("default compilation");
        assert_eq!(first.traffic, plain.traffic);
        assert_eq!(first.traffic, repeat.traffic);
        assert_eq!(repeat.identical_to, 0);
        assert_eq!(alt.identical_to, 1);
        assert_ne!(first.traffic, alt.traffic);
        assert_eq!(alt.num, Comparison::default());
        assert_eq!(first.traffic.scopes.len(), first.traffic.trips.len());
    }

    #[test]
    fn zero_prices_cannot_carry_the_entire_register_file() {
        let case = crate::collapse_bench::corpus::synthetic()
            .into_iter()
            .find(|k| k.name == "invariant48_hot")
            .expect("48-value pressure regression");
        let stock = pixelflow_codegen::platform_search_model().allocation;
        let mut trial = stock;
        trial.vector_reserve.batches = 0;
        trial.general_reserve.fixed = 0;
        let run = BenchSession::new()
            .interleave_allocations(
                case.arena.term(case.root),
                [stock, trial],
                super::Trial {
                    shape: LatticeShape::new(case.extent),
                    seed: 47,
                    rounds: 4,
                },
            )
            .expect("zero reserve must leave instruction capacity");
        let alt = &run.run.timings[1];
        assert_eq!(alt.num, Comparison::default());
        assert!(alt.traffic.peak_vector <= alt.traffic.pool);
    }

    #[test]
    fn held_out_samples_are_never_used_in_the_first_window() {
        let t = LatticeTiming {
            num: Comparison::default(),
            samples: [7., 1., 3., 5., 103., 107., 101., 105.]
                .map(SessionNs::new)
                .to_vec(),
            bytes: 0,
            spill_count: 0,
            traffic: Default::default(),
            frame_bytes: 0,
            hoisted_values: 0,
            identical_to: 0,
        };
        assert_eq!(t.summarize(..4), (4., 4.));
        assert_eq!(t.summarize(4..), (104., 4.));
    }

    #[test]
    fn matching_nonfinites_and_signed_zero_are_visible() {
        let a = [1.0, -0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        let b = [
            2.0,
            0.0,
            f32::from_bits(0x7fc00001),
            f32::INFINITY,
            f32::INFINITY,
        ];
        let err = Comparison::between(&a, &b);
        assert_eq!(err.max_abs, 1.);
        assert_eq!(err.max_rel, 1. / 3.);
        assert_eq!(err.nonfinite_mismatches, 1);
        assert_eq!(err.changed_outputs, 4);
    }

    #[test]
    fn reordered_and_unused_uniforms_keep_the_callers_slots() {
        let mut source = ExprArena::new();
        let spare = pixelflow_ir::Uniform::new(7.0).decl();
        let u = pixelflow_ir::Uniform::new(5.0).decl();
        let v = pixelflow_ir::Uniform::new(3.0).decl();
        let _spare = source.declare_uniform(spare);
        let a = source.declare_uniform(u);
        let b = source.declare_uniform(v);
        let lhs = source.push_uniform(b);
        let rhs = source.push_uniform(a);
        let root = source.push_binary(pixelflow_ir::OpKind::Sub, lhs, rhs);
        let (candidate, r) = source.relink(root, &[], &[v, u]);
        assert_ne!(source.uniforms(), candidate.uniforms());
        let run = BenchSession::new()
            .interleave_lattice(
                [(&source, root), (&candidate, r)],
                LatticeShape::new([64, 8]),
                1,
                4,
            )
            .expect("benchmark");
        assert_eq!(run.timings[1].num, Comparison::default());
        assert_eq!(run.timings[1].identical_to, 0);
    }

    #[test]
    fn a_replica_must_reproduce_the_whole_lattice() {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let mut session = BenchSession::new();
        let run = session
            .interleave_lattice(
                [(&a, x), (&a, y), (&a, x)],
                LatticeShape::new([64, 8]),
                33,
                8,
            )
            .expect("bench");
        assert_eq!(run.timings.len(), 3);
        assert_eq!(run.timings[0].num, Comparison::default());
        assert_eq!(run.timings[2].identical_to, 0);
        assert_eq!(run.timings[2].num, Comparison::default());
        assert_eq!(run.timings[1].num.changed_outputs, 64 * 8 - 8);
        for t in &run.timings {
            assert_eq!(t.samples.len(), 8);
            assert!(t.summarize(..4).0 > 0. && t.summarize(4..).0 > 0.);
        }
    }
}
