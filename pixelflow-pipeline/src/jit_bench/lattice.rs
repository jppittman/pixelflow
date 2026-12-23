//! Interleaved measurements for programs that fill a rectangular lattice.
//!
//! Each program in a comparison sees the same extent, origin, repetition
//! count and session clock. The measured quantity is the time per output
//! of the whole binding, including the loop and stores. There is no
//! subtraction of the identity cost for a different shape.

use super::{
    BenchError, BenchProgram, BenchSession, LocalNs, SentinelContext, SessionNs, nanos_now,
};
use pixelflow_ir::{ExprArena, ExprId, LatticeShape};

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
    pub spill_count: u64,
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
        assert!(rounds >= 4, "need at least four measurement rounds");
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
        let source = &compiled[0];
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
                frame_bytes: p.image.frame_bytes,
                hoisted_values: p.image.hoisted_values,
            });
        }
        // Check the sentinel between groups. All samples in a group share a
        // clock so the sentinel never interrupts a timed comparison.
        self.check_sentinel_if_due();
        let sentinel = self.sentinel_context();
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
                let ns =
                    LocalNs::new(elapsed as f64 / (reps as f64 * pixels as f64)).normalize(drift);
                super::validate_median(ns.get())?;
                if ns.get() == 0. {
                    return Err(BenchError::InvalidMeasurement(ns.get()));
                }
                timings[i].samples.push(ns);
            }
        }
        std::hint::black_box(&out);
        self.exprs_benchmarked += timings.len();
        Ok(LatticeRun {
            shape,
            timings,
            reps,
            source_nonfinite: reference.iter().filter(|v| !v.is_finite()).count(),
            sentinel,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn held_out_samples_are_never_used_in_the_first_window() {
        let t = LatticeTiming {
            num: Comparison::default(),
            samples: [7., 1., 3., 5., 103., 107., 101., 105.]
                .map(SessionNs::new)
                .to_vec(),
            bytes: 0,
            spill_count: 0,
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
