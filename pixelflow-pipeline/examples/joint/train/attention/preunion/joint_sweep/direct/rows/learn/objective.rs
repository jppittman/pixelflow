//! The full training objective. See docs/compiler/2026-12-26-corpus-objective.md.
use super::*;
mod cofactor;
use cofactor::Entry;
use pixelflow_codegen::dag_attention::local::platform::Joint;
use pixelflow_codegen::packed::projection::{Masks, Signed};
use pixelflow_core::{Bits, Manifold, PlaneRegion, WordParam, WordValues};
use pixelflow_search::contraction::rows::updates::Prices;

/// Worst Q16 uncertainty of a difference of two one-sided log estimates.
pub(in crate::joint::train::attention) const LOG_BOUND: i64 = 7;

/// One word carries the exponent and the leading sixteen significant bits.
fn normalized(t: i128) -> u32 {
    let v = u128::try_from(t).expect("negative clock");
    let e = v.checked_ilog2().expect("zero clock");
    let m = u32::try_from((v << (127 - e)) >> 112).expect("mantissa");
    (e << 16) | m
}

fn logarithm(word: Bits) -> Bits {
    let mut acc = word.shr(16);
    let mut m = word.and(&Bits::constant(65535));
    for _ in 0..16 {
        let x = m.int();
        let square = x.mul(&x).bits();
        let bit = square.shr(31);
        acc = acc.shl(1).or(&bit);
        // 2^15 <= m < 2^16. Even the largest square fits one word.
        let sign = square.clone().int().sar(31).bits();
        let lo = square.shr(15);
        m = lo.xor(&sign.and(&lo.xor(&square.shr(16))));
    }
    acc
}

pub(in crate::joint::train::attention) struct Objective<'a> {
    input: WordParam,
    log: Manifold,
    sum: Signed<'a>,
    width: usize,
    paths: Arc<cofactor::Paths>,
    installed: Option<(Vec<u8>, Vec<Entry>)>,
}

impl<'a> Objective<'a> {
    pub(in crate::joint::train::attention) fn new(membership: &'a Masks) -> Self {
        let width = membership.cols();
        assert!(
            width > 0 && membership.rows() == 1 && (0..width).all(|i| membership.at(0, i)),
            "partial training objective"
        );
        let shape = [
            u32::try_from(width).expect("corpus exceeds word lattice"),
            2,
        ];
        let input = WordParam::new(shape);
        let time = input.at(&Kernel::x(), &Kernel::y());
        let log = Manifold::compile(&logarithm(time).into_kernel(), shape);
        Self {
            input,
            log,
            sum: Signed::new(1, membership, Prices::default()),
            width,
            paths: Default::default(),
            installed: None,
        }
    }

    pub(in crate::joint::train::attention) fn differences(&self, times: &[[i128; 2]]) -> Vec<i64> {
        assert_eq!(times.len(), self.width, "missing training scenes");
        let packed: Vec<_> = (0..2)
            .flat_map(|j| times.iter().map(move |v| normalized(v[j])))
            .collect();
        let words = WordValues::new(&packed);
        let mut out = vec![0; packed.len()];
        self.log
            .with_inputs(&[self.input.snapshot(&words)])
            .collapse_int_rows(PlaneRegion::rows(self.width, 0, 2), &mut out, self.width);
        let (a, b) = out.split_at(self.width);
        a.iter()
            .zip(b)
            .map(|(&x, &y)| i64::from(x) - i64::from(y))
            .collect()
    }

    pub(in crate::joint::train::attention) fn score(&mut self, times: &[[i128; 2]]) -> (i64, i64) {
        let gains = self.differences(times);
        let schedule = self.sum.replace(&gains);
        if std::env::var_os("PF_PATH_AUDIT").is_some() {
            eprintln!("CORPUS_PROJECTION {schedule:?} {}", self.width);
        }
        let uncertainty = i64::try_from(times.iter().filter(|[x, y]| x != y).count())
            .expect("corpus size")
            * LOG_BOUND;
        (self.sum.row(0)[0], uncertainty)
    }

    pub(super) fn register(&mut self, scope: &str, path: &[u16]) {
        assert!(
            self.installed.is_none(),
            "training paths changed after installation"
        );
        Arc::get_mut(&mut self.paths)
            .expect("shared path dictionary")
            .entry(scope.to_owned())
            .or_default()
            .insert(path.to_owned());
    }

    // The controller owns identity, installation and clocks. The numeric
    // objective is identical for nomination sources and checkpoint replay.
    pub(super) fn confirm(
        &mut self,
        bank: &mut Batch<'_>,
        models: [SearchModel; 2],
        policies: [&Joint; 2],
    ) -> bool {
        let [old, new] =
            policies.map(|p| serde_json::to_vec(p).expect("serialize confirmation policy"));
        let audit = match std::env::var_os("PF_CONFIRM_AUDIT") {
            None => false,
            Some(v) => {
                assert_eq!(v, "1", "expected PF_CONFIRM_AUDIT=1");
                true
            }
        };
        let n = self.width;
        assert_eq!(n, bank.lab.sources.len());
        let start = Instant::now();
        let cold = self.installed.is_none();
        let (current, mut live) = self.installed.take().unwrap_or_else(|| {
            (
                old.clone(),
                (0..n)
                    .map(|i| bank.build_entry(i, &models[0], &self.paths))
                    .collect::<Vec<_>>(),
            )
        });
        assert!(current == old, "stale incumbent");
        let local = cofactor::outside(policies[0]) == cofactor::outside(policies[1]);
        let mut skips = Vec::new();
        let mut changed = Vec::new();
        let mut trial = Vec::with_capacity(n);
        for (i, entry) in live.iter().enumerate() {
            if local && entry.agrees(&models, &self.paths) {
                skips.push(i);
                trial.push(None);
            } else {
                let next = bank.build_entry(i, &models[1], &self.paths);
                if !entry.program.same(&next.program) {
                    changed.push(i);
                }
                trial.push(Some(next));
            }
        }
        let compile_us = start.elapsed().as_micros();
        let verify = Instant::now();
        if audit {
            for &i in &skips {
                let forced = bank.lab.job.compile(&bank.lab.sources[i], &models[1]);
                assert!(
                    forced.same(&live[i].program),
                    "invalid cofactor on {}",
                    bank.cases[i].name
                );
            }
        }
        let verify_us = verify.elapsed().as_micros();
        let timing = Instant::now();
        let mut accept = !changed.is_empty();
        for window in 0..2 {
            if !accept {
                break;
            }
            let mut times = vec![[1, 1]; n];
            let mut replicas = [vec![[1, 1]; n], vec![[1, 1]; n]];
            let mut rng = Rng(bank.next);
            rng.shuffle(&mut changed);
            for &i in &changed {
                let seed = rng.next();
                let challenger = &mut trial[i].as_mut().expect("missing changed program").program;
                // Two balanced copies per program share the quartet clock.
                let table = Table::measure([0, 1, 1, 0], [0; 4], seed, ROUNDS / 2, |k| {
                    if k == 0 || k == 3 {
                        live[i].program.sample()
                    } else {
                        challenger.sample()
                    }
                });
                for (j, [a, b]) in [[0, 3], [1, 2]].into_iter().enumerate() {
                    let samples: Vec<_> = table.samples[a]
                        .iter()
                        .chain(&table.samples[b])
                        .copied()
                        .collect();
                    times[i][j] = fs_median(&samples);
                    replicas[j][i] = [a, b].map(|k| fs_median(&table.samples[k]));
                }
            }
            bank.next = bank.next.checked_add(1).expect("seed overflow");
            let controls = replicas.each_ref().map(|r| self.score(r).0);
            let noise = controls
                .map(i64::abs)
                .into_iter()
                .max()
                .expect("missing controls");
            let (gain, bound) = self.score(&times);
            accept = gain > bound + noise;
            writeln!(bank.out,"{}",json!({"corpus_window":window,"affected":changed,"times_fs":times,"replicas_fs":replicas,"controls":controls,"gain_q16":gain,"bound":bound,"noise":noise,"passed":accept})).expect("write corpus results");
        }
        let compiled = n - skips.len();
        let cancelled = compiled
            .checked_sub(changed.len())
            .expect("invalid coverage");
        writeln!(bank.out,"{}",json!({"incumbent_compiles":if cold {n}else{0},"proposed_compiles":compiled,"skipped":skips,"audited":if audit {skips.len()}else{0},"cancelled_archives":cancelled,"timed":changed.len(),"committed":accept,"compile_us":compile_us,"audit_us":verify_us,"measure_us":timing.elapsed().as_micros()})).expect("write compiler reuse");
        if accept {
            // A different trace can emit the same archive. Keep the new
            // certificate even when no fresh timing was necessary.
            for (entry, candidate) in live.iter_mut().zip(trial) {
                if let Some(next) = candidate {
                    *entry = next;
                }
            }
        }
        self.installed = Some((if accept { new } else { current }, live));
        accept
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn corpus_score_matches_geometric_order_across_rebinding() {
        let all = Masks::new(1, 88, |_, _| true);
        let mut objective = Objective::new(&all);
        let mut t = vec![[123, 123]; 88];
        assert_eq!(objective.score(&t), (0, 0));
        t[..4].fill([20, 10]);
        t[87] = [1, 32];
        assert_eq!(objective.score(&t), (-65536, 35));
        t[87] = [1, 8];
        assert_eq!(objective.score(&t), (65536, 35));
        for (i, x) in t.iter_mut().enumerate() {
            *x = [(1i128 << i) + 13919, 7919 + (i as i128) * 173];
        }
        let (gain, bound) = objective.score(&t);
        let reference: f64 = t
            .iter()
            .map(|[x, y]| (*x as f64 / *y as f64).log2() * 65536.)
            .sum();
        assert!((gain as f64 - reference).abs() <= bound as f64);
    }
    #[test]
    fn compiled_log_covers_all_mantissa_bins() {
        let width = 256;
        let mask = Masks::new(1, width, |_, _| true);
        let objective = Objective::new(&mask);
        let mut worst = 0.0_f64;
        for base in (32768..65536).step_by(width) {
            // Both ends of each bin. Within a bin the approximation is
            // constant, the reference monotone. Exponents only translate it.
            let clocks: Vec<_> = (base..base + width as i128)
                .flat_map(|m| [m << 40, ((m + 1) << 40) - 1])
                .collect();
            let packed = clocks.iter().copied().map(normalized).collect::<Vec<_>>();
            let words = WordValues::new(&packed);
            let mut out = vec![0; packed.len()];
            objective
                .log
                .with_inputs(&[objective.input.snapshot(&words)])
                .collapse_int_rows(PlaneRegion::rows(width, 0, 2), &mut out, width);
            for (clock, actual) in clocks.iter().zip(out) {
                let loss = (*clock as f64).log2() * 65536. - f64::from(actual);
                assert!((0.0..7.0).contains(&loss), "log error {loss} for {clock}");
                worst = worst.max(loss);
            }
        }
        eprintln!("max truncation in Q16 units {worst}");
    }

    #[test]
    fn changing_support_and_reversal_match_a_fresh_projection() {
        let all = Masks::new(1, 65, |_, _| true);
        let mut incremental = Objective::new(&all);
        let mut times = vec![[1, 1]; 65];
        for i in [64, 0, 32, 0, 64] {
            times[i] = [3_428_374, 3_523_128];
            let gain = incremental.score(&times);
            assert_eq!(gain, Objective::new(&all).score(&times));
            for x in &mut times {
                x.swap(0, 1);
            }
            assert_eq!(incremental.score(&times), (-gain.0, gain.1));
        }
        assert_eq!(incremental.score(&[[1, 1]; 65]), (0, 0));
    }

    #[test]
    #[should_panic(expected = "partial training objective")]
    fn rejects_missing_training_scene() {
        let mask = Masks::new(1, 65, |_, j| j != 64);
        let _objective = Objective::new(&mask);
    }
    #[test]
    #[should_panic(expected = "zero clock")]
    fn rejects_unmeasured_clock() {
        normalized(0);
    }
}
