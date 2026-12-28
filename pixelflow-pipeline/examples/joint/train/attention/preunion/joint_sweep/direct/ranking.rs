//! Rebuild the exact pre-union site of each saved hardware fork.
//! The clock labels are shared by both training representations.
use super::*;
use pixelflow_codegen::packed::projection::{Masks, Parity};
use pixelflow_search::egraph::native::RuleId;

#[cfg(test)]
mod tests;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(in crate::joint::train::attention::preunion) struct Rank {
    format: String,
    vocabulary: Vec<String>,
    #[serde(skip)]
    counts: Option<Counts>,
    labels: Vec<String>,
    gates: Vec<Option<Gate>>,
}
impl Rank {
    /// Parse a saved `rank.json` and check its internal gate/label invariants
    /// and that its op vocabulary and rule labels are preserved by the current
    /// compiler (frozen op indices `0..model.vocabulary.len()` did not shift and
    /// every saved rule label still exists). Live replay uses [`Self::load`],
    /// which additionally requires an exact rule-set fingerprint match.
    #[cfg(test)]
    pub(super) fn read_saved(d: &Path) -> Self {
        let model: Self =
            serde_json::from_str(&read_to_string(d.join("rank.json")).unwrap()).unwrap();
        assert!(
            model.format.starts_with("pixel64-v2/") && model.format.ends_with("/member-port-v1"),
            "unexpected rank format {}",
            model.format
        );
        let live_vocab = vocabulary();
        assert!(
            live_vocab.starts_with(&model.vocabulary),
            "saved rank vocabulary is not a prefix of live OpKind vocabulary"
        );
        let live_labels: BTreeSet<String> = roster().0.into_iter().collect();
        assert_eq!(model.gates.len(), model.labels.len());
        for (g, l) in model.gates.iter().zip(&model.labels) {
            assert!(
                live_labels.contains(l),
                "saved rank rule label `{l}` disappeared from live roster"
            );
            if let Some(g) = g {
                assert_eq!(&g.row, l);
                assert_eq!(g.scope, "edit");
            }
        }
        model
    }

    pub(super) fn load(d: &Path) -> Arc<Self> {
        let model: Self =
            serde_json::from_str(&read_to_string(d.join("rank.json")).unwrap()).unwrap();
        assert_eq!(model.format, format_version());
        assert_eq!(model.vocabulary, vocabulary());
        assert_eq!(model.labels, roster().0);
        assert_eq!(model.gates.len(), model.labels.len());
        for (g, l) in model.gates.iter().zip(&model.labels) {
            if let Some(g) = g {
                assert_eq!(&g.row, l);
                assert_eq!(g.scope, "edit");
            }
        }
        Arc::new(model)
    }
    // A RuleIdx belongs to the runner that issued it. Frame contractions
    // occupy different slots from the same rules in the training roster.
    fn row(&self, id: RuleId) -> (&str, Option<&Gate>) {
        static INDEX: std::sync::LazyLock<BTreeMap<RuleId, usize>> =
            std::sync::LazyLock::new(|| {
                let rules = RuleSet::runtime();
                let index: BTreeMap<_, _> =
                    rules.indices().map(|i| (rules.id(i), i.get())).collect();
                assert_eq!(index.len(), rules.len(), "duplicate rule IDs");
                index
            });
        if let Some(&i) = INDEX.get(&id) {
            return (&self.labels[i], self.gates[i].as_ref());
        }
        // Product traversal adds exactly one operation outside this roster.
        // It has no learned edit preference and retains its own trace label.
        assert_eq!(id, RuleId::from_label("pair-folds"), "unknown edit rule");
        ("pair-folds", None)
    }
    pub(in crate::joint::train::attention::preunion) fn order(
        &self,
        b: BoundEdit<'_>,
    ) -> Disposition {
        let (_, gate) = self.row(b.rules.id(b.target.rule_idx));
        Self::score(gate, &b)
    }
    fn score(gate: Option<&Gate>, b: &BoundEdit<'_>) -> Disposition {
        let Some(gate) = gate else {
            return Disposition::Rank(1);
        };
        let open = if gate.keys.is_empty() {
            gate.bias
        } else {
            let site = View::edit(b);
            gate.selects(&|p| site.read(p))
        };
        Disposition::Rank(if open { 0 } else { 2 })
    }
}
#[derive(Default)]
struct Seen {
    paths: Paths,
    keys: Vec<Key>,
    matched: bool,
}
// The two passes first discover candidate addresses and then read every
// address proposed for the rule. Cleanup never turns a missing match into
// a synthetic zero label.
fn observe(src: &Source, t: RewriteTarget, event: &Value, requests: Option<Arc<Paths>>) -> Seen {
    let mut opt = optimizer().observe(Some(Box::new(KeepJournal)));
    let (mut g, _) = seed_with_witness(src.a.term(src.r), &opt).expect("replay input");
    let before = event["before"].as_str().unwrap().to_owned();
    let after = event["after"].as_str().unwrap().to_owned();
    let seen = Arc::new(Mutex::new(Seen::default()));
    let sink = seen.clone();
    g.rank_bound_edits(move |b| {
        if b.target.rule_idx != t.rule_idx || b.target.tag != t.tag {
            return Disposition::Rank(1);
        }
        let mut s = sink.lock().unwrap();
        if !s.matched {
            assert_eq!(t, b.target);
            assert_eq!(CAP, b.remaining);
            assert_eq!(before, format!("{:?} {:?}", b.target, b.member));
            let p = b.graph.predict_rewrite(b.action, &mut Default::default());
            assert_eq!(after, format!("{:?} {p:?}", b.action));
            let site = View::edit(&b);
            match &requests {
                None => s.paths.extend(site.paths()),
                Some(paths) => s.keys = present(paths, |a| site.read(a)),
            }
            s.matched = true;
        }
        Disposition::Rank(0)
    });
    let stats = opt.saturate_term(&mut g);
    assert!(stats.applications <= CAP);
    drop(g);
    let result = Arc::try_unwrap(seen)
        .ok()
        .expect("leaked graph callback")
        .into_inner()
        .unwrap();
    assert!(result.matched, "saved edit unavailable in {}", src.name);
    result
}
pub(super) fn replay(dir: &Path, mode: &str) {
    let (labels, paired) = roster();
    let data = values(&dir.join("forks.jsonl"));
    assert_eq!(
        data.len(),
        read_to_string(dir.join("complete"))
            .unwrap()
            .trim()
            .parse::<usize>()
            .unwrap()
    );
    let mut paths = vec![Paths::new(); labels.len()];
    let mut examples = vec![];
    let probe = match mode {
        "direct-index" => None,
        "direct-replay" => {
            let addresses: Vec<Paths> =
                serde_json::from_str(&read_to_string(dir.join("addresses.json")).unwrap()).unwrap();
            assert_eq!(addresses.len(), labels.len());
            Some(addresses.into_iter().map(Arc::new).collect::<Vec<_>>())
        }
        _ => panic!("unknown replay mode {mode}"),
    };
    let mut n = 0;
    // Match the timing collector’s fixture allocation order for uniform identities.
    let _clock = crate::joint::calibrated();
    training_targets(|src, t| {
        let e = &data[n];
        let i = t.rule_idx.get();
        assert_eq!(e["version"], study_version());
        assert_eq!(e["source"], src.name);
        assert_eq!(e["source_key"], src.key());
        assert_eq!(e["i"], i);
        assert_eq!(e["rule"], labels[i]);
        let s = observe(src, t, e, probe.as_ref().map(|a| a[i].clone()));
        if probe.is_some() {
            assert!(!s.keys.is_empty());
            examples.push(s.keys);
        } else {
            paths[i].extend(s.paths);
        }
        n += 1;
    });
    assert_eq!(n, data.len());
    if probe.is_some() {
        save(dir, "observations.json", &examples);
    } else {
        assert!(paired.iter().all(|&i| !paths[i].is_empty()));
        save(dir, "addresses.json", &paths);
    }
}
pub(super) fn train(dir: &Path, weight: Weighting) {
    let data = values(&dir.join("forks.jsonl"));
    let examples: Vec<Vec<Key>> =
        serde_json::from_str(&read_to_string(dir.join("observations.json")).unwrap()).unwrap();
    assert_eq!(examples.len(), data.len());
    let (labels, paired) = roster();
    let mut totals = BTreeMap::new();
    for e in &data {
        let t = totals.entry(group(e)).or_insert(0i64);
        *t = t.checked_add(preference(e).abs()).unwrap();
    }
    let mut gates = vec![None; labels.len()];
    let mut log = vec![];
    let mut summary = [0i64; 3];
    for row in paired {
        let active = data
            .iter()
            .enumerate()
            .filter(|(_, e)| e["i"] == row && preference(e) != 0)
            .collect::<Vec<_>>();
        if active.is_empty() {
            continue;
        }
        let mut candidates = BTreeSet::new();
        let mut factors = vec![];
        for (case, &(i, e)) in active.iter().enumerate() {
            candidates.extend(examples[i].iter().cloned());
            let v = weight.weight(preference(e), totals[group(e)]);
            factors.push(Factor {
                case,
                x: 0,
                y: None,
                bad: if v > 0 { 1 } else { 2 },
                weight: v.abs(),
            });
        }
        // One incidence column for each address and value, then bias.
        let mut ordered = candidates.into_iter().collect::<Vec<_>>();
        ordered.sort_by(|a, b| b.path.len().cmp(&a.path.len()).then(b.cmp(a)));
        let intercept = ordered.len();
        let basis = Masks::new(intercept + 1, active.len(), |r, i| {
            r == intercept || examples[active[i].0].binary_search(&ordered[r]).is_ok()
        });
        let supports = Supports::with_intercept(&basis, Objective::Pullback, intercept);
        let mut forward = Parity::zero(1, &basis, Prices::default());
        let mut backward = Pullback::new(&supports, 1, &factors, Prices::default());
        let mut selected = BTreeSet::new();
        let mut bias = false;
        let initial = loss(&factors, forward.result());
        let mut updates = 0;
        while let Some((dir, bit, gain)) = backward.step(&factors, forward.result()) {
            assert_eq!(dir, (0, None));
            let before = loss(&factors, forward.result());
            if bit == intercept {
                bias = !bias;
            } else if !selected.remove(&ordered[bit]) {
                assert!(selected.insert(ordered[bit].clone()));
            }
            apply_direction(&mut forward, dir, bit);
            assert_eq!(before - loss(&factors, forward.result()), gain);
            updates += 1;
        }
        let gate = Gate {
            scope: "edit".into(),
            row: labels[row].clone(),
            bias,
            keys: selected.into_iter().collect(),
        };
        let mut correct = 0;
        for (case, &(i, e)) in active.iter().enumerate() {
            let hit = gate.selects(&|p| examples[i].iter().find(|k| k.path == p).map(|k| k.token));
            assert_eq!(hit, forward.result().at(0, case));
            correct += i64::from(hit == (preference(e) > 0));
        }
        let end = loss(&factors, forward.result());
        summary[0] += initial;
        summary[1] += end;
        summary[2] += correct;
        log.push(json!({"rule":labels[row],"active":active.len(),"unique_keys":intercept,"updates":updates,"correct":correct,"initial":initial,"loss":end}));
        gates[row] = Some(gate);
    }
    save(
        dir,
        "rank.json",
        &Rank {
            format: format_version(),
            vocabulary: vocabulary(),
            counts: None,
            labels,
            gates,
        },
    );
    save(
        dir,
        "rank-fit.json",
        &json!({"rows":log,"start":summary[0],"loss":summary[1],"correct":summary[2]}),
    );
    eprintln!("rank fit {summary:?}");
}

// Telemetry is installed separately for an untimed replay. The ordinary
// callback never locks a recorder or counts potential matches.
type Counts = Arc<Mutex<BTreeMap<String, [u64; 4]>>>;
impl Rank {
    pub(super) fn biases(&mut self) {
        for g in self.gates.iter_mut().flatten() {
            g.keys.clear();
        }
    }
    pub(super) fn trace(&mut self) -> Counts {
        let counts = Counts::default();
        assert!(self.counts.replace(counts.clone()).is_none());
        counts
    }
    pub(in crate::joint::train::attention::preunion::joint_sweep) fn bind(
        self: &Arc<Self>,
        g: &mut pixelflow_search::egraph::native::Saturation,
    ) {
        let rank = Arc::clone(self);
        if let Some(counts) = self.counts.clone() {
            g.rank_bound_edits(move |b| {
                let (label, gate) = rank.row(b.rules.id(b.target.rule_idx));
                let result = Rank::score(gate, &b);
                let mut totals = counts.lock().unwrap();
                let c = totals.entry(label.to_owned()).or_default();
                c[0] += 1;
                if let Some(gate) = gate
                    && !gate.keys.is_empty()
                {
                    c[1] += 1;
                    let Disposition::Rank(priority) = result else {
                        panic!("unexpected suppression")
                    };
                    c[2] += u64::from((priority == 0) != gate.bias);
                    c[3] += u64::from(priority == 0);
                }
                result
            });
        } else {
            g.rank_bound_edits(move |b| rank.order(b));
        }
    }
}
