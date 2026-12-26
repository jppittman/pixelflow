//! Within one immutable job, classify policies by their answers on the
//! incumbent's path. An identical prefix supplies the next identical query.
//! A sampled dependency trace is never enough to certify that prefix.
use super::*;
use pixelflow_codegen::dag_attention::local::platform::Joint;
use std::collections::BTreeSet;

pub(super) type Paths = BTreeMap<String, BTreeSet<Vec<u16>>>;
type Queries = BTreeMap<&'static str, BTreeSet<Vec<Option<u64>>>>;

pub(super) struct Entry {
    pub(super) program: Program,
    queries: Queries,
}

pub(super) fn outside(policy: &Joint) -> Vec<u8> {
    // Everything except the pure local function is part of the context.
    // In particular, a target price is also read outside that function.
    let mut fixed = policy.clone();
    fixed.interactions.clear();
    fixed.local.gates.clear();
    serde_json::to_vec(&fixed).expect("serialize fixed policy inputs")
}

impl Batch<'_> {
    pub(super) fn build_entry(&self, i: usize, model: &SearchModel, paths: &Arc<Paths>) -> Entry {
        let sink = Arc::new(Mutex::new(Queries::new()));
        let queries = Arc::clone(&sink);
        let dictionary = Arc::clone(paths);
        let observed = model.clone().observe_focus(move |scope, q| {
            let row = dictionary
                .get(scope)
                .into_iter()
                .flatten()
                .map(|p| q(p))
                .collect();
            queries
                .lock()
                .expect("record training cofactor")
                .entry(scope)
                .or_default()
                .insert(row);
        });
        let program = self.lab.job.compile(&self.lab.sources[i], &observed);
        drop(observed);
        let queries = std::mem::take(&mut *sink.lock().expect("collect training cofactor"));
        Entry { program, queries }
    }
}

impl Entry {
    pub(super) fn agrees(&self, models: &[SearchModel; 2], paths: &Paths) -> bool {
        self.queries.iter().all(|(&scope, rows)| {
            let columns: BTreeMap<_, _> = paths
                .get(scope)
                .into_iter()
                .flatten()
                .enumerate()
                .map(|(i, p)| (p.as_slice(), i))
                .collect();
            rows.iter().all(|row| {
                assert_eq!(columns.len(), row.len(), "cofactor schema changed");
                let probe = |p: &[u16]| row[*columns.get(p).expect("unregistered query path")];
                models[0].focus_edits(scope, &probe) == models[1].focus_edits(scope, &probe)
            })
        })
    }
}
