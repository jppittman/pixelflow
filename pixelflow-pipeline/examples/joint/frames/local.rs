//! Reuse exact compiled arms across repeated, same-input interventions.
//! Compilation remains outside the measured bind + render region.
use super::{CASES, Run, big, cpu_scene_kernel, scene};
use pixelflow_codegen::dag_attention::{
    Policy,
    local::{Gate, Key, Local},
};
use pixelflow_search::egraph::decision::focus::Probe;
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::{BTreeMap, HashMap},
    io::{BufRead, Write},
    path::Path,
    sync::{Arc, Mutex},
    time::Instant,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    case: usize,
    arms: Vec<Vec<Gate>>,
    rounds: usize,
    seed: usize,
}

type Census = BTreeMap<&'static str, BTreeMap<Key, usize>>;

fn gather(q: &Probe<'_>, path: &mut Vec<u16>, result: &mut BTreeMap<Key, usize>) {
    let Some(token) = q(path) else { return };
    *result
        .entry(Key {
            path: path.clone(),
            token,
        })
        .or_default() += 1;
    if path.len() == 4 {
        return;
    }
    for port in 0..4 {
        path.push(port);
        gather(q, path, result);
        path.pop();
    }
}

/// A line protocol lets the fitter adapt the next probes to measured wins.
/// An empty arm list asks for a structural inventory, never for a score.
pub fn serve(template: &Path) {
    let mut policy = Local {
        local_revision: 1,
        applications: 768.try_into().unwrap(),
        template: Policy::load(template),
        gates: Vec::new(),
    };
    let mut cache = HashMap::<(usize, Vec<u8>), Run>::new();
    let mut out = std::io::stdout().lock();
    for line in std::io::stdin().lock().lines() {
        let req: Request = serde_json::from_str(&line.unwrap()).expect("invalid trial");
        let i = req.case;
        let name = big::CASES[i];
        let case = CASES.len() + i;
        let mut compiled = Vec::new();
        let mut keys = vec![];
        let mut census = None;
        let inventory = req.arms.is_empty();
        let arms = if inventory { vec![vec![]] } else { req.arms };
        for gates in arms {
            let key = (i, serde_json::to_vec(&gates).unwrap());
            if !cache.contains_key(&key) || inventory {
                policy.gates = gates;
                let start = Instant::now();
                let mut m = policy.model();
                let table = Arc::new(Mutex::new(Census::new()));
                if inventory {
                    let sink = Arc::clone(&table);
                    m = m.with_focus(move |scope, probe| {
                        let mut t = sink.lock().unwrap();
                        gather(probe, &mut vec![], t.entry(scope).or_default());
                        vec![]
                    });
                }
                let run = Run::new(case, &m);
                compiled.push(start.elapsed().as_micros());
                if inventory {
                    let root = cpu_scene_kernel(&scene(case).0);
                    let guard = table.lock().unwrap();
                    let groups: BTreeMap<_, _> = guard
                        .iter()
                        .map(|(&scope, m)| (scope, m.iter().collect::<Vec<_>>()))
                        .collect();
                    let old = pixelflow_codegen::dag_query::query(root.term());
                    census = Some(
                        json!({"groups":groups,"linked":root.linked().term().node().descendants().count(),
                        "old_bits":old[2..].iter().map(|x|x.count_ones()).sum::<u32>()}),
                    );
                }
                cache.insert(key.clone(), run);
            } else {
                compiled.push(0)
            }
            keys.push(key);
        }
        let ids: Vec<_> = (0..keys.len())
            .map(|k| {
                (0..=k)
                    .find(|&j| cache[&keys[j]].same(&cache[&keys[k]]))
                    .unwrap()
            })
            .collect();
        let changes: Vec<_> = keys
            .iter()
            .map(|k| cache[&keys[0]].diff(&cache[k]))
            .collect();
        let tables: Vec<_> = keys
            .iter()
            .map(|k| {
                cache[k]
                    .variants
                    .iter()
                    .map(|v| v.sizes)
                    .collect::<Vec<_>>()
            })
            .collect();
        let mut samples = vec![vec![]; keys.len()];
        if !inventory {
            assert!(
                matches!(keys.len(), 2 | 4)
                    && req.rounds > 0
                    && req.rounds.is_multiple_of(keys.len())
            );
            if ids.iter().any(|&id| id != 0) {
                for key in &keys {
                    cache.get_mut(key).unwrap().sample();
                }
                for r in 0..req.rounds {
                    let order: &[usize] = if keys.len() == 4 {
                        &[0, 1, 3, 2]
                    } else {
                        &[0, 1]
                    };
                    for &pos in order {
                        let k = (r + req.seed + pos) % keys.len();
                        samples[k].push(cache.get_mut(&keys[k]).unwrap().sample());
                    }
                }
            }
        }
        writeln!(
            out,
            "{}",
            json!({"case":name,"ids":ids,"census":census,"tables":tables,
            "changes":changes,"micros":compiled,"samples":samples})
        )
        .unwrap();
        out.flush().unwrap();
    }
}
