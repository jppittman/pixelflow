//! Look for strictly delayed credit in real two-application continuations.
use super::*;
use std::collections::HashMap;

pub(super) fn inventory() -> Vec<Source> {
    let inputs = joint_sweep::training();
    let held = flat::fixtures::evaluation()
        .into_iter()
        .map(|(n, _, k)| Source::kernel(n.into(), k).key())
        .collect::<BTreeSet<_>>();
    assert!(
        inputs.iter().all(|s| !held.contains(&s.key())),
        "held-out overlap"
    );
    inputs
}
fn images(pool: &mut HashMap<Vec<u8>, usize>, b: &Branch) -> usize {
    let next = pool.len();
    *pool.entry(b.result.image.clone()).or_insert(next)
}
fn signature(c: &Choice) -> Value {
    json!([c.label, format!("{:?}", c.target), c.binding])
}
fn same(a: &Choice, b: &Choice) -> bool {
    a.target == b.target && a.binding == b.binding
}
fn cert(a: &Choice, b: &Choice) -> bool {
    let id = b
        .key
        .support
        .iter()
        .find(|(p, _)| p == &[2, 0])
        .expect("second rule")
        .1;
    a.key.support.iter().any(|(p, v)| p[0] == 3 && *v == id)
}
pub(super) fn mine(dir: &Path) {
    let mut out = File::create_new(dir.join("mine.jsonl")).expect("new mine");
    let one = Control::new(1, 1);
    let two = Control::new(2, 1);
    for src in inventory()
        .into_iter()
        .filter(|s| s.name.ends_with("/single/xy"))
    {
        let seed = two.run(&src, &[]);
        let first = &seed.trace.frontiers[&2];
        eprintln!("UNLOCK {} {}", src.name, first.len());
        let mut pool = HashMap::new();
        let mut singles = Vec::new();
        let mut pairs = Vec::new();
        for (i, a) in first.iter().enumerate() {
            let mut step = a.clone();
            step.key.remaining = 1;
            let single = one.run(&src, &[step]);
            let single_id = images(&mut pool, &single);
            singles.push(json!([signature(a), single_id, single.result.log, a.key]));
            let branch = two.run(&src, std::slice::from_ref(a));
            let Some(second) = branch.trace.frontiers.get(&1) else {
                assert_eq!(branch.trace.committed.len(), 1);
                continue;
            };
            let mut ordinary = 0;
            for (j, b) in second.iter().enumerate() {
                let fresh = !first.iter().any(|p| same(p, b));
                if !fresh {
                    if ordinary >= 3 {
                        continue;
                    }
                    ordinary += 1;
                }
                let done = two.run(&src, &[a.clone(), b.clone()]);
                assert_eq!(done.trace.frontiers[&1], *second);
                let id = images(&mut pool, &done);
                if fresh || id == single_id {
                    pairs.push(json!([
                        i,
                        j,
                        signature(b),
                        id,
                        done.result.log,
                        fresh,
                        cert(a, b),
                        b.key
                    ]));
                }
            }
        }
        writeln!(out,"{}",json!({"name":src.name,"single":singles,"pair":pairs,"images":pool.len(),"neutral":images(&mut pool,&seed)})).expect("write mine");
    }
}

fn record(c: &Choice) -> Value {
    json!({"id":signature(c),"key":c.key})
}
fn action(b: &Branch) -> Value {
    json!({"steps":b.trace.committed.iter().map(record).collect::<Vec<_>>(),"native":b.result.log})
}
fn first_run(src: &Source, a: &Choice) -> Branch {
    let mut step = a.clone();
    step.key.remaining = 1;
    Control::new(1, 1).run(src, &[step])
}
fn repeatable(a: &Choice, b: &Choice) -> bool {
    a.label == b.label && a.target.class_id == b.target.class_id && a.binding == b.binding
}
fn active(b: &Branch) -> bool {
    let log = b.result.log["path"].as_array().expect("path");
    !log.is_empty() && log.iter().all(|p| p[2] == true)
}
/// Use the same legal alternative D at both continuations. Reject a
/// controller that also opens the match B or changes the baseline code.
fn control_pair(src: &Source, seed: &Branch, left: &Branch) -> Option<(Branch, Branch)> {
    let a = &left.trace.committed[0];
    let b = &left.trace.committed[1];
    let a0 = first_run(src, a);
    let initial = &seed.trace.frontiers[&2];
    let after = &left.trace.frontiers[&1];
    let two = Control::new(2, 1);
    for c in initial
        .iter()
        .filter(|c| c.target.class_id != a.target.class_id)
        .take(12)
    {
        let c0 = first_run(src, c);
        if c0.result.image != a0.result.image || !active(&c0) {
            continue;
        }
        let alt = two.run(src, std::slice::from_ref(c));
        let Some(next) = alt.trace.frontiers.get(&1) else {
            continue;
        };
        if next.iter().any(|n| repeatable(n, b)) {
            continue;
        }
        for d in after
            .iter()
            .filter(|d| {
                d.target.class_id != a.target.class_id && d.target.class_id != c.target.class_id
            })
            .take(16)
        {
            let Some(other) = next.iter().find(|u| same(d, u)) else {
                continue;
            };
            if !initial.iter().any(|v| same(v, d)) {
                continue;
            }
            let ad = two.run(src, &[a.clone(), d.clone()]);
            if ad.result.image != a0.result.image || !active(&ad) {
                continue;
            }
            let cd = two.run(src, &[c.clone(), other.clone()]);
            if cd.result.image == a0.result.image && active(&cd) {
                assert_eq!(left.trace.frontiers[&2], cd.trace.frontiers[&2]);
                assert_eq!(left.trace.frontiers[&1], ad.trace.frontiers[&1]);
                return Some((ad, cd));
            }
        }
    }
    None
}
pub(super) fn challenge(dir: &Path) {
    use std::io::{BufRead, BufReader};
    let mut credit = Credit {
        inventory: Inventory::First,
        clock: crate::joint::calibrated(),
        out: File::create_new(dir.join("delayed.jsonl")).expect("new delays"),
        pairs: vec![],
        seen: BTreeSet::new(),
    };
    let two = Control::new(2, 1);
    let mut plans = BufReader::new(File::open(dir.join("mine.jsonl")).expect("mine first")).lines();
    let mut audit = File::create_new(dir.join("declined.jsonl")).expect("audit log");
    for src in inventory()
        .into_iter()
        .filter(|s| s.name.ends_with("/single/xy"))
    {
        let log: Value =
            serde_json::from_str(&plans.next().expect("short corpus").expect("read mine"))
                .expect("parse mine");
        assert_eq!(log["name"], src.name);
        let singles = log["single"].as_array().expect("single");
        let neutral = log["neutral"].as_u64().expect("neutral");
        let seed = two.run(&src, &[]);
        let initial = &seed.trace.frontiers[&2];
        assert_eq!(initial.len(), singles.len());
        let mut prior = Vec::<Vec<u8>>::new();
        for x in log["pair"].as_array().expect("pairs") {
            let i = x[0].as_u64().expect("first index") as usize;
            let j = x[1].as_u64().expect("second index") as usize;
            if x[5] != true || singles[i][1] != neutral || singles.iter().any(|v| v[1] == x[3]) {
                continue;
            }
            let a = &initial[i];
            assert_eq!(signature(a), singles[i][0]);
            let branch = two.run(&src, std::slice::from_ref(a));
            let b = &branch.trace.frontiers[&1][j];
            assert_eq!(signature(b), x[2]);
            let context = format!("{}:{}:{i}:{j}", src.name, src.key());
            let ab = two.run(&src, &[a.clone(), b.clone()]);
            assert!(active(&ab), "unproductive delayed path");
            let reason = if initial.iter().any(|q| repeatable(q, b)) {
                Some("already applicable")
            } else if prior.contains(&ab.result.image) {
                Some("duplicate image")
            } else {
                None
            };
            if let Some(why) = reason {
                writeln!(audit, "{}", json!({"context":context,"why":why})).expect("write refusal");
                continue;
            }
            let Some((ad, cd)) = control_pair(&src, &seed, &ab) else {
                writeln!(
                    audit,
                    "{}",
                    json!({"context":context,"why":"no matched control"})
                )
                .expect("write refusal");
                continue;
            };
            assert_eq!(cd.result.image, seed.result.image);
            assert_ne!(ab.result.image, cd.result.image);
            prior.push(ab.result.image.clone());
            let (clocks, samples) = credit.clocks([&ab.result, &cd.result]);
            let pair = Pair {
                context,
                keys: [a.key.clone(), cd.trace.committed[0].key.clone()],
                clocks,
            };
            writeln!(credit.out,"{}",json!({"pair":pair,"closed":action(&cd),"open":action(&ad),"both":action(&ab),"samples":samples,"cert":cert(a,b),"frontier":[initial.len(),ab.trace.frontiers[&1].len(),cd.trace.frontiers[&1].len()]})).expect("write timing");
            credit.pairs.push(pair);
        }
        eprintln!("CHALLENGE {} {}", src.name, prior.len());
    }
    assert!(plans.next().is_none(), "extra source plans");
    assert!(!credit.pairs.is_empty(), "no exclusive paths");
    for (name, mode) in [("current", Mode::Current), ("future", Mode::Future)] {
        paths::fit(&credit.pairs, mode).save(&dir.join(format!("{name}.json")));
    }
}

/// Experimental upper bound. The next-action dictionary only receives
/// availability, never a time, native result or identifier of a kernel.
fn expanded(mut k: Key, indices: Option<&Value>) -> Key {
    if let Some(log) = indices {
        // The index is the position of the bound edit in the initial roster.
        let index = log["index"].as_u64().expect("first index");
        let rows = log["later"][index.to_string()]
            .as_array()
            .expect("missing continuation inventory");
        for r in rows {
            let id = r.as_u64().expect("later rule");
            let mut p = vec![3, u16::MAX];
            for chunk in id.to_be_bytes().as_chunks::<2>().0 {
                p.push(u16::from_be_bytes(*chunk));
            }
            k.support.push((p, id));
        }
        k.support.sort_unstable();
        k.support.dedup();
    }
    Key::from_support(k.remaining, k.support)
}
fn first_key(first: &[Choice], c: &Choice, log: Option<&Value>) -> Key {
    let i = first.iter().position(|u| u == c).expect("absent key");
    let v = log.map(|r| json!({"index":i,"later":r["later"]}));
    expanded(c.key.clone(), v.as_ref())
}
fn proposal(c: &[Choice], id: &Value) -> Choice {
    let a = c
        .iter()
        .find(|a| signature(a) == *id)
        .expect("missing bound edit");
    a.clone()
}
fn pairdata(raw: &[Value], mode: &str) -> Vec<Pair> {
    let mut pairs = Vec::new();
    for row in raw {
        let mut p: Pair = serde_json::from_value(row["pair"].clone()).expect("logged pair");
        if mode == "probe" {
            for (j, name) in ["a", "c"].iter().enumerate() {
                p.keys[j] = expanded(
                    p.keys[j].clone(),
                    Some(&json!({"index":row[name],"later":row["later"]})),
                );
            }
        }
        let mut second = p.clone();
        second.context.push_str(":continuation");
        second.keys = ["both", "open"].map(|s| {
            serde_json::from_value(row[s]["steps"][1]["key"].clone()).expect("second key")
        });
        pairs.extend([p, second]);
    }
    pairs
}
/// A new hardware window on complete, already measured programs.
/// Count each terminal clock once for reporting, even when it teaches
/// separate earlier and later decisions.
pub(super) fn overfit(dir: &Path) {
    let raw: Vec<Value> =
        serde_json::from_reader(File::open(dir.join("cases.json")).expect("read cases"))
            .expect("parse");
    let srcs = inventory();
    let mut out = File::create_new(dir.join("replay.jsonl")).expect("new replay");
    let two = Control::new(2, 1);
    let mut clock = crate::joint::calibrated();
    let mut heads = vec![];
    for (name, mode) in [
        ("current", Mode::Current),
        ("future", Mode::Future),
        ("probe", Mode::Future),
    ] {
        let pairs = pairdata(&raw, name);
        let h = paths::fit(&pairs, mode);
        h.save(&dir.join(format!("{name}.json")));
        let perfect = raw
            .iter()
            .map(|r| {
                let local = pairdata(std::slice::from_ref(r), name);
                let single = paths::fit(&local, mode);
                json!({"context":local[0].context,"model":single})
            })
            .collect::<Vec<_>>();
        serde_json::to_writer(
            File::create_new(dir.join(format!("{name}-single.json"))).expect("local log"),
            &perfect,
        )
        .expect("write");
        heads.push((name, h));
    }
    for (number, row) in raw.iter().enumerate() {
        let src = srcs
            .iter()
            .find(|s| row["name"] == s.name)
            .expect("unknown kernel");
        let seed = two.run(src, &[]);
        let first = &seed.trace.frontiers[&2];
        let a = proposal(first, &row["both"]["steps"][0]["id"]);
        let c = proposal(first, &row["closed"]["steps"][0]["id"]);
        let path = two.run(src, std::slice::from_ref(&a));
        let second = &path.trace.frontiers[&1];
        let b = proposal(second, &row["both"]["steps"][1]["id"]);
        let d = proposal(second, &row["open"]["steps"][1]["id"]);
        let ab = two.run(src, &[a.clone(), b.clone()]);
        let (ad, cd) = control_pair(src, &seed, &ab).expect("matched program no longer available");
        assert_eq!(ad.trace.committed[1], d);
        assert_eq!(cd.trace.committed[0], c);
        assert_eq!(cd.result.image, seed.result.image);
        let (validation, samples) = measured(&mut clock, [&ab.result, &cd.result], number);
        let mut arms = Vec::new();
        for (name, h) in &heads {
            let log = (*name == "probe").then_some(row);
            let q = |k: &Choice| h.priority(&first_key(first, k, log));
            let ranks = [q(&a), q(&c), h.priority(&b.key), h.priority(&d.key)];
            let start = first.iter().min_by_key(|x| q(x)).expect("first").clone();
            let next = two.run(src, std::slice::from_ref(&start));
            let final_op = next.trace.frontiers[&1]
                .iter()
                .min_by_key(|x| h.priority(&x.key))
                .expect("last")
                .clone();
            let deployed = if log.is_none() {
                let mut plain = Control::new(2, 1);
                plain.policy = Some(Arc::new(h.clone()));
                let live = plain.run(src, &[]);
                assert_eq!(
                    live.trace.committed,
                    [start, final_op],
                    "did not commit actual best"
                );
                live
            } else {
                two.run(src, &[start, final_op])
            };
            let (elapsed, sample) = if deployed.result.image == ab.result.image {
                (validation, Value::Null)
            } else {
                measured(&mut clock, [&deployed.result, &cd.result], number)
            };
            arms.push(json!({"mode":name,"ranks":ranks,"path":action(&deployed),"matched":deployed.result.image==ab.result.image,"clocks":elapsed,"samples":sample}));
        }
        writeln!(out,"{}",json!({"name":src.name,"validation":validation,"samples":samples,"arms":arms,"neutral":action(&seed)})).expect("write result");
    }
}

struct Lesson {
    view: View,
    probe: bool,
    name: String,
    rosters: [Vec<Key>; 2],
    chosen: [usize; 2],
    target: Branch,
}
impl Lesson {
    fn rows(&self) -> Vec<(Key, bool)> {
        let mut rows = Vec::new();
        for (roster, &i) in self.rosters.iter().zip(&self.chosen) {
            for (j, key) in roster[..=i].iter().enumerate() {
                rows.push((key.clone(), j == i));
            }
        }
        rows
    }
    fn evaluate(&self, model: &paths::Head, src: &Source) -> Value {
        let winners = self.rosters.each_ref().map(|k| {
            let scores = model.packed(k);
            (0..scores.len())
                .min_by_key(|i| scores[*i])
                .expect("no winner")
        });
        let matched = winners == self.chosen;
        let mut two = Control::new(2, 1);
        two.view = self.view;
        let actual = if !self.probe {
            let mut live = two;
            live.policy = Some(Arc::new(model.clone()));
            live.run(src, &[])
        } else {
            let a = &self.target.trace.frontiers[&2][winners[0]];
            let root = two.run(src, std::slice::from_ref(a));
            let b = root.trace.frontiers[&1]
                .iter()
                .min_by_key(|k| model.priority(&k.key))
                .unwrap();
            two.run(src, &[a.clone(), b.clone()])
        };
        if matched {
            assert_eq!(actual.trace.committed, self.target.trace.committed);
            assert_eq!(actual.result.image, self.target.result.image);
        }
        json!({"name":self.name,"matches":self.rosters.each_ref().map(|k|k.len()),"selected_on_teacher_frontiers":winners,"teacher":self.chosen,"path_match":matched,"image_match":actual.result.image==self.target.result.image,"actual":action(&actual)})
    }
}

pub(super) fn frontier(dir: &Path) {
    let raw: Vec<Value> =
        serde_json::from_reader(File::open(dir.join("cases.json")).expect("read cases"))
            .expect("parse");
    let srcs = inventory();
    let mut out = File::create_new(dir.join("frontier.jsonl")).expect("new frontier");
    for (name, mode) in [
        ("current", Mode::Current),
        ("future", Mode::Future),
        ("probe", Mode::Future),
        ("ordered", Mode::Current),
    ] {
        let mut jobs = Vec::new();
        for row in &raw {
            let src = srcs
                .iter()
                .find(|s| row["name"] == s.name)
                .expect("unknown kernel");
            let probe = (name == "probe").then_some(row);
            let mut two = Control::new(2, 1);
            if name == "ordered" {
                two.view = View::Ordered;
            }
            let first = two.run(src, &[]);
            let a = proposal(&first.trace.frontiers[&2], &row["both"]["steps"][0]["id"]);
            let root = two.run(src, std::slice::from_ref(&a));
            let b = proposal(&root.trace.frontiers[&1], &row["both"]["steps"][1]["id"]);
            let target = two.run(src, &[a, b]);
            let positions = [2, 1].map(|r| {
                target.trace.frontiers[&r]
                    .iter()
                    .position(|x| x == &target.trace.committed[2 - r as usize])
                    .expect("missing path")
            });
            let f = &target.trace.frontiers[&2];
            let rosters = [
                f.iter().map(|x| first_key(f, x, probe)).collect(),
                target.trace.frontiers[&1]
                    .iter()
                    .map(|x| x.key.clone())
                    .collect(),
            ];
            jobs.push((
                src,
                Lesson {
                    view: two.view,
                    probe: probe.is_some(),
                    name: src.name.clone(),
                    rosters,
                    chosen: positions,
                    target,
                },
            ));
        }
        let mut rows = Vec::new();
        let mut accepted = Vec::new();
        for (src, l) in &jobs {
            let local = l.rows();
            let alone = match paths::interpolate(&local, mode) {
                Ok(h) => json!({"head":h,"replay":l.evaluate(&h,src)}),
                Err(row) => json!({"conflicting_row":row}),
            };
            let before = rows.len();
            rows.extend(local);
            let conflict = paths::interpolate(&rows, mode).err();
            if conflict.is_some() {
                rows.truncate(before);
            } else {
                accepted.push(l.name.clone());
            }
            writeln!(
                out,
                "{}",
                json!({"mode":name,"name":l.name,"local":alone,"joint_conflict":conflict})
            )
            .expect("write");
        }
        assert!(!accepted.is_empty(), "no realizable teaching paths");
        let joint = paths::interpolate(&rows, mode).expect("admitted system changed");
        joint.save(&dir.join(format!("frontier-{name}.json")));
        let results = jobs
            .iter()
            .map(|(src, l)| l.evaluate(&joint, src))
            .collect::<Vec<_>>();
        writeln!(out,"{}",json!({"mode":name,"admitted_in_order":accepted,"constraints":rows.len(),"replay":results})).expect("write");
    }
}

pub(super) fn reconstruct(src: &Source, row: &Value) -> [Branch; 2] {
    let two = Control::new(2, 1);
    let first = two.run(src, &[]);
    ["both", "closed"].map(|name| {
        let steps = &row[name]["steps"];
        let a = proposal(&first.trace.frontiers[&2], &steps[0]["id"]);
        let next = two.run(src, std::slice::from_ref(&a));
        let b = proposal(&next.trace.frontiers[&1], &steps[1]["id"]);
        two.run(src, &[a, b])
    })
}
