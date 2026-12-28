//! Deliberately choose one reproducible delayed win per training source.
//! Selection is frozen before the rankers see any verification windows.
use super::*;
use std::io::{BufRead, BufReader};

fn rows(path: &Path) -> impl Iterator<Item = Value> {
    BufReader::new(File::open(path).expect("open measured path log"))
        .lines()
        .map(|line| {
            serde_json::from_str(&line.expect("read measured path")).expect("decode measured path")
        })
}

/// Compare challenger/incumbent ratios exactly, including large counters.
fn slower([x, y]: [u64; 2], [a, b]: [u64; 2]) -> bool {
    u128::from(x) * u128::from(b) > u128::from(a) * u128::from(y)
}

fn worst(c: Clocks) -> [u64; 2] {
    assert!(
        !c.same_image && c.windows.iter().flatten().all(|n| *n > 0),
        "no delayed timing"
    );
    let [a, b] = c.windows;
    if slower(a, b) { a } else { b }
}

fn attach(row: &mut Value, source: &Value) {
    let singles = source["single"].as_array().expect("first actions");
    for (field, arm) in [("a", "both"), ("c", "closed")] {
        let action = &row[arm]["steps"][0]["id"];
        row[field] = json!(
            singles
                .iter()
                .position(|s| &s[0] == action)
                .expect("first action missing from inventory")
        );
    }
    // The offline probe may read later rule availability, never a result.
    let mut later = vec![BTreeSet::new(); singles.len()];
    for p in source["pair"].as_array().expect("seconds") {
        if p[5].as_bool().expect("novelty") {
            let key: Key = serde_json::from_value(p[7].clone()).expect("continuation key");
            let rule = key
                .support
                .iter()
                .find(|(p, _)| p == &[2, 0])
                .expect("continuation rule")
                .1;
            let i = usize::try_from(p[0].as_u64().expect("parent")).expect("index");
            later[i].insert(rule);
        }
    }
    row["name"] = source["name"].clone();
    row["later"] = json!(later.into_iter().enumerate().collect::<BTreeMap<_, _>>());
}

pub(super) fn select(dir: &Path) {
    let mut best = BTreeMap::new();
    for row in rows(&dir.join("delayed.jsonl")) {
        let pair: Pair = serde_json::from_value(row["pair"].clone()).expect("measured pair");
        let name = pair
            .context
            .split_once(':')
            .expect("source context")
            .0
            .to_owned();
        let ratio = worst(pair.clocks);
        if slower(ratio, [99, 100]) {
            continue;
        }
        if best.get(&name).is_some_and(|(old, _)| !slower(*old, ratio)) {
            continue;
        }
        best.insert(name, (ratio, row));
    }
    let mut selected = Vec::new();
    for source in rows(&dir.join("mine.jsonl")) {
        let name = source["name"].as_str().expect("missing source");
        if let Some((_, mut row)) = best.remove(name) {
            attach(&mut row, &source);
            selected.push(row);
        } else {
            eprintln!("PATH_NO_TEACHER {name}");
        }
    }
    assert!(best.is_empty(), "unknown training sources");
    assert!(!selected.is_empty(), "no delayed wins >=1% in both windows");
    serde_json::to_writer(
        File::create_new(dir.join("cases.json")).expect("fresh cases file"),
        &selected,
    )
    .expect("write selected paths");
}
