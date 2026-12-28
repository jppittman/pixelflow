//! A forced witness is a complete, acyclic, one-choice-per-class program
//! rooted at the original output, containing the requested member. Pin
//! ancestors too when the incumbent never evaluates the requested class.
//! The saved production map supplies all unconstrained choices where possible.
use super::*;
use pixelflow_search::egraph::native::{EClassId as Id, EGraph, Optimized, witness};
use std::collections::{BinaryHeap, HashMap};
use std::fs;
type Map = Vec<Option<usize>>;
type Pin = (Id, usize);

struct Space {
    g: EGraph,
    root: Id,
    win: Optimized,
    nodes: Vec<Vec<ENode>>,
    // Canonical ordered node -> class and member, scoped to this graph only.
    lookup: HashMap<ENode, Vec<Pin>>,
    parents: Vec<Vec<Pin>>,
    // Fewest changed ancestor choices, then shortest path.
    paths: Vec<Option<Vec<Pin>>>,
}

fn routes(root: Id, nodes: &[Vec<ENode>], choices: &Map) -> Vec<Option<Vec<Pin>>> {
    let mut paths = vec![None; nodes.len()];
    let mut queue = BinaryHeap::new();
    queue.push(Reverse((0, 0, root, Vec::new())));
    while let Some(Reverse((edits, depth, c, path))) = queue.pop() {
        if paths[c.index()].is_some() {
            continue;
        }
        for (i, n) in nodes[c.index()].iter().enumerate() {
            for &kid in n.children_slice() {
                if paths[kid.index()].is_some() {
                    continue;
                }
                let mut next = path.clone();
                next.push((c, i));
                let changed = usize::from(choices[c.index()] != Some(i));
                queue.push(Reverse((edits + changed, depth + 1, kid, next)));
            }
        }
        paths[c.index()] = Some(path);
    }
    paths
}

impl Space {
    fn search(src: &Source, dir: &Path, profile: &str, slot: usize, expected: &Value) -> Self {
        let head: Head = serde_json::from_str(&read_to_string(dir.join(profile)).unwrap()).unwrap();
        assert_eq!(head.labels, roster().0);
        assert_eq!(head.live.len(), head.labels.len());
        assert_eq!(head.columns.len(), head.labels.len());
        let arm = Arm::Learned(Arc::new(head));
        let start = Instant::now();
        let term = src.a.term(src.r);
        let mut opt = optimizer();
        let (mut g, seed) = seed_with_witness(term, &opt).expect("production seed");
        let q = query(term);
        g.rank_bound_edits(move |b| arm.order(q, b));
        opt = opt.hard_ceiling(WALL.checked_sub(start.elapsed()).expect("budget for setup"));
        let stats = opt.saturate_term(&mut g);
        let g = g.into_graph();
        let root = g.find(seed.root);
        let win = opt.extract(&g, root, stats);
        let (a, r) = win.to_arena(&g, root);
        let (a, r) = a.relink(r, src.a.buffers(), src.a.uniforms());
        let (a, r) = pixelflow_ir::passes::lower_dwrt_owned(&a, r).expect("lower baseline");
        let code = pixelflow_codegen::jit_cache::FrameImages::new(None)
            .profile_extracted(a.term(r), SHAPE)
            .expect("emit baseline");
        let elapsed = start.elapsed();
        assert!(
            elapsed <= WALL,
            "incumbent exceeded compile budget {elapsed:?}"
        );
        assert!(win.stats.applications <= CAP);
        let log = &expected["compile"][slot];
        assert_eq!(log["applications"], win.stats.applications);
        assert_eq!(log["classes"], win.stats.classes);
        assert_eq!(log["unions"], win.stats.unions);
        assert_eq!(log["key"], a.term(r).key().bits());
        let earlier = fs::read(dir.join(format!("images/{}.{slot}.bin", src.name))).unwrap();
        assert!(code.code.as_bytes() == earlier, "incumbent image drift");
        let space = Self::index(g, root, win);
        eprintln!(
            "{} {} matched original {} applications, {} active, {} reachable, {} total members",
            src.name,
            profile,
            space.win.stats.applications,
            space.win.selected_nodes().count(),
            space.paths.iter().flatten().count(),
            space.nodes.iter().map(Vec::len).sum::<usize>()
        );
        space
    }
    fn index(g: EGraph, root: Id, win: Optimized) -> Self {
        let mut lookup: HashMap<ENode, Vec<Pin>> = HashMap::new();
        let mut nodes = vec![vec![]; g.num_classes()];
        let mut parents = vec![vec![]; g.num_classes()];
        for c in g.class_ids().filter(|&c| g.find(c) == c) {
            for (i, n) in g.nodes(c).enumerate() {
                let node = g.canonical_node(*n);
                let entries = lookup.entry(node).or_default();
                if let Some(old) = entries.last()
                    && old.0 != c
                {
                    eprintln!("multiple classes for {node:?}, {old:?} and {c:?}");
                }
                entries.push((c, i));
                nodes[c.index()].push(node);
                for child in node.children_slice() {
                    parents[child.index()].push((c, i));
                }
            }
        }
        let paths = routes(root, &nodes, &win.choices().to_vec());
        Self {
            g,
            root,
            win,
            nodes,
            lookup,
            parents,
            paths,
        }
    }
    // Test representability by rebuilding the complete ordered term in the
    // other graph. A repeated class may have only one chosen implementation.
    fn project(&self, source: &Self, map: &Map, live: &[Id]) -> Result<Map, String> {
        // A bounded run can end with several owners of the same canonical
        // node. Try every consistent embedding without merging those owners.
        let ids = vec![None; source.nodes.len()];
        let mapped = vec![None; self.nodes.len()];
        let mut pending = vec![(0, ids, mapped)];
        let mut reason = None;
        'branch: while let Some((start, mut ids, mut mapped)) = pending.pop() {
            for (pos, &c) in live.iter().enumerate().skip(start) {
                let mut node = source.nodes[c.index()][map[c.index()].unwrap()];
                for kid in node.children_slice_mut() {
                    *kid = ids[kid.index()].expect("children precede parent");
                }
                let Some(options) = self.lookup.get(&node) else {
                    reason = Some(format!("absent {node:?}"));
                    continue 'branch;
                };
                let mut candidates = options.iter().copied().filter(|&(d, j)| {
                    mapped[d.index()].is_none_or(|old| old == j)
                        && (c != source.root || d == self.root)
                });
                let Some((d, j)) = candidates.next() else {
                    reason = Some(format!("incompatible class or root for {node:?}"));
                    continue 'branch;
                };
                for (alt, k) in candidates {
                    let (mut copy, mut alt_map) = (ids.clone(), mapped.clone());
                    copy[c.index()] = Some(alt);
                    alt_map[alt.index()] = Some(k);
                    pending.push((pos + 1, copy, alt_map));
                }
                ids[c.index()] = Some(d);
                mapped[d.index()] = Some(j);
            }
            assert_eq!(ids[source.root.index()], Some(self.root));
            return Ok(mapped);
        }
        Err(reason.expect("a rejected embedding must give a reason"))
    }

    // Admit an e-class only once all children of a permitted member have
    // finite proofs. The least fixed point decides feasibility with these
    // pins, including in the presence of cycles.
    fn finite(&self, pins: &[Pin]) -> Option<Map> {
        let mut locked = vec![None; self.nodes.len()];
        for &(c, j) in pins {
            assert!(locked[c.index()].replace(j).is_none());
        }
        let mut output = vec![None; self.nodes.len()];
        loop {
            let mut change = false;
            for (k, options) in self.nodes.iter().enumerate() {
                if options.is_empty() || output[k].is_some() {
                    continue;
                }
                let allowed = |&i: &usize| {
                    locked[k].is_none_or(|j| i == j)
                        && options[i]
                            .children_slice()
                            .iter()
                            .all(|c| output[c.index()].is_some())
                };
                let preferred = self.win.choices()[k].filter(allowed);
                if let Some(i) = preferred.or_else(|| (0..options.len()).find(allowed)) {
                    output[k] = Some(i);
                    change = true;
                }
            }
            if pins.iter().all(|p| output[p.0.index()].is_some())
                && output[self.root.index()].is_some()
            {
                return Some(output);
            }
            if !change {
                return None;
            }
        }
    }
    // Explore other simple paths only when the least-change path could not
    // be completed. Infeasibility under a prefix persists with extra pins.
    fn alternate(&self, pins: &mut Vec<Pin>) -> Option<Map> {
        let finite = self.finite(pins)?;
        let c = pins.last().unwrap().0;
        if c == self.root {
            return Some(finite);
        }
        for &parent in &self.parents[c.index()] {
            if self.paths[parent.0.index()].is_none() || pins.iter().any(|p| p.0 == parent.0) {
                continue;
            }
            pins.push(parent);
            if let Some(map) = self.alternate(pins) {
                return Some(map);
            }
            pins.pop();
        }
        None
    }
    fn force(&self, target: Pin) -> Option<(Map, Vec<Pin>, &'static str)> {
        let mut pins = self.paths[target.0.index()]
            .as_ref()
            .expect("reachable")
            .clone();
        pins.push(target);
        let mut m = self.win.choices().to_vec();
        for &(c, i) in &pins {
            m[c.index()] = Some(i);
        }
        let costs = &pixelflow_codegen::platform_search_model().costs;
        if witness::cost_if_well_founded(&self.g, self.root, &m, costs, SHAPE).is_some() {
            return Some((m, pins, "direct"));
        }
        if let Some(m) = self.finite(&pins) {
            return Some((m, pins, "repair"));
        }
        let mut other = vec![target];
        self.alternate(&mut other).map(|m| (m, other, "reroute"))
    }
}

fn pin_list(pins: &[Pin]) -> Vec<(usize, usize)> {
    pins.iter().map(|(c, i)| (c.index(), *i)).collect()
}

struct Catalog<'a> {
    file: File,
    dir: &'a Path,
    src: &'a Source,
    images: HashMap<Vec<u8>, usize>,
    products: Vec<Product>,
}
impl Catalog<'_> {
    fn add(&mut self, space: &Space, other: &Space, map: Map, mut record: Value) -> usize {
        let costs = &pixelflow_codegen::platform_search_model().costs;
        let cost = witness::cost_if_well_founded(&space.g, space.root, &map, costs, SHAPE)
            .expect("invalid forced program");
        let live = witness::reachable_under(&space.g, space.root, &map);
        let mut picks = Vec::new();
        let mut changes = Vec::new();
        for &c in &live {
            let i = map[c.index()].unwrap();
            picks.push((c.index(), i));
            if space.win.choices()[c.index()] != Some(i) {
                let node = space.nodes[c.index()][i];
                changes.push(json!({"class":c.index(),"member":i,"node":format!("{node:?}")}));
            }
        }
        if let Some(target) = record["target"].as_array() {
            let k = target[0].as_u64().unwrap() as usize;
            let j = target[1].as_u64().unwrap() as usize;
            assert!(picks.contains(&(k, j)), "forced member absent from output");
        }
        let (a, r) = witness::arena_of(&space.g, space.root, &map);
        let (a, r) = a.relink(r, self.src.a.buffers(), self.src.a.uniforms());
        let term_key = a.term(r).key().bits();
        let miss = match other.project(space, &map, &live) {
            Err(reason) => Some(reason),
            Ok(proof) => {
                let (b, t) = witness::arena_of(&other.g, other.root, &proof);
                let (b, t) = b.relink(t, self.src.a.buffers(), self.src.a.uniforms());
                assert_eq!(
                    term_key,
                    b.term(t).key().bits(),
                    "other graph changed projected candidate"
                );
                None
            }
        };
        let (a, r) = pixelflow_ir::passes::lower_dwrt_owned(&a, r).expect("forced lowering");
        assert_eq!(a.uniforms(), self.src.a.uniforms(), "caller binding order");
        let code = pixelflow_codegen::jit_cache::FrameImages::new(None)
            .profile_extracted(a.term(r), SHAPE)
            .expect("emit alternative");
        let image = code.code.as_bytes();
        let key = a.term(r).key().bits();
        let id = if let Some(&old) = self.images.get(image) {
            old
        } else {
            let id = self.products.len();
            fs::write(self.dir.join(format!("{id}.bin")), image).unwrap();
            self.images.insert(image.to_vec(), id);
            self.products.push(Product {
                a,
                r,
                log: Value::Null,
                image: image.to_vec(),
            });
            id
        };
        assert!(record["side"].is_string());
        record["program"] = json!({"image":id,"term":term_key,"key":key,"other_miss":miss,"cost":cost.dag,"tree":cost.tree,"critical_path":cost.critical_path,
            "bytes":image.len(),"spills":code.spill_count,"frame":code.frame_bytes,"picks":picks,"changes":changes});
        writeln!(self.file, "{record}").unwrap();
        id
    }
    fn all(&mut self, side: &str, space: &Space, other: &Space) {
        let mut counts = [0; 3];
        let incumbent = space
            .win
            .selected_nodes()
            .map(|(c, _)| c)
            .collect::<BTreeSet<_>>();
        for c in space.g.class_ids().filter(|&c| space.g.find(c) == c) {
            let active = incumbent.contains(&c);
            for (j, node) in space.nodes[c.index()].iter().enumerate() {
                if active && space.win.choices()[c.index()] == Some(j) {
                    continue;
                }
                let mut rec = json!({"side":side,"target":[c.index(),j],"node":format!("{node:?}"),"active":active});
                if space.paths[c.index()].is_none() {
                    counts[0] += 1;
                    rec["reason"] = json!("no path from root");
                } else if let Some((m, pins, mode)) = space.force((c, j)) {
                    counts[2] += 1;
                    rec["mode"] = json!(mode);
                    rec["pins"] = json!(pin_list(&pins));
                    self.add(space, other, m, rec);
                    continue;
                } else {
                    counts[1] += 1;
                    rec["reason"] = json!("no acyclic rooted choice map");
                }
                writeln!(self.file, "{rec}").unwrap();
            }
        }
        assert_eq!(
            counts.iter().sum::<usize>() + incumbent.len(),
            space.nodes.iter().map(Vec::len).sum::<usize>()
        );
        eprintln!(
            "{} {side} disconnected {} impossible {} forced {} total images {}",
            self.src.name,
            counts[0],
            counts[1],
            counts[2],
            self.products.len()
        );
    }
}

fn block(
    clock: &mut BenchSession,
    products: &[Product],
    ids: &[usize],
    seed: u64,
    rounds: usize,
) -> Value {
    let run = clock
        .interleave_lattice(
            ids.iter().map(|&i| (&products[i].a, products[i].r)),
            SHAPE,
            seed,
            rounds,
        )
        .expect("time complete forced programs");
    assert_eq!(run.timings.len(), ids.len());
    let times=run.timings.iter().enumerate().map(|(pos,t)|{
        assert_eq!(ids[t.identical_to],ids[pos],"unstable image");
        assert_eq!(t.bytes,products[ids[pos]].image.len());
        assert_eq!(t.samples.len(),rounds);
        json!({"image":ids[pos],"samples":t.samples.iter().map(|x|ticks(x.get())).collect::<Vec<_>>(),"different":t.num.changed_outputs,"nonfinite":t.num.nonfinite_mismatches,"max_abs":t.num.max_abs,"spills":t.spill_count})
    }).collect::<Vec<_>>();
    json!({"seed":seed,"timings":times,"reps":run.reps,"source_nonfinite":run.source_nonfinite})
}

pub(super) fn run(dir: &Path, mode: &str) {
    let name = std::env::var("PF_FORCE_SHADER").expect("set PF_FORCE_SHADER");
    // Initialize the same runtime vocabulary and calibration as the recorded run
    // before constructing kernels with freshly allocated uniform identities.
    let _ = roster();
    let mut clock = crate::joint::calibrated();
    let (name, _, kernel) = flat::fixtures::evaluation()
        .into_iter()
        .find(|p| p.0 == name)
        .expect("known shader");
    let src = Source::kernel(name.into(), kernel);
    let expected = values(&dir.join("held.jsonl"))
        .into_iter()
        .find(|v| v["source"] == name)
        .unwrap();
    assert_eq!(src.key(), expected["key"]);
    let learned = Space::search(&src, dir, "head.json", 3, &expected);
    let prior = Space::search(&src, dir, "prior.json", 2, &expected);
    let out = dir.join(name);
    if mode == "sweeps" {
        return sweeps(&out, &src, &learned, &prior, &mut clock);
    }
    if mode == "confirm" {
        return validate(&out, &src, &learned, &prior, &mut clock);
    }
    create_dir(&out).unwrap();
    let mut cat = Catalog {
        src: &src,
        dir: &out,
        images: HashMap::new(),
        products: Vec::new(),
        file: File::create_new(out.join("members.jsonl")).unwrap(),
    };
    let mut baseline = vec![];
    for (side, s, o) in [("learned", &learned, &prior), ("static", &prior, &learned)] {
        let id = cat.add(
            s,
            o,
            s.win.choices().to_vec(),
            json!({"mode":"incumbent","side":side}),
        );
        let slot = if side == "learned" { 3 } else { 2 };
        assert!(
            cat.products[id].image
                == fs::read(dir.join(format!("images/{name}.{slot}.bin"))).unwrap()
        );
        if !baseline.contains(&id) {
            baseline.push(id);
        }
    }
    cat.all("learned", &learned, &prior);
    cat.all("static", &prior, &learned);
    let mut candidates = (baseline.len()..cat.products.len()).collect::<Vec<_>>();
    let mut f = File::create_new(out.join("screen.jsonl")).unwrap();
    let mut rng = super::super::super::Rng(1432);
    for pass in 0..2 {
        rng.shuffle(&mut candidates);
        for (k, batch) in candidates.chunks(10).enumerate() {
            let mut ids = baseline.clone();
            ids.extend_from_slice(batch);
            let seed = 31721 + pass * 10_000 + k as u64;
            writeln!(f, "{}", block(&mut clock, &cat.products, &ids, seed, 12)).unwrap();
        }
    }
    fs::write(out.join("done"), format!("{}\n", cat.products.len())).unwrap();
    eprintln!("{name} finished {} programs", cat.products.len());
}

// Confirm a frozen shortlist in fresh processes. Rebuild each complete
// choice map, verify its native bytes, and put a second independently
// compiled copy of the incumbent in every randomized timing block.
fn reload(src: &Source, space: &Space, entry: &Value, out: &Path) -> Product {
    let p = &entry["program"];
    let ids = space
        .g
        .class_ids()
        .map(|c| (c.index(), c))
        .collect::<BTreeMap<_, _>>();
    let mut map = vec![None; space.nodes.len()];
    let picks: Vec<(usize, usize)> = serde_json::from_value(p["picks"].clone()).unwrap();
    for &(k, j) in &picks {
        assert_eq!(space.g.find(ids[&k]).index(), k);
        assert!(map[k].replace(j).is_none());
    }
    let term = witness::reachable_under(&space.g, space.root, &map);
    assert_eq!(term.len(), picks.len());
    let (a, r) = witness::arena_of(&space.g, space.root, &map);
    let (a, r) = a.relink(r, src.a.buffers(), src.a.uniforms());
    assert_eq!(a.term(r).key().bits(), p["term"]);
    let (a, r) = pixelflow_ir::passes::lower_dwrt_owned(&a, r).expect("lower frozen candidate");
    assert_eq!(a.term(r).key().bits(), p["key"]);
    let code = pixelflow_codegen::jit_cache::FrameImages::new(None)
        .profile_extracted(a.term(r), SHAPE)
        .expect("recompile candidate");
    let image = fs::read(out.join(format!("{}.bin", p["image"]))).unwrap();
    assert!(
        code.code.as_bytes() == image,
        "selected code changed between windows"
    );
    Product {
        a,
        r,
        log: Value::Null,
        image,
    }
}

fn validate(out: &Path, src: &Source, learned: &Space, prior: &Space, clock: &mut BenchSession) {
    let window: u64 = std::env::var("PF_FORCE_WINDOW").unwrap().parse().unwrap();
    let entries = values(&out.join("members.jsonl"));
    let finalists: Vec<usize> = serde_json::from_str(
        &read_to_string(out.join(if window < 2 {
            "finalists.json"
        } else {
            "validation.json"
        }))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(finalists[0], 0);
    assert_eq!(
        finalists.len(),
        finalists.iter().collect::<BTreeSet<_>>().len()
    );
    let products = finalists
        .iter()
        .map(|&id| {
            let e = entries
                .iter()
                .find(|r| r["program"]["image"] == id)
                .expect("missing frozen candidate");
            let space = match e["side"].as_str().unwrap() {
                "learned" => learned,
                "static" => prior,
                other => panic!("bad side {other}"),
            };
            reload(src, space, e, out)
        })
        .collect::<Vec<_>>();
    let mut log = File::create_new(out.join(format!("confirm-{window}.jsonl"))).unwrap();
    let mut rng = super::super::super::Rng(47831 + window * 406);
    let mut ids = (1..products.len()).collect::<Vec<_>>();
    for b in 0..8 {
        rng.shuffle(&mut ids);
        let mut order = vec![0];
        order.extend_from_slice(&ids);
        order.push(0);
        let mut record = block(clock, &products, &order, 471089 + window * 1024 + b, 24);
        for (t, i) in record["timings"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .zip(order)
        {
            t["image"] = json!(finalists[i]);
        }
        writeln!(log, "{record}").unwrap();
    }
    eprintln!(
        "{} verified {} images window {window}",
        src.name,
        products.len()
    );
}

// Cross each expression with both legal sweep orders. Only the sweep
// weights change. Later code generation (e.g. grouping) follows normally.
fn sweeps(out: &Path, src: &Source, learned: &Space, prior: &Space, clock: &mut BenchSession) {
    use pixelflow_codegen::jit_cache::FrameImages;
    use pixelflow_pipeline::jit_bench::lattice::Trial;
    use pixelflow_search::{egraph::decision::Site, runtime::tiles::sweep::Weights};
    let window: u64 = std::env::var("PF_FORCE_WINDOW").unwrap().parse().unwrap();
    let entries = values(&out.join("members.jsonl"));
    let ids: Vec<usize> =
        serde_json::from_str(&read_to_string(out.join("validation.json")).unwrap()).unwrap();
    let model = pixelflow_codegen::platform_search_model();
    let mut rows = model.clone();
    let mut cols = model.clone();
    let extra = Weights {
        stores: 1,
        ..Weights::ZERO
    };
    rows.sweep.rows = Weights::ZERO;
    rows.sweep.columns = extra;
    cols.sweep.rows = extra;
    cols.sweep.columns = Weights::ZERO;
    let mut log = File::create_new(out.join(format!("sweep-{window}.jsonl"))).unwrap();
    let mut programs = Vec::new();
    for &id in &ids {
        let e = entries
            .iter()
            .find(|r| r["program"]["image"] == id)
            .unwrap();
        let s = match e["side"].as_str().unwrap() {
            "learned" => learned,
            "static" => prior,
            other => panic!("bad side {other}"),
        };
        let p = reload(src, s, e, out);
        let t = p.a.term(p.r);
        let capture = Arc::new(Mutex::new(Vec::new()));
        let shared = capture.clone();
        let audit=model.clone().observe(move |obs|{
            if let Site::SweepRows(..)|Site::SweepColumns(..)=obs.site{
                shared.lock().unwrap().push(json!({"site":obs.site.row(),"score":obs.score,"inputs":obs.inputs,"columns":obs.columns,"weights":obs.weights}));
            }
        });
        let native = FrameImages::new(Some(&audit))
            .profile_extracted(t, SHAPE)
            .unwrap();
        assert!(native.code.as_bytes() == p.image);
        let x = FrameImages::new(Some(&rows))
            .profile_extracted(t, SHAPE)
            .unwrap();
        let y = FrameImages::new(Some(&cols))
            .profile_extracted(t, SHAPE)
            .unwrap();
        assert!(
            x.code.as_bytes() != y.code.as_bytes(),
            "sweep reversal failed"
        );
        let order = if p.image == x.code.as_bytes() {
            "rows"
        } else {
            assert!(p.image == y.code.as_bytes());
            "columns"
        };
        let prices = capture.lock().unwrap();
        assert_eq!(prices.len(), 2);
        writeln!(log,"{}",json!({"image":id,"baseline":order,"prices":*prices,"rows_bytes":x.code.as_bytes().len(),"columns_bytes":y.code.as_bytes().len()})).unwrap();
        for (label, c) in [("rows", x), ("columns", y)] {
            let path = out.join(format!("{id}-{label}.bin"));
            if window == 0 {
                fs::write(path, c.code.as_bytes()).unwrap()
            } else {
                assert!(fs::read(path).unwrap() == c.code.as_bytes())
            }
        }
        programs.push(p);
    }
    assert_eq!(ids[0], 0);
    let a = &programs[0];
    for b in 0..8 {
        for n in 0..ids.len() - 1 {
            let k = (b + n) % (ids.len() - 1) + 1;
            let p = &programs[k];
            let seed = 131071 + window * 10000 + (b * 100 + k) as u64;
            let run = clock
                .interleave_selected(
                    [
                        (&a.a, a.r, &rows),
                        (&a.a, a.r, &cols),
                        (&p.a, p.r, &rows),
                        (&p.a, p.r, &cols),
                    ],
                    Trial {
                        shape: SHAPE,
                        seed,
                        rounds: 24,
                    },
                )
                .expect("paired expression by sweep");
            assert!(run.reps > 0, "sweep comparison cancelled");
            let samples=run.timings.iter().map(|r|json!({"timings":r.samples.iter().map(|v|ticks(v.get())).collect::<Vec<_>>(),"spills":r.spill_count,"different":r.num.changed_outputs,"nonfinite":r.num.nonfinite_mismatches,"max_abs":r.num.max_abs})).collect::<Vec<_>>();
            writeln!(
                log,
                "{}",
                json!({"candidate":ids[k],"seed":seed,"samples":samples})
            )
            .unwrap();
        }
    }
    eprintln!("{} sweep comparison finished", src.name);
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_search::egraph::native::{Limits, OptimizerStats, SaturationStop};

    fn space(mut g: EGraph, root: Id) -> Space {
        g.rebuild();
        let root = g.find(root);
        let stats = OptimizerStats {
            stop: SaturationStop::IterationCeiling,
            iterations: 0,
            applications: 0,
            unions: 0,
            classes: g.num_classes(),
            limits: Limits {
                iterations: 0,
                minted: g.num_classes(),
                applications: Some(0),
            },
        };
        let win = optimizer().extract(&g, root, stats);
        Space::index(g, root, win)
    }

    fn subtraction(extra: bool) -> Space {
        let mut g = EGraph::new();
        let x = g.add(ENode::Var(0));
        let y = g.add(ENode::Var(1));
        let root = g.add(ENode::apply(OpKind::Sub, &[x, y]));
        if extra {
            let neg = g.add(ENode::apply(OpKind::Neg, &[y]));
            let add = g.add(ENode::apply(OpKind::Add, &[x, neg]));
            g.union(root, add);
        }
        space(g, root)
    }

    #[test]
    fn forcing_an_inactive_class_brings_its_parent_and_proves_absence() {
        let s = subtraction(true);
        let ordinary = subtraction(false);
        let target = s
            .lookup
            .iter()
            .find(|(n, _)| n.op() == Some(OpKind::Neg))
            .unwrap()
            .1[0];
        assert!(s.win.selected_nodes().all(|(c, _)| c != target.0));
        let (m, _, _) = s.force(target).unwrap();
        let reach = witness::reachable_under(&s.g, s.root, &m);
        assert!(reach.contains(&target.0));
        assert!(ordinary.project(&s, &m, &reach).is_err());
        assert!(s.project(&s, &m, &reach).is_ok());
    }
    #[test]
    fn forcing_a_cycle_is_reported_even_if_the_child_is_finite() {
        let mut g = EGraph::new();
        let x = g.add(ENode::Var(0));
        let neg = g.add(ENode::apply(OpKind::Neg, &[x]));
        let double = g.add(ENode::apply(OpKind::Neg, &[neg]));
        g.union(double, x);
        let s = space(g, x);
        let hidden = (s.g.find(neg), 0);
        assert!(s.finite(&[hidden]).is_some());
        assert!(s.force(hidden).is_none());
        let j = s.nodes[s.root.index()]
            .iter()
            .position(|n| n.op() == Some(OpKind::Neg))
            .unwrap();
        assert!(s.force((s.root, j)).is_none());
    }
    #[test]
    fn a_duplicate_owner_cannot_hide_a_complete_embedding() {
        let s = subtraction(false);
        let mut other = subtraction(false);
        // An extra owner that cannot lead to the required root is seen first.
        let wrong = other.lookup[&ENode::Var(1)][0];
        other
            .lookup
            .get_mut(&ENode::Var(0))
            .unwrap()
            .insert(0, wrong);
        let m = s.win.choices().to_vec();
        let reach = witness::reachable_under(&s.g, s.root, &m);
        let projection = other.project(&s, &m, &reach).unwrap();
        assert_eq!(projection, m);
    }
}
