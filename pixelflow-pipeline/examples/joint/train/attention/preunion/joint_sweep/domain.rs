//! The only consumer of the restricted graph. The selected code is
//! measured at origin zero here. No reusable code or graph is published.
use super::*;
use pixelflow_pipeline::shader_bench::held_pair_64;

pub(super) fn run(dir: &Path, blocks: usize) {
    let ex = Experiment::open(dir, SupportMode::Fingerprint);
    let mut clock = crate::joint::calibrated();
    let old = values(&dir.join("held.jsonl"));
    let mut originals = BTreeMap::new();
    let inputs = flat::fixtures::evaluation_with(|name| {
        let (k, l) = held_pair_64(name)?;
        assert!(originals.insert(name.to_owned(), l).is_none());
        Some(k)
    });
    assert_eq!(originals.len(), 5);
    let cases = inputs
        .into_iter()
        .map(|(n, _, k)| {
            let (changed, l) = match originals.remove(n) {
                Some(l) => (true, l),
                None => (false, k.clone()),
            };
            let src = Source::kernel(n.into(), k);
            let before = Source::kernel(n.into(), l);
            assert_eq!(
                src.key() != before.key(),
                changed,
                "unexpected viewport key {n}"
            );
            assert_eq!(
                old.iter().find(|r| r["source"] == n).expect("legacy key")["key"],
                before.key(),
                "incorrect legacy key {n}"
            );
            (src, before)
        })
        .collect::<Vec<_>>();
    assert_eq!(cases.len(), 12);
    let images = dir.join("native-v2");
    create_dir(&images).unwrap();
    let mut f = File::create_new(dir.join("domain-v2.jsonl")).unwrap();
    let mut rng = super::super::super::super::Rng(0x76696577);
    for scope in [Scope::Unrestricted, Scope::Zero64] {
        ex.compile_in(&cases[0].0, "joint", scope);
    }
    for block in 0..blocks {
        for j in 0..cases.len() {
            let i = (j + block * 5) % cases.len();
            let (src, legacy) = &cases[i];
            let names = ["off", "on", "legacy"];
            let mut order = [0, 1, 2];
            rng.shuffle(&mut order);
            let mut entries = order
                .into_iter()
                .map(|k| {
                    let t = if k == 2 { legacy } else { src };
                    let scope = if k == 1 {
                        Scope::Zero64
                    } else {
                        Scope::Unrestricted
                    };
                    (k, ex.compile_in(t, "joint", scope))
                })
                .collect::<Vec<_>>();
            entries.sort_by_key(|e| e.0);
            for (k, p) in &entries {
                let path = images.join(format!("{}.{}.bin", src.name, names[*k]));
                if block == 0 {
                    File::create_new(path).unwrap().write_all(&p.image).unwrap();
                } else {
                    assert!(
                        std::fs::read(path).unwrap() == p.image,
                        "unstable image {} {k}",
                        src.name
                    );
                }
            }
            assert!(
                entries[2].1.image
                    == std::fs::read(dir.join(format!("old/{}.joint.bin", src.name))).unwrap(),
                "legacy drift {}",
                src.name
            );
            for k in ["expr", "sweep"] {
                assert_eq!(entries[0].1.log[k], entries[1].1.log[k]);
            }
            let trial = Trial {
                shape: SHAPE,
                seed: 68173 + (block * cases.len() + i) as u64,
                rounds: 32,
            };
            let run = clock
                .interleave_portfolio(entries.iter().map(|(_, p)| p.t.arm(&p.model)), trial)
                .unwrap();
            let logs = entries.iter().map(|(_, e)| &e.log).collect::<Vec<_>>();
            writeln!(f,"{}",json!({"version":study_version(),"source":src.name,"key":src.key(),"old":legacy.key(),"block":block,"order":order,"arms":names,"compile":logs,"times":timings(&run)})).unwrap();
            if block == 0 {
                eprintln!(
                    "{} proof {} ns, charged {}, changed {}",
                    src.name,
                    logs[1]["proof"]["ns"],
                    logs[1]["charged"],
                    entries[0].1.image != entries[1].1.image
                );
            }
        }
        eprintln!("domain block {block} complete");
    }
}
