//! Freeze both sets of paired measurements before comparing the four
//! weighting combinations. Reuse the normal graph and native compiler.
use super::*;

struct Policy {
    label: String,
    ex: Experiment,
    mode: &'static str,
    scope: Scope,
}

fn policies(dir: &Path) -> Vec<Policy> {
    let mut out = vec![];
    for name in ["raw", "balanced"] {
        for (suffix, mode) in [
            ("stock", "stock"),
            ("static", "static"),
            ("learned", "learned"),
            ("prior", "prior"),
            ("raw", "joint"),
            ("balanced", "joint"),
            ("checked", "joint"),
            ("factored", "joint"),
        ] {
            if suffix == "stock" && name != "raw" {
                continue;
            }
            let support = if matches!(suffix, "checked" | "factored") {
                SupportMode::Fingerprint
            } else {
                SupportMode::Bucket
            };
            let scope = if suffix == "factored" {
                Scope::Zero64
            } else {
                Scope::Unrestricted
            };
            let family = if matches!(suffix, "raw" | "balanced") {
                suffix
            } else {
                name
            };
            let ex = Experiment::open(&dir.join(name).join(family), support);
            out.push(Policy {
                label: format!("{name}.{suffix}"),
                ex,
                mode,
                scope,
            });
        }
    }
    out
}
pub(super) fn run(dir: &Path) {
    compare(dir, policies(dir));
}

pub(super) fn run_direct(dir: &Path) {
    let mut arms = vec![Policy {
        label: "stock".into(),
        ex: Experiment::open(&dir.join("raw"), SupportMode::Bucket),
        mode: "stock",
        scope: Scope::Unrestricted,
    }];
    for family in ["raw", "balanced"] {
        let root = dir.join(family);
        for name in [
            "static",
            "bucket",
            "checked",
            "oldfactored",
            "rank",
            "prior",
            "price",
            "sweep",
            "joint",
            "prior_factored",
            "factored",
        ] {
            let (ex, mode) = match name {
                "static" => (Experiment::open(&root, SupportMode::Bucket), "static"),
                "bucket" => (Experiment::open(&root, SupportMode::Bucket), "joint"),
                "checked" | "oldfactored" => {
                    (Experiment::open(&root, SupportMode::Fingerprint), "joint")
                }
                "prior_factored" => (Experiment::direct(&root), "prior"),
                "factored" => (Experiment::direct(&root), "joint"),
                _ => (Experiment::direct(&root), name),
            };
            let scope = if name.ends_with("factored") {
                Scope::Zero64
            } else {
                Scope::Unrestricted
            };
            arms.push(Policy {
                label: format!("{family}.{name}"),
                ex,
                mode,
                scope,
            });
        }
    }
    compare(dir, arms);
}

fn compare(dir: &Path, arms: Vec<Policy>) {
    let mut rng = super::super::super::super::Rng(0x77656967);
    let mut clock = crate::joint::calibrated();
    let data = flat::fixtures::evaluation().map(|(name, _, k)| Source::kernel(name.into(), k));
    let labels = arms.iter().map(|p| p.label.as_str()).collect::<Vec<_>>();
    let images = dir.join("images");
    create_dir(&images).unwrap();
    let mut f = File::create_new(dir.join("paired.jsonl")).unwrap();
    for p in &arms {
        p.ex.compile_in(&data[0], p.mode, p.scope);
    }
    for block in 0..16 {
        for j in 0..data.len() {
            let i = (block * 5 + j) % data.len();
            let src = &data[i];
            let mut order = (0..arms.len()).collect::<Vec<_>>();
            rng.shuffle(&mut order);
            let mut cases = order
                .iter()
                .map(|&k| {
                    let p = &arms[k];
                    (k, p.ex.compile_in(src, p.mode, p.scope))
                })
                .collect::<Vec<_>>();
            cases.sort_by_key(|a| a.0);
            for (k, p) in &cases {
                let name = labels[*k];
                let (family, arm) = if name == "stock" {
                    ("raw", "stock")
                } else {
                    name.split_once('.').unwrap()
                };
                let path = images.join(format!("{}.{name}.bin", src.name));
                if block == 0 {
                    File::create_new(path).unwrap().write_all(&p.image).unwrap();
                    if let Some(slot) = match arm {
                        "stock" => Some(0),
                        "static" => Some(2),
                        "learned" => Some(3),
                        _ => None,
                    } {
                        let old = dir
                            .join(family)
                            .join(format!("images/{}.{slot}.bin", src.name));
                        assert!(
                            std::fs::read(old).unwrap() == p.image,
                            "control moved {name} {}",
                            src.name
                        );
                    }
                } else {
                    assert!(
                        std::fs::read(path).unwrap() == p.image,
                        "unstable image {name} {}",
                        src.name
                    );
                }
            }
            let trial = Trial {
                shape: SHAPE,
                seed: 91313 + (block * data.len() + i) as u64,
                rounds: 24,
            };
            let run = clock
                .interleave_checked(
                    cases.iter().map(|(_, p)| p.t.arm(&p.model)),
                    &cases
                        .iter()
                        .map(|(_, p)| p.image.as_slice())
                        .collect::<Vec<_>>(),
                    trial,
                )
                .unwrap();
            let meta = cases.iter().map(|(_, p)| &p.log).collect::<Vec<_>>();
            writeln!(f,"{}",json!({"version":study_version(),"source":src.name,"key":src.key(),"block":block,"arms":labels,"order":order,"compile":meta,"times":timings(&run)})).unwrap();
        }
        eprintln!("completed paired block {block}");
    }
}

pub(super) fn ablation(dir: &Path) {
    let target = dir.join("ablation");
    create_dir(&target).unwrap();
    let mut arms = vec![];
    for family in ["raw", "balanced"] {
        for name in ["bias", "prior", "joint", "full"] {
            arms.push(Policy {
                label: format!("{family}.{name}"),
                ex: direct::ablate(&dir.join(family), name),
                mode: if matches!(name, "prior" | "bias") {
                    "prior"
                } else {
                    "joint"
                },
                scope: Scope::Unrestricted,
            });
        }
    }
    compare(&target, arms);
}
