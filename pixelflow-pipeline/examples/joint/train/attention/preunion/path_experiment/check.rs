//! Follow a two-step trained prefix by the same neutral continuation.
//! No teacher IDs, terminal code or fallback extractor enter this ranking.
use super::*;
use paths::packed::Packed;
use pixelflow_search::egraph::decision::Site;

#[derive(Clone, Copy, Debug)]
enum Policy {
    Neutral,
    Host,
    PixelFlow,
}
#[derive(Clone)]
struct Fit {
    host: Arc<paths::Head>,
    packed: Arc<Packed>,
}
impl Fit {
    fn run(&self, src: &Source, cap: u64, policy: Policy) -> Product {
        let model = self.clone();
        let search = platform_search_model()
            .clone()
            .with_scheduler(move |batch| {
                batch
                    .iter()
                    .map(|r| {
                        if matches!(r.site, Site::Refresh) {
                            let i = r
                                .columns
                                .iter()
                                .position(|x| *x == "remaining")
                                .expect("refresh query missing its budget");
                            if u128::from(cap) - r.inputs[i] < 2 {
                                1
                            } else {
                                192
                            }
                        } else {
                            r.score
                        }
                    })
                    .collect()
            })
            .with_edit_priority(move |edit| {
                let n = cap - edit.remaining;
                if n >= 2 {
                    return 0;
                }
                let mut key = View::Ordered.observe(&edit);
                key.remaining = 2 - n;
                match policy {
                    Policy::Neutral => {
                        std::hint::black_box(key);
                        0
                    }
                    Policy::Host => model.host.priority(&key),
                    Policy::PixelFlow => model.packed.priority(&key),
                }
            });
        select_with(
            src,
            Arm::Stock,
            Some(&Run {
                cap,
                model: search,
                audit: true,
            }),
        )
    }
}
pub(super) fn replay(dir: &Path) {
    let raw: Vec<Value> =
        serde_json::from_reader(File::open(dir.join("cases.json")).expect("read cases"))
            .expect("parse");
    let mut session = crate::joint::calibrated();
    let srcs = unlock::inventory();
    let mut out = File::create_new(dir.join("execution.jsonl")).expect("new evidence");
    let h = paths::Head::load_ordered(&dir.join("frontier-ordered.json"));
    let start = Instant::now();
    let model = Fit {
        packed: Arc::new(Packed::compile(&h)),
        host: Arc::new(h),
    };
    eprintln!("PATH_BOOTSTRAP_NS {}", start.elapsed().as_nanos());
    for cap in [2, CAP] {
        let mut clocks = Vec::new();
        for row in &raw {
            let src = srcs
                .iter()
                .find(|s| row["name"] == s.name)
                .expect("unknown kernel");
            let baseline = model.run(src, cap, Policy::Neutral);
            let host = model.run(src, cap, Policy::Host);
            let packed = model.run(src, cap, Policy::PixelFlow);
            assert_eq!(
                host.log["path"], packed.log["path"],
                "self-hosted policy diverged"
            );
            assert_eq!(host.image, packed.image);
            for i in 0..2 {
                assert_eq!(
                    packed.log["path"][i], row["both"]["native"]["path"][i],
                    "prefix drift {} {cap}",
                    src.name
                );
            }
            if cap == 2 {
                let reference = unlock::reconstruct(src, row);
                assert_eq!(
                    reference[0].result.image, packed.image,
                    "learned code differs from forced winner"
                );
                assert_eq!(
                    reference[1].result.image, baseline.image,
                    "neutral differs from matched control"
                );
                for (b, id) in reference.iter().zip(["both", "closed"]) {
                    assert_eq!(
                        b.result.log["key"], row[id]["native"]["key"],
                        "clock and training identities differ for {}",
                        src.name
                    );
                }
            }
            let (clock, samples) = measured(&mut session, [&packed, &baseline], clocks.len());
            // Preserve the raw order for analysis. The corpus objective expects
            // (incumbent, challenger) instead of (challenger, incumbent).
            clocks.push(Clocks {
                windows: clock.windows.map(|[a, b]| [b, a]),
                ..clock
            });
            eprintln!("PATH_EXECUTION {} {cap} {:?}", src.name, clock);
            writeln!(out,"{}",json!({"name":src.name,"cap":cap,"clock":clock,"samples":samples,"host":host.log,"packed":packed.log,"baseline":baseline.log})).expect("write clocks");
        }
        eprintln!("PATH_CONFIRMED {cap} {}", paths::confirm(&clocks));
    }
}
