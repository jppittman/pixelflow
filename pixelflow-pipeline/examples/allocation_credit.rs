//! Measure a single named allocator intervention through the native emitter.
//! One JSON line per kernel. No change to search or to the extracted term.
//!
//! cargo run -p pixelflow-pipeline --example allocation_credit -- allocation.vector_reserve.fixed 32
use pixelflow_codegen::{emit::Trips, platform_search_model};
use pixelflow_ir::{ExprArena, ExprId, LatticeShape};
use pixelflow_pipeline::{
    collapse_bench::{corpus, tier},
    global_refinement::ProductionBaseline,
    jit_bench::BenchSession,
};
use pixelflow_search::egraph::decision::SearchModel;
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[path = "support/lattice_fixtures.rs"]
mod fixtures;

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [key, value] = args.as_slice() else {
        panic!("expected allocation.ROW.COLUMN and a u32 price")
    };
    let (row, column) = key.rsplit_once('.').expect("missing allocation column");
    assert!(
        row.starts_with("allocation."),
        "only allocator interventions are valid"
    );
    let stock = platform_search_model();
    let price = value.parse::<u32>().expect("invalid price");
    let trial = stock
        .reweighted([((row, column), price)])
        .expect("unregistered coefficient");
    assert_ne!(
        stock.allocation, trial.allocation,
        "intervention is a no-op"
    );
    let models = [stock, &trial];
    let prices = models.map(SearchModel::coefficients);
    let mut session = BenchSession::new();
    let mut seed = 401;
    let mut hits = 0;
    let mut measure = |family: &str,
                       name: &str,
                       arena: &ExprArena,
                       root: ExprId,
                       extent: [u32; 2]| {
        let shape = LatticeShape::new(extent);
        let measured = session
            .interleave_allocations(
                arena.term(root),
                models.map(|m| m.allocation),
                pixelflow_pipeline::jit_bench::lattice::Trial {
                    shape,
                    seed,
                    rounds: 48,
                },
            )
            .expect("allocator measurement");
        seed += 1;
        let run = &measured.run;
        let arms=[0,1].map(|arm|{
            let timing=&run.timings[arm];
            let traffic=&timing.traffic;
            let mut reach=BTreeMap::new();
            let mut touched=Vec::new();
            for o in &measured.scores[arm] {
                let name=o.site.row();
                *reach.entry(name).or_insert(0usize)+=1;
                assert_eq!(o.inputs.len(),o.columns.len());
                let replay=o.columns.iter().zip(o.inputs.iter()).try_fold(0_u128,|acc,(&c,&x)|
                    acc.checked_add(x.checked_mul(u128::from(prices[arm][&(name,c)]))?)).expect("price overflow");
                assert_eq!(replay,o.score,"allocator score diverged from exported table");
                if name==row {
                    hits+=1;
                    // String representation retains all 128 bits for JSON readers.
                    touched.push(json!({"site":format!("{:?}",o.site),"score":o.score.to_string(),"priority":o.priority.map(|v|v.to_string()),
                        "inputs":o.columns.iter().copied().zip(o.inputs.iter().map(u128::to_string)).collect::<BTreeMap<_,_>>() }));
                }
            }
            assert_eq!(traffic.scopes.len(),traffic.trips.len());
            let scopes:Vec<Value>=traffic.scopes.iter().zip(&traffic.trips).map(|(s,t)|{
                let (trips,known)=match *t{Trips::Known(n)=>(n,true),Trips::Estimated(n)=>(n,false)};
                json!({"trips":trips,"known":known,"reloads":s.loads,"stores":s.stores,"pool_reads":s.remats,
                    "copies":s.copies,"rematerializations":s.rematerializations,
                    "scheduled":s.instructions,"bytes":s.bytes})
            }).collect();
            let (ns,iqr)=timing.summarize(..);
            json!({"weight":prices[arm][&(row,column)],"reach":reach,"quoted":touched,
                "slots":timing.spill_count,"frame_bytes":timing.frame_bytes,"image_bytes":timing.bytes,
                "same_as":timing.identical_to,"scopes":scopes,"vector_registers":traffic.pool,"carried":traffic.carried,
                "peak":{"vector":traffic.peak_vector,"general":traffic.peak_general,
                    "opmask":traffic.peak_opmask,"flags":traffic.peak_flags},
                "trip_weighted_stack_ops":traffic.dynamic_memory_ops(),
                "ns":ns,"iqr":iqr,"changed_outputs":timing.num.changed_outputs,
                "samples_ns":timing.samples.iter().map(|s|s.get()).collect::<Vec<_>>()})
        });
        // Identical code and arguments give no evidence for an update.
        let delta = if run.timings[1].identical_to == 0 {
            None
        } else {
            Some(run.timings[1].summarize(..).0 - run.timings[0].summarize(..).0)
        };
        println!(
            "{}",
            json!({"tier":tier(),"kernel":name,"family":family,"extent":extent,
            "term":format!("{:016x}",arena.term(root).key().bits()),"coefficient":key,
            "reps":run.reps,"arms":arms,"delta_ns":delta})
        );
    };
    for case in corpus::synthetic() {
        measure(
            &case.family,
            &case.name,
            &case.arena,
            case.root,
            case.extent,
        );
    }
    for (name, _, k) in fixtures::evaluation() {
        let extent = [64, 64];
        let p = ProductionBaseline::measure(k.term(), LatticeShape::new(extent))
            .expect("production extraction");
        let (a, r) =
            pixelflow_ir::passes::lower_dwrt_owned(&p.arena, p.root).expect("lower derivatives");
        measure("held_out", name, &a, r, extent);
    }
    assert_ne!(
        hits, 0,
        "the requested row was never evaluated on this corpus"
    );
}
