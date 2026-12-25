//! One fresh process, one shader and one policy. Use joint_eval/compare.py
//! for balanced, paired runs. Smoke uses no evaluation kernels.
#[path = "joint_eval/backend.rs"]
mod backend;
#[path = "support/lattice_fixtures.rs"]
mod fixtures;

use pixelflow_codegen::platform_search_model;
use pixelflow_ir::{Bindings, Kernel, LatticeShape, Term};
use pixelflow_pipeline::{collapse_bench::tier, jit_bench::BenchSession};
use pixelflow_search::egraph::decision::SearchModel;
use serde_json::json;
use std::{env, fs, path::Path, time::Instant};

const WIDTH: usize = 64;
const HEIGHT: usize = 64;
const ORIGIN: [f32; 2] = [0.0, 0.0];

trait Attention {
    fn model(&self, source: Term<'_>) -> SearchModel;
    fn choices(&self, source: Term<'_>) -> Vec<String>;
}

enum Checkpoint {
    Fixed(Box<SearchModel>),
    Attention(Box<dyn Attention>),
}

fn policy(arm: &str, inputs: &[String]) -> Checkpoint {
    let stock = platform_search_model();
    match (arm, inputs) {
        (name, []) if name == backend::BASE => return Checkpoint::Fixed(Box::new(stock.clone())),
        ("learned", [_]) if backend::BASE == "stock" => {}
        _ => panic!(
            "expected {} or an integrated learned arm with a checkpoint",
            backend::BASE
        ),
    }
    // The comparison runner freezes every checkpoint as prices.tsv.
    let path = Path::new(&inputs[0]);
    let raw = fs::read_to_string(path).expect("read frozen checkpoint");
    if raw.trim_start().starts_with('{') {
        return Checkpoint::Attention(backend::attention(path));
    }
    let edits = backend::prices(&raw);
    let model = stock
        .reweighted(edits.iter().map(|(&k, &v)| (k, v)))
        .expect("unknown or duplicate price");
    let installed = model.coefficients();
    for (key, weight) in edits {
        assert_eq!(installed[&key], weight, "mismatched price {key:?}");
    }
    Checkpoint::Fixed(Box::new(model))
}

fn bytes(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn main() {
    let args: Vec<_> = env::args().skip(1).collect();
    let [arm, index, samples, reps, output, inputs @ ..] = &args[..] else {
        panic!("usage: joint_eval ARM smoke|INDEX SAMPLES REPS NEW_DIR [PRICES_TSV|POLICY_JSON]");
    };
    assert!(
        env::var_os("PIXELFLOW_SATURATION_CEILING_MS").is_none(),
        "keep tier safety ceilings"
    );
    let samples = samples.parse::<usize>().expect("samples");
    let reps = reps.parse::<usize>().expect("repetitions");
    assert!(samples > 0 && reps > 0);
    let checkpoint = policy(arm, inputs);
    let (name, family, kernel) = if index == "smoke" {
        let x = Kernel::x();
        let y = Kernel::y();
        (
            "smoke",
            "synthetic",
            x.add(&y).mul(&x.add(&Kernel::constant(0.25))).sqrt(),
        )
    } else {
        fixtures::evaluation()
            .into_iter()
            .nth(index.parse().expect("fixture index"))
            .expect("invalid fixture index")
    };
    let dir = Path::new(output);
    fs::create_dir(dir).expect("use a fresh output directory");
    let shape = LatticeShape::new([WIDTH as u32, HEIGHT as u32]);
    let source = kernel.term();
    let env = source.env();
    assert!(
        env.buffers.is_empty(),
        "external buffers require their own ABI"
    );
    let bindings = Bindings::new(&env.uniforms);
    let uniforms = bindings.values().expect("open uniforms").to_vec();
    let ctx = [uniforms.as_ptr(), ORIGIN.as_ptr()];
    // Use the existing QoS setup and DVFS burn-in. Time only this fresh
    // selection + emission and the separately warmed lattice calls.
    let _session = BenchSession::new();
    let start = Instant::now();
    // Include query construction and installing the policy in selection time.
    // Only checkpoint loading and diagnostics happen outside the timers.
    let inferred;
    let (model, attention_ns) = match &checkpoint {
        Checkpoint::Fixed(fixed) => (fixed.as_ref(), None),
        Checkpoint::Attention(head) => {
            inferred = head.model(source);
            (&inferred, Some(start.elapsed().as_nanos()))
        }
    };
    let selection = backend::select(source, shape, model);
    let selected = selection.arena.term(selection.root);
    let emitting = Instant::now();
    let image = backend::emit(selected, shape, model);
    let done = Instant::now();
    assert!(selection.arena.buffers().is_empty(), "unexpected buffer");
    assert!(
        selection.arena.uniforms() == &env.uniforms[..],
        "changed caller ABI"
    );
    let mut out = vec![0.0f32; WIDTH * HEIGHT];
    let call = |out: &mut [f32]| {
        assert_eq!(out.len(), WIDTH * HEIGHT);
        // SAFETY: No buffers. The original uniform binding and origin
        // outlive every call. The allocation contains the full pitched grid.
        unsafe { image.code.call(ctx.as_ptr(), out.as_mut_ptr(), WIDTH) };
    };
    call(&mut out);
    let reference = bytes(&out);
    out.fill(f32::NAN);
    for _ in 0..8 {
        call(&mut out);
    }
    assert!(
        bytes(&out) == reference,
        "incomplete writes or unstable output"
    );
    let mut elapsed = Vec::with_capacity(samples);
    for _ in 0..samples {
        let clock = Instant::now();
        for _ in 0..reps {
            call(&mut out);
        }
        let ns = clock.elapsed().as_nanos();
        assert!(ns > 0, "timer resolution");
        elapsed.push(ns);
    }
    assert!(bytes(&out) == reference, "timed output drift");
    let write =
        |name, data: &[u8]| fs::write(dir.join(name), data).expect("save measured artifact");
    write("source", &source.canonical().key);
    write("term", &selected.canonical().key);
    write("image", image.code.as_bytes());
    write("uniforms", &bytes(&uniforms));
    write("output", &reference);
    let stats = &selection.selected.stats;
    let caps = &stats.limits;
    let stock = platform_search_model().coefficients();
    let choices = match &checkpoint {
        Checkpoint::Fixed(_) => None,
        Checkpoint::Attention(head) => Some(head.choices(source)),
    };
    let edits: Vec<_> = model
        .coefficients()
        .into_iter()
        .filter(|(key, v)| stock[key] != *v)
        .map(|((r, c), weight)| (r, c, weight))
        .collect();
    let changed: Vec<_> = edits.iter().map(|(r, c, _)| format!("{r}.{c}")).collect();
    println!(
        "{}",
        json!({
            "arm":arm, "name":name, "family":family, "index":index, "tier":tier(),
            "extent":shape.extent(), "origin":ORIGIN, "reps":reps, "samples_ns":elapsed,
            "compile_ns":done.duration_since(start).as_nanos(),
            "selection_ns":emitting.duration_since(start).as_nanos(),
            "saturation_ns":selection.saturation.as_nanos(),
            "extraction_ns":selection.extraction.as_nanos(),
            "emission_ns":done.duration_since(emitting).as_nanos(),
            "limits":{"iterations":caps.iterations,"minted":caps.minted,"applications":caps.applications.expect("production cap")},
            "actual":{"iterations":stats.iterations,"classes":stats.classes,"applications":stats.applications,"unions":stats.unions},
            "stop":format!("{:?}",stats.stop),
            "selected":format!("{:016x}",selected.key().bits()),
            "image_bytes":image.code.as_bytes().len(), "frame_bytes":image.frame_bytes, "spill_count":image.spill_count,
            "changed":changed, "price_count":stock.len(),
            "choices":choices, "attention_ns":attention_ns, "edits":edits
        })
    );
}
