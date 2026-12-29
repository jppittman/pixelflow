//! Learn where to spend one rewrite. Run with
//! `cargo run --release -p pixelflow-search --example gf2_traversal`.
//! Train on four FMA outcomes. Test the same predictor on FMA versus
//! reciprocal square root. Only the evaluation harness tries both orders.
//! The scheduler gets two bits per rule and never extracts a candidate.

use pixelflow_ir::{BitMatrix, Kernel, LatticeShape, Lit, OpKind, Term};
use pixelflow_search::{
    Saturate,
    egraph::{
        RuleId,
        decision::{Observation, SearchModel, Site, allowance, rule},
    },
};
use std::sync::{Arc, OnceLock};

const RULES: [&str; 2] = ["fma-fusion", "recip-sqrt"];
const PRODUCERS: [OpKind; 2] = [OpKind::Mul, OpKind::Sqrt];
const FUSED: [OpKind; 2] = [OpKind::MulAdd, OpKind::Rsqrt];

struct Producer {
    shared: bool,
    price: u128,
}

// A quadratic Boolean model. Bit i is the coefficient of column i.
fn features(Producer { shared, price }: Producer) -> u8 {
    assert!((1..=2).contains(&price), "this example uses prices 1 and 2");
    let premium = price == 2;
    let bits = [true, shared, premium, shared && premium];
    bits.into_iter()
        .enumerate()
        .fold(0, |x, (i, bit)| x | (u8::from(bit) << i))
}

#[derive(Clone, Copy)]
struct Model(u8);

impl Model {
    // PixelFlow's GF(2) matrix product evaluates one feature vector per
    // byte. Only output bit 0 is used. A set bit predicts a strict saving.
    fn predict(self, inputs: [u8; 2]) -> [bool; 2] {
        let columns = std::array::from_fn(|i| (self.0 >> i) & 1);
        let [a, b] = BitMatrix::pack(columns).map(|word| Lit::Int(word as i32));
        let [x, y] = inputs;
        let packed = Lit::Int(i32::from_le_bytes([x, y, 0, 0]));
        let Some(Lit::Int(output)) = OpKind::BitMatXor.eval_ternary(a, b, packed) else {
            panic!("BitMatXor must accept three words");
        };
        let [u, v, _, _] = output.to_le_bytes();
        assert!(u <= 1 && v <= 1, "expected one output bit per rule");
        [u == 1, v == 1]
    }

    fn fit(samples: &[(u8, bool)]) -> Self {
        assert!(!samples.is_empty());
        (0..16)
            .map(Model)
            .min_by_key(|model| {
                samples
                    .iter()
                    .filter(|&&(x, label)| model.predict([x, 0])[0] != label)
                    .count()
            })
            .expect("16 possible weight vectors")
    }
}

// These fixtures have at most one producer of each kind. Read sharing
// from the original IR because rule rows contain no operand identities.
fn shared_inputs(term: Term<'_>) -> [bool; 2] {
    let root = term.node();
    let mut uses = root.dag().side_table(0usize);
    for node in root.descendants() {
        for child in node.children() {
            uses[child] += 1;
        }
    }
    PRODUCERS.map(|op| {
        let mut nodes = root.descendants().filter(|node| node.op() == Some(op));
        let shared = nodes.next().is_some_and(|node| uses[node] > 1);
        assert!(nodes.next().is_none(), "ambiguous producer for {op:?}");
        shared
    })
}

#[derive(Clone, Copy)]
enum Policy {
    FmaFirst,
    RsqrtFirst,
    Learned(Model),
}

impl Policy {
    fn schedule(self, batch: &[Observation<'_>], ids: [RuleId; 2], shared: [bool; 2]) -> Vec<u128> {
        if !matches!(batch[0].site, Site::Rule(_)) {
            return batch.iter().map(|row| row.score).collect();
        }
        let slots = ids.map(|id| {
            batch
                .iter()
                .position(|row| row.site == Site::Rule(id))
                .expect("both fusion rules must be registered")
        });
        let priorities = match self {
            Self::FmaFirst => [0, 1],
            Self::RsqrtFirst => [1, 0],
            Self::Learned(model) => {
                let inputs = std::array::from_fn(|i| {
                    let row = batch[slots[i]];
                    assert_eq!(row.columns, rule::COLUMNS);
                    let x = rule::Inputs::from_row(row.inputs.try_into().expect("rule vector"));
                    features(Producer {
                        shared: shared[i],
                        price: x.prior,
                    })
                });
                model.predict(inputs).map(|saving| u128::from(!saving))
            }
        };
        // Reserve ranks 0 and 1 for the two rules. Equal ranks retain
        // registration order. Every other rule keeps its relative order.
        let mut output: Vec<_> = batch
            .iter()
            .map(|r| r.score.checked_add(2).expect("rank overflow"))
            .collect();
        for i in 0..2 {
            output[slots[i]] = priorities[i];
        }
        output
    }
}

// The observer sees the actual priorities and a rebuild after the productive rule.
#[derive(Default)]
struct Trace {
    applied: OnceLock<RuleId>,
    priorities: [OnceLock<u128>; 2],
}

struct Outcome {
    first: usize,
    priorities: [u128; 2],
    dag: usize,
    fused: [bool; 2],
}

fn run(kernel: &Kernel, prices: [u32; 2], policy: Policy) -> Outcome {
    let ids = RULES.map(RuleId::from_label);
    let shared = shared_inputs(kernel.term());
    let mut model = SearchModel::default();
    for op in OpKind::all() {
        model.costs.set_cost(op, 1);
    }
    for i in 0..2 {
        model.costs.set_cost(FUSED[i], prices[i] as usize);
        // Supply the price through the scheduler's per-rule input column.
        model.exploration.priorities.insert(ids[i], prices[i]);
    }
    model.exploration.applications = allowance::Weights {
        fixed: 1,
        ..allowance::Weights::ZERO
    };
    let trace = Arc::new(Trace::default());
    let log = trace.clone();
    let model = model
        .with_scheduler(move |batch| policy.schedule(batch, ids, shared))
        .observe(move |row| {
            if let Site::PartialRebuild(id) = row.site {
                log.applied
                    .set(id)
                    .expect("only one productive rule is allowed");
            }
            for i in 0..2 {
                if row.site == Site::Rule(ids[i]) {
                    log.priorities[i]
                        .set(row.priority.expect("rule priority"))
                        .expect("one sweep");
                }
            }
        });

    let shape = LatticeShape::POINT;
    let graph = Saturate::runtime(shape)
        .with_search(&model)
        .explore(kernel.term())
        .expect("supported term");
    let result = graph.extract(&model.costs, shape);
    let first = ids
        .iter()
        .position(|id| Some(id) == trace.applied.get())
        .expect("one fusion must fire");
    let root = result.arena.term(result.root).node();
    let fused = FUSED.map(|op| root.descendants().any(|node| node.op() == Some(op)));
    let recount: usize = root
        .descendants()
        .filter_map(|n| n.op())
        .map(|op| model.costs.cost(op))
        .sum();
    assert_eq!(
        recount as u64, result.cost.dag,
        "recount the materialized DAG"
    );
    Outcome {
        first,
        priorities: trace
            .priorities
            .each_ref()
            .map(|p| *p.get().expect("missing priority")),
        dag: recount,
        fused,
    }
}

fn train() -> Model {
    let mut samples = Vec::new();
    for shared in [false, true] {
        let product = Kernel::x().mul(&Kernel::y());
        let sum = product.add(&Kernel::x());
        let input = if shared { sum.max(&product) } else { sum };
        // No fused ops occur in the source. Each original op costs one.
        let original = input
            .term()
            .node()
            .descendants()
            .filter(|n| n.op().is_some())
            .count();
        for price in [1, 2] {
            let result = run(&input, [price, 1], Policy::FmaFirst);
            assert_eq!(result.first, 0);
            let saved = result.dag < original;
            println!(
                "Train FMA  shared={shared}  price={price}  {original} -> {}  saved={saved}",
                result.dag
            );
            samples.push((
                features(Producer {
                    shared,
                    price: price.into(),
                }),
                saved,
            ));
        }
    }
    Model::fit(&samples)
}

fn evaluate() {
    let net = train();
    println!(
        "Fitted coefficients [bias, shared, premium, shared AND premium] = {:?}",
        std::array::from_fn::<_, 4, _>(|i| (net.0 >> i) & 1)
    );
    let product = Kernel::x().sin().mul(&Kernel::y());
    let sqrt = Kernel::y().abs().sqrt();
    let both = product.add(&Kernel::x().cos()).sub(&sqrt.recip());
    let mut totals = [0; 4];
    let mut strict = 0;
    println!("shared  prices  priorities  applied      FMA-first  RSQRT-first  learned");
    for reuse in 0..4 {
        let left = if reuse & 1 != 0 {
            both.max(&product)
        } else {
            both.clone()
        };
        let term = if reuse & 2 != 0 {
            left.min(&sqrt)
        } else {
            left
        };
        let shared = shared_inputs(term.term());
        for prices in [[1, 1], [1, 2], [2, 1], [2, 2]] {
            let fma = run(&term, prices, Policy::FmaFirst);
            let rsqrt = run(&term, prices, Policy::RsqrtFirst);
            let learned = run(&term, prices, Policy::Learned(net));
            assert_eq!([fma.first, rsqrt.first], [0, 1]);
            let best = fma.dag.min(rsqrt.dag);
            assert_eq!(learned.dag, best);
            if fma.dag != rsqrt.dag {
                strict += 1;
                assert_eq!(learned.first, usize::from(rsqrt.dag < fma.dag));
                assert!(
                    learned.fused[learned.first],
                    "winning fusion must materialize"
                );
            }
            let priorities = learned.priorities;
            assert_eq!(learned.first, usize::from(priorities[1] < priorities[0]));
            println!(
                "{:?}  {prices:?}  {priorities:?}      {:<12} {:>4}        {:>4}     {:>4}",
                shared.map(u8::from),
                RULES[learned.first],
                fma.dag,
                rsqrt.dag,
                learned.dag
            );
            for (sum, cost) in totals
                .iter_mut()
                .zip([fma.dag, rsqrt.dag, learned.dag, best])
            {
                *sum += cost;
            }
        }
    }
    println!(
        "Strict decisions {strict}/16. DAG totals [FMA-first, RSQRT-first, learned, best of two] = {totals:?}"
    );
    assert_eq!(strict, 6);
    assert!(totals[2] < totals[0].min(totals[1]));
}

fn main() {
    evaluate();
}

#[test]
fn learned_priorities_change_the_committed_rule_and_emitted_term() {
    evaluate();
}

#[test]
fn packed_predictions_match_each_row_separately() {
    for weights in 0..16u8 {
        for x in 0..16 {
            for y in 0..16 {
                let expected = [x, y].map(|v| (weights & v).count_ones() % 2 == 1);
                assert_eq!(Model(weights).predict([x, y]), expected);
            }
        }
    }
}
