//! A policy sees one immutable batch. Only the runner can commit a rewrite.
pub use super::TemplatePattern;
use super::{CandidateFeatures, RewriteAction, RewriteTarget, RuleId, Saturation};
use pixelflow_ir::OpKind;

/// Larger priorities run first. Discard skips this group in this round only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Decision {
    Explore(f32),
    Discard,
}

/// Counts at the start of the round. The cap includes previous checkpoints.
#[derive(Clone, Copy, Debug)]
pub struct SearchContext {
    pub expression_size: usize,
    pub applications: u64,
    pub application_cap: Option<u64>,
}

/// Return exactly one decision per group, in input order.
pub trait Policy {
    fn evaluate(&self, context: SearchContext, candidates: &[Candidate<'_>]) -> Vec<Decision>;
}

/// One rule at one matched class. Several matches may share its priority.
pub struct Candidate<'a> {
    pub(super) graph: &'a Saturation,
    pub(super) targets: &'a [RewriteTarget],
    pub(super) features: &'a CandidateFeatures,
}

impl Candidate<'_> {
    #[must_use]
    pub fn rule(&self) -> RuleId {
        self.features.key.rule
    }
    #[must_use]
    pub fn alternatives(&self) -> usize {
        self.features.key.content.node_count()
    }
    #[must_use]
    pub fn neighborhood(&self) -> &[OpKind] {
        &self.features.neighborhood_ops
    }
    #[must_use]
    pub fn budget_fraction(&self) -> f32 {
        self.features.budget_fraction()
    }

    /// Inspect only the matched nodes and proposed replacements. Summary-only
    /// policies pay nothing for this. No representative is extracted for a hole.
    pub fn applications(&self) -> impl ExactSizeIterator<Item = Application> + '_ {
        self.targets.iter().map(|target| {
            let graph = self.graph.graph();
            let node = graph.as_frozen().node(target.tag);
            let action = self
                .graph
                .resolve(*target, node)
                .expect("a match disappeared inside an immutable policy batch");
            let mut holes = Vec::new();
            let mut bind = |id| {
                let id = graph.find(id);

                holes.iter().position(|&h| h == id).unwrap_or_else(|| {
                    holes.push(id);
                    holes.len() - 1
                })
            };
            let change = match action {
                RewriteAction::Instantiate {
                    template,
                    entry: 1,
                    bindings,
                } if template.entries() == 2 => Change::Template {
                    pattern: template,
                    substitution: bindings.into_iter().map(&mut bind).collect(),
                },
                _ => {
                    let prediction = graph.predict_rewrite(&action, &mut Default::default());
                    let mut reference =
                        |id: super::EClassId| match id.index().checked_sub(prediction.base_classes)
                        {
                            Some(index) => Reference::New(index),
                            None => Reference::Hole(bind(id)),
                        };
                    let mut observe = |n: &super::ENode| Operation {
                        op: n.shape(),
                        inputs: n
                            .children_slice()
                            .iter()
                            .copied()
                            .map(&mut reference)
                            .collect(),
                    };
                    let matched = observe(node);
                    let created = prediction.minted.iter().map(observe).collect();
                    match prediction.root {
                        Some(root) => Change::Delta {
                            matched,
                            created,
                            result: reference(root),
                        },
                        None => Change::Declined,
                    }
                }
            };
            let bindings = holes
                .into_iter()
                .map(|id| {
                    let nodes = graph.nodes(id);
                    Binding {
                        alternatives: nodes.clone().count(),
                        operations: nodes.filter_map(super::ENode::shape).collect(),
                    }
                })
                .collect();
            Application { change, bindings }
        })
    }
}

/// Local indices are meaningful only within this application.
pub struct Application {
    pub change: Change,
    pub bindings: Vec<Binding>,
}

pub struct Binding {
    pub alternatives: usize,
    pub operations: Vec<OpKind>,
}

pub enum Change {
    /// Entries 0 and 1 are the match and replacement. Var(i) names
    /// bindings[substitution[i]]. Equal bindings share a slot.
    Template {
        pattern: TemplatePattern,
        substitution: Vec<usize>,
    },
    /// A procedural rewrite's matched root and exact allocation delta.
    /// Existing subexpressions, including reused results, are holes.
    Delta {
        matched: Operation,
        created: Vec<Operation>,
        result: Reference,
    },
    /// A conditional builder rejected its proposed bounds.
    Declined,
}

/// Operation-level observation. References and traversal nodes have no scalar kind.
pub struct Operation {
    pub op: Option<OpKind>,
    pub inputs: Vec<Reference>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reference {
    Hole(usize),
    New(usize),
}
