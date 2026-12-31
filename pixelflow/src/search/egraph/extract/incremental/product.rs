//! Evaluate the scheduled demand product. Full products move independent
//! cuts in parallel. A delta instead counts the surviving reasons for each
//! live membership, so that removing one use of a diamond is reversible.
use super::{Frontier, Live, LiveTable};
use crate::search::contraction::rows::{Panel, demand, updates::Traversal};
use crate::search::egraph::and_or::AndOrGraph;

const WORD: usize = u32::BITS as usize;
pub(super) enum Product {
    Full(Packed),
    Delta(Counts),
}

impl Product {
    pub(super) fn visible(&self, id: Live, bit: usize) -> bool {
        match self {
            Self::Full(x) => x.data[id.index() * x.words + bit / WORD] & (1 << (bit % WORD)) != 0,
            Self::Delta(counts) => {
                let state = counts.rows[id];
                (if bit == 0 {
                    state.base
                } else {
                    assert_eq!(bit, 1);
                    state.now
                }) != [0, 0]
            }
        }
    }
}

/// Nonempty destination rows of an incidence panel.
struct Block {
    left: LiveTable<u32>,
    targets: Vec<Live>,
}

pub(super) struct Packed {
    words: usize,
    data: Vec<u32>,
    right: Vec<u32>,
    block: Option<Block>,
}
impl Packed {
    pub(super) fn new(len: usize, plan: demand::Plan) -> Self {
        let words = plan.words;
        let block = match plan.traversal {
            Traversal::Sparse => None,
            Traversal::Dense => Some(Block {
                left: LiveTable::from_fn(len, |_| 0),
                targets: Vec::with_capacity(len),
            }),
            Traversal::Incremental => unreachable!("incremental demand uses counts"),
        };
        let height = if block.is_some() { WORD } else { 1 };
        Self {
            words,
            data: vec![0; len.checked_mul(words).expect("demand matrix overflow")],
            right: vec![0; height * words],
            block,
        }
    }

    pub(super) fn reconfigure(&mut self, len: usize, plan: demand::Plan) {
        let words = plan.words;
        let want_block = match plan.traversal {
            Traversal::Sparse => false,
            Traversal::Dense => true,
            Traversal::Incremental => unreachable!("incremental demand uses counts"),
        };
        if want_block {
            if let Some(block) = &mut self.block {
                block.targets.clear();
            } else {
                self.block = Some(Block {
                    left: LiveTable::from_fn(len, |_| 0),
                    targets: Vec::with_capacity(len),
                });
            }
        } else {
            self.block = None;
        }
        let height = if want_block { WORD } else { 1 };
        let data_len = len.checked_mul(words).expect("demand matrix overflow");
        self.words = words;
        self.data.resize(data_len, 0);
        self.right.resize(height * words, 0);
    }

    pub(super) fn start(&mut self, root: Live, trials: usize) {
        self.data.fill(0);
        let start = root.index() * self.words;
        let row = &mut self.data[start..start + self.words];
        let bits = trials + 1;
        row[..bits / WORD].fill(u32::MAX);
        if !bits.is_multiple_of(WORD) {
            row[bits / WORD] = (1 << (bits % WORD)) - 1;
        }
    }

    /// A frontier is dependency-free. Dense panels pack all selected
    /// readers of a producer together. Sparse traversal scatters one
    /// reader directly, without constructing that incidence matrix.
    pub(super) fn push(
        &mut self,
        sources: &[Live],
        cut: &LiveTable<usize>,
        mut edges: impl FnMut(Live, &mut dyn FnMut(Live)),
    ) {
        let w = self.words;
        for group in sources.chunks(self.right.len() / w) {
            for (i, &source) in group.iter().enumerate() {
                let offset = source.index() * w;
                let row = &mut self.right[i * w..(i + 1) * w];
                row.copy_from_slice(&self.data[offset..offset + w]);
                let bit = cut[source];
                if bit != 0 {
                    row[bit / WORD] &= !(1 << (bit % WORD));
                }
                if row.iter().all(|&x| x == 0) {
                    continue;
                }
                if let Some(block) = &mut self.block {
                    edges(source, &mut |id| {
                        let bits = &mut block.left[id];
                        if *bits == 0 {
                            block.targets.push(id);
                        }
                        *bits |= 1 << i;
                    });
                } else {
                    let panel = Panel::new(row, w, w);
                    edges(source, &mut |id| {
                        let start = id.index() * w;
                        panel.demand_into(&[1], &mut self.data[start..start + w]);
                    });
                }
            }
            if let Some(block) = &mut self.block {
                let panel = Panel::new(&self.right, w, w);
                for id in block.targets.drain(..) {
                    let bits = core::mem::take(&mut block.left[id]);
                    let start = id.index() * w;
                    panel.demand_into(&[bits], &mut self.data[start..start + w]);
                }
            }
        }
    }
}

#[derive(Copy, Clone)]
pub(super) enum Contribution {
    Reader,
    Export,
}

#[derive(Default, Copy, Clone)]
struct Row {
    // Ordinary readers propagate. Scope exports are terminal memberships.
    base: [usize; 2],
    now: [usize; 2],
}

pub(super) struct Counts {
    rows: LiveTable<Row>,
    changed: Vec<Live>,
    stack: Vec<Live>,
}
const _: () =
    assert!(size_of::<Row>() + 2 * size_of::<Live>() == demand::COUNT_WORDS * size_of::<usize>());

impl Counts {
    pub(super) fn new(
        graph: &AndOrGraph,
        frontier: &Frontier,
        edges: impl FnMut(Live, Contribution, &mut dyn FnMut(Live)),
    ) -> Self {
        let len = graph.len();
        let mut counts = Self {
            rows: graph.table(Row::default()),
            changed: Vec::with_capacity(len),
            stack: Vec::with_capacity(len),
        };
        counts.populate(graph, frontier, edges);
        counts
    }

    pub(super) fn rebuild(
        &mut self,
        graph: &AndOrGraph,
        frontier: &Frontier,
        edges: impl FnMut(Live, Contribution, &mut dyn FnMut(Live)),
    ) {
        self.rows.fill(Row::default());
        self.changed.clear();
        self.stack.clear();
        self.populate(graph, frontier, edges);
    }

    fn populate(
        &mut self,
        graph: &AndOrGraph,
        frontier: &Frontier,
        mut edges: impl FnMut(Live, Contribution, &mut dyn FnMut(Live)),
    ) {
        self.rows[graph.root_live()].base[0] = 1;
        let sources = [
            (Contribution::Reader, &frontier.order),
            (Contribution::Export, &frontier.scopes),
        ];
        for (kind, list) in sources {
            for &id in list {
                if self.rows[id].base[0] != 0 {
                    edges(id, kind, &mut |child| {
                        self.rows[child].base[kind as usize] += 1;
                    });
                }
            }
        }
        for &id in frontier.order.iter().chain(&frontier.scopes) {
            self.rows[id].now = self.rows[id].base;
        }
    }

    /// Undo just the preceding cut. A producer loses its outgoing edges
    /// only when it loses its last propagating reader.
    pub(super) fn cut(
        &mut self,
        site: Live,
        mut scoped: impl FnMut(Live) -> bool,
        mut edges: impl FnMut(Live, Contribution, &mut dyn FnMut(Live)),
    ) {
        for id in self.changed.drain(..) {
            self.rows[id].now = self.rows[id].base;
        }
        if self.rows[site].now[0] == 0 {
            return;
        }
        self.stack.push(site);
        while let Some(id) = self.stack.pop() {
            let kind = if scoped(id) {
                Contribution::Export
            } else {
                Contribution::Reader
            };
            edges(id, kind, &mut |child| {
                let row = &mut self.rows[child];
                if row.now == row.base {
                    self.changed.push(child);
                }
                let count = &mut row.now[kind as usize];
                *count = count
                    .checked_sub(1)
                    .expect("demand contribution removed twice");
                if matches!(kind, Contribution::Reader) && *count == 0 {
                    self.stack.push(child);
                }
            });
        }
    }
}

#[test]
fn packed_product_preserves_overlaps_and_short_last_panel() {
    // Reader words include both ends of each packed lane. Destination
    // rows begin with an existing membership and survive repeated pushes.
    let targets = 39;
    let sources: Vec<_> = (0..32).map(Live::from_index).collect();
    let len = targets + sources.len();
    for traversal in [Traversal::Dense, Traversal::Sparse] {
        let mut actual = Packed::new(
            len,
            demand::Plan {
                traversal,
                words: 2,
            },
        );
        let mut expected = vec![1u64; targets];
        let cut = LiveTable::from_fn(len, |_| 0);
        for i in 0..targets {
            actual.data[(sources.len() + i) * 2] = 1;
        }
        for width in [32, 0, 1, 31, 4] {
            for i in 0..width {
                let lanes = 0x8000_0000_8000_0001u64.rotate_left(i as u32);
                actual.data[2 * i] = lanes as u32;
                actual.data[2 * i + 1] = (lanes >> 32) as u32;
                for (j, value) in expected.iter_mut().enumerate() {
                    if !(i + j).is_multiple_of(3) {
                        *value |= lanes;
                    }
                }
            }
            actual.push(&sources[..width], &cut, |id, visit| {
                for j in 0..targets {
                    if !(id.index() + j).is_multiple_of(3) {
                        visit(Live::from_index(sources.len() + j));
                    }
                }
            });
            for (j, &value) in expected.iter().enumerate() {
                let i = 2 * (sources.len() + j);
                let observed = u64::from(actual.data[i]) | u64::from(actual.data[i + 1]) << 32;
                assert_eq!(observed, value);
            }
        }
    }
}
