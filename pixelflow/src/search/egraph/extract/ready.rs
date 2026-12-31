//! A fixed decision is affine in queue position and remaining length.
//! Cache the intercept per member. With no positional terms a replacement
//! only changes its own heap key. Otherwise update the two varying terms
//! in discovery order, retaining the original stable tie key.
use super::{
    Candidate, EClassId, Live, LiveTable, Priced, Work,
    decision::{
        member::Key,
        schedule::{Inputs, Weights},
    },
};
use alloc::collections::BTreeSet;

type Rank = (u128, Key, EClassId, Live);
pub(super) struct Quote {
    rank: Rank,
    before: u128,
    after: u128,
}

pub(super) struct Queue {
    ordered: Vec<Option<Quote>>,
    positions: LiveTable<usize>,
    keys: BTreeSet<Rank>,
    variable: usize,
}

impl Queue {
    pub(super) fn new(positions: LiveTable<usize>) -> Self {
        Self {
            ordered: Vec::new(),
            positions,
            keys: BTreeSet::new(),
            variable: 0,
        }
    }

    fn remove(&mut self, id: Live) {
        let old = self.ordered[self.positions[id]]
            .take()
            .expect("absent ready quote");
        assert!(self.keys.remove(&old.rank), "lost ready rank");
        self.variable -= usize::from(old.before != 0 || old.after != 0);
    }

    pub(super) fn insert(&mut self, quote: Quote) {
        self.positions[quote.rank.3] = self.ordered.len();
        self.ordered.push(None);
        self.place(quote);
    }

    pub(super) fn replace(&mut self, quote: Quote) {
        self.remove(quote.rank.3);
        self.place(quote);
    }

    fn place(&mut self, quote: Quote) {
        let slot = self.positions[quote.rank.3];
        assert!(self.keys.insert(quote.rank), "duplicate ready member");
        self.variable += usize::from(quote.before != 0 || quote.after != 0);
        self.ordered[slot] = Some(quote);
    }

    pub(super) fn pop(&mut self) -> Option<Live> {
        let id = if self.variable == 0 {
            self.keys.first()?.3
        } else {
            let n = self.keys.len();
            self.ordered
                .iter()
                .flatten()
                .enumerate()
                .map(|(i, q)| {
                    let (fixed, key, class, live) = q.rank;
                    let rank = fixed
                        .checked_add(q.before * i as u128 + q.after * (n - i - 1) as u128)
                        .expect("priority overflow");
                    (rank, key, class, live)
                })
                .min()
                .expect("variable ready row")
                .3
        };
        self.remove(id);
        if self.keys.is_empty() {
            self.ordered.clear()
        }
        Some(id)
    }
}

impl<W: Work> Priced<W> {
    /// The intercept and positional slopes of a member's queue priority.
    pub(super) fn ready_quote(
        &self,
        graph: &crate::search::egraph::and_or::AndOrGraph,
        candidate: Candidate,
        weights: Weights,
    ) -> Quote {
        let row = Inputs {
            alternatives: graph.candidates(candidate.live()).len() as u128,
            dependencies: graph.children(candidate).len() as u128,
            work: self.cost.prior() as u128,
            critical_path: self.critical_path as u128,
            ..Default::default()
        };
        Quote {
            rank: (
                weights.dot(row),
                self.key,
                candidate.class(),
                candidate.live(),
            ),
            before: weights.position.into(),
            after: weights.remaining.into(),
        }
    }
}
