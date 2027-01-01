//! Through a conditional, losing a single reader can move a producer
//! between the unconditional sum and one private arm. Project the old
//! and proposed reach sets onto just the changed members, one bit each.
//! Every other member makes the same contribution in both selections.
use super::*;

#[derive(Clone, Copy, Default)]
struct Membership {
    old: u64,
    new: u64,
}

impl Membership {
    fn union(self, other: Self) -> Self {
        Self {
            old: self.old | other.old,
            new: self.new | other.new,
        }
    }

    fn split([mask, yes, no]: [Self; 3]) -> [Self; 3] {
        let groups = |m: u64, y: u64, n: u64| [m | (y & n), y & !(m | n), n & !(m | y)];
        let a = groups(mask.old, yes.old, no.old);
        let b = groups(mask.new, yes.new, no.new);
        core::array::from_fn(|i| Self {
            old: a[i],
            new: b[i],
        })
    }
}

pub(super) struct Changes<W> {
    tags: LiveTable<u8>,
    marked: Vec<Live>,
    projected: LiveTable<Option<Membership>>,
    touched: Vec<Live>,
    bits: LiveTable<u64>,
    rows: Vec<(Live, W, W)>,
    arms: LiveTable<Option<[W; 2]>>,
    steps: LiveTable<Option<W>>,
}

impl<W: Work> Changes<W> {
    pub(super) fn new(len: usize) -> Self {
        Self {
            tags: LiveTable::from_fn(len, |_| 0),
            marked: Vec::new(),
            projected: LiveTable::from_fn(len, |_| None),
            touched: Vec::new(),
            bits: LiveTable::from_fn(len, |_| 0),
            rows: Vec::with_capacity(u64::BITS as usize),
            arms: LiveTable::from_fn(len, |_| None),
            steps: LiveTable::from_fn(len, |_| None),
        }
    }

    pub(super) fn invalidate(&mut self, readers: impl Iterator<Item = Live>) {
        for id in readers {
            self.arms[id] = None;
            self.steps[id] = None;
        }
    }

    pub(super) fn clear_scopes(&mut self) {
        self.arms.fill(None);
        self.steps.fill(None);
    }

    fn record(&mut self, live: Live, old: W, new: W) -> Option<u64> {
        let bit = 1u64.checked_shl(self.rows.len() as u32)?;
        self.rows.push((live, old, new));
        self.bits[live] = bit;
        Some(bit)
    }

    fn save(&mut self, live: Live, mask: Membership) {
        self.projected[live] = Some(mask);
        self.touched.push(live);
    }

    pub(super) fn begin<C: CostFunction, T: TieBreak, R: StageRecorder>(
        &mut self,
        p: &SharedPricer<'_, '_, C, T, R, W>,
        choice: Candidate,
        own: W,
    ) -> Option<usize> {
        for id in self.touched.drain(..) {
            self.projected[id] = None;
        }
        for (id, _, _) in self.rows.drain(..) {
            self.bits[id] = 0;
        }
        let site = choice.live();
        settled(&p.sets.reach, site).for_each(|m| {
            let id = Live::from_index(m as usize);
            self.tags[id] = 1;
            self.marked.push(id);
        });
        p.exports(choice, |id| {
            if self.tags[id] == 0 {
                self.marked.push(id);
            }
            self.tags[id] |= 2;
        });
        self.tags[site] = 3;
        let mut delta = Membership::default();
        let mut full = false;
        while let Some(id) = self.marked.pop() {
            let tag = core::mem::take(&mut self.tags[id]);
            if tag == 3 {
                continue;
            }
            let cost = p.sets.own[id];
            if let Some(bit) = self.record(id, cost, cost) {
                if tag == 1 {
                    delta.old |= bit;
                } else {
                    delta.new |= bit;
                }
            } else {
                full = true;
            }
        }
        if full {
            return None;
        }
        let bit = self.record(site, p.sets.own[site], own)?;
        delta.old |= bit;
        delta.new |= bit;
        self.save(site, delta);
        // Only membership differences can change row sizes. Repricing a
        // reader adds a tracked charge, never a newly reachable reader.
        Some(self.rows.len() - 1)
    }

    fn read(&mut self, sets: &ReachSets<W>, id: Live) -> Membership {
        if let Some(m) = self.projected[id] {
            return m;
        }
        let mut word = 0;
        match settled(&sets.reach, id) {
            Reach::Sparse(members) => {
                for &m in members {
                    word |= self.bits[Live::from_index(m as usize)];
                }
            }
            Reach::Dense { bits, .. } => {
                for &(member, _, _) in &self.rows {
                    let (i, mask) = bit_of(member.index() as u32);
                    if bits[i] & mask != 0 {
                        word |= self.bits[member];
                    }
                }
            }
        }
        let m = Membership {
            old: word,
            new: word,
        };
        self.save(id, m);
        m
    }

    fn adjust(&self, base: W, m: Membership) -> W {
        let mut total = base;
        let mut before = m.old;
        while before != 0 {
            total = total.remove(self.rows[before.trailing_zeros() as usize].1);
            before &= before - 1;
        }
        let mut after = m.new;
        while after != 0 {
            total = total.add(self.rows[after.trailing_zeros() as usize].2);
            after &= after - 1;
        }
        total
    }

    /// Each guard's original sums are cached for this incumbent only.
    /// Keep both arms separate through the matrix's rounding operation.
    pub(super) fn propagate<C: CostFunction, T: TieBreak, R: StageRecorder>(
        &mut self,
        p: &mut SharedPricer<'_, '_, C, T, R, W>,
        Resolved { choice, form }: Resolved<'_>,
        mut own: W,
    ) -> Option<W> {
        let site = choice.live();
        let node = p
            .state
            .problem
            .egraph()
            .node(p.state.problem.graph().node_id(choice));
        let mut exposed = if let Some(inputs) = p.if_operands(choice, node) {
            let [kept, yes, no] = Membership::split(inputs.map(|id| self.read(&p.sets, id)));
            let prices = p.state.policy();
            let [a, b] = *self.arms[site].get_or_insert_with(|| {
                let [mask, left, right] = inputs;
                p.sets.if_scope(mask, left, right, prices).2
            });
            if a.prior() == u64::MAX || b.prior() == u64::MAX {
                return None;
            }
            own = own.add(W::arms(prices, self.adjust(a, yes), self.adjust(b, no)));
            kept
        } else if let ENode::Fold { header, .. } = form {
            let trips = p.state.dp.costs.trips(*header);
            let fold = header.fold();
            let index = fold.binder().var();
            let acc = fold.acc().var();
            let mut inputs = p.state.problem.operands(choice, node);
            let init = inputs.next().expect("a fold has init");
            let step_id = inputs.next().expect("a fold has step");
            let mut keep = core::iter::once(init)
                .chain(inputs)
                .fold(Membership::default(), |total, id| {
                    total.union(self.read(&p.sets, id))
                });
            if trips != 0 {
                let step = *self.steps[site].get_or_insert_with(|| {
                    p.fold_scope(choice, node, form)
                        .expect("a fold has a step")
                        .2
                });
                if step.prior() == u64::MAX {
                    return None;
                }
                let reach = self.read(&p.sets, step_id);
                let mut varying = 0;
                for &(live, _, _) in &self.rows {
                    let v = p.state.var(live);
                    if v.depends_on(index) || v.depends_on(acc) {
                        varying |= self.bits[live];
                    }
                }
                let paid = Membership {
                    old: reach.old & varying,
                    new: reach.new & varying,
                };
                own = own.add(self.adjust(step, paid).repeat(trips));
                keep.old |= reach.old & !varying;
                keep.new |= reach.new & !varying;
            }
            keep
        } else {
            p.state
                .problem
                .graph()
                .children(choice)
                .iter()
                .fold(Membership::default(), |total, child| {
                    total.union(self.read(&p.sets, child.live))
                })
        };
        let old = p.sets.own[site];
        if old.prior() != own.prior() || old.adjustment() != own.adjustment() {
            let bit = self.record(site, old, own)?;
            exposed.old |= bit;
            exposed.new |= bit;
        }
        self.save(site, exposed);
        Some(own)
    }

    /// Only changed contributions need comparison. A private saving
    /// below this guard has already been charged to its own row.
    pub(super) fn nondecreasing(&self, site: Live) -> bool {
        let exposed = self.projected[site].expect("projected boundary");
        if exposed.old != exposed.new {
            return false;
        }
        let mut bits = exposed.old;
        while bits != 0 {
            let (_, old, new) = self.rows[bits.trailing_zeros() as usize];
            if old.prior() > new.prior() {
                return false;
            }
            bits &= bits - 1;
        }
        true
    }

    pub(super) fn total(&self, root: Live, before: W) -> W {
        self.adjust(before, self.projected[root].expect("root must be repriced"))
    }
}
