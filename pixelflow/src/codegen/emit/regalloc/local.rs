//! The local allocator: one pass over the instructions in layout order.
//!
//! A value stays in its register until something needs the register, and a
//! value that is read while in none is reloaded into a fresh one that stays
//! until it is needed in turn. What the scan gives up a register for is
//! priced by [`Prices::eviction`], whose prior is: the value
//! that is defined again rather than stored, then the one that costs no store,
//! then the one read farthest out.
//!
//! **A repeatable definition can stay deferred.** By default, an instruction the backend can
//! recompute ([`IsaBackend::rematerializable`]: a pool load, a zero, an
//! all-ones) is not placed where it is selected. It is held until a read finds
//! its value in no register, and is placed again before that read, as often as
//! that happens. It has no slot and no store. A trial may instead place it
//! once and let it spill. Unused definitions stay deferred.
//!
//! **A spilled value is stored at a dominating point**, never at the
//! eviction point, which a guard can skip. The scan only learns that a value
//! must be stored when it first evicts it, so the store is inserted
//! retroactively: it is kept beside the definition it follows and placed
//! there when the blocks are bound. A definition that runs every trip of a
//! loop which is over by then may instead be stored at its exit, once.
//!
//! **A loop carries its hottest values.** The values live into a loop's head
//! that its reads save the most reloads on, and the loop's own parameters, keep
//! a register from before the head to the latch ([`plan_carries`], priced by
//! the reloads they save and bounded by what a file has beyond a reserve). The
//! preheader makes them resident, nothing evicts them inside, and the backward
//! branch moves each parameter's next value into the parameter's register: a
//! parallel move, with the value written there in the first place wherever the
//! parameter is dead by then. Every other value live into the head is stored and
//! dropped there, so inside the loop its home is its slot and the reloads are
//! split values that are dead before the latch. A parameter that is not carried
//! is slot-homed too: a branch stores its arguments to it.
//!
//! **A join takes what the paths agree on.** A forward branch leaves its state
//! for the block it reaches, and the block starts in their intersection
//! ([`Scan::arrive`]): a value is in a register when it is in the same one on
//! every path that defines it. A value an arm defines exists on the path
//! through the arm alone, so the join takes its register from that path; one
//! some path evicted, or placed again, is read from its slot after the join,
//! and a reload made inside an arm dies at the arm's end. The slots stay
//! valid on every path because each is written right after its definition.
//!
//! The slots are the second register file. Liveness is intervals in layout
//! order: a value lives from its definition to its last read, a value defined
//! before a loop and read inside it lives to the loop's latch, and a block
//! parameter lives from the first branch that passes it an argument. The
//! narrow slots are laid out before the scan, from the peak number of narrow
//! values live at once; a vector slot is leased for one value's interval when
//! the value is first stored.
//!
//! **Each instruction is bound as it is placed.** The scan holds every lease,
//! so an operand's token is borrowed from the lease its value holds at that
//! point; a read whose register a write of the same instruction takes is bound
//! through the write's. A slot is a descriptor fixed at mint, and the frame's
//! size reaches `Enter` and `Ret` through a handle the scan fills when it
//! ends. There is no register-number table.

use super::policy::{self, Budget, Candidate, Eviction, Order, Prices, Saved, Seat};
use super::resource::{
    Frame, FrameBytes, In, InOut, Leases, Lent, Out, Pool, Pressure, SlotLease, SlotName,
};
use super::{Allocated, Emitted, Origin, RegisterAllocator};
use crate::codegen::emit::asm::Label;
use crate::codegen::emit::build::{self, Spiller};
use crate::codegen::emit::{
    Access, Block, Bound, Class, ClassId, File, FileId, FrameSlot, Function, IsaBackend, Operand,
    Pushed, Rebind, Reread, Selected, Target, Value, ValueName, operands as inst_operands,
};
use crate::codegen::error::CompileError;
use crate::codegen::pass::Pass;
use alloc::collections::{BTreeMap, BinaryHeap};
use alloc::rc::Rc;
use alloc::vec::Vec;
use core::cell::{OnceCell, RefCell};
use core::cmp::Reverse;
use core::ops::Range;

/// What the allocator knows of one value before it places anything.
struct Life {
    class: ClassId,
    /// Where it is defined: an instruction's position, or for a block
    /// parameter the block's first.
    def: usize,
    /// The first position its slot is needed: `def`, or earlier for a
    /// parameter that a branch fills.
    from: usize,
    /// The last position its slot is needed.
    last: usize,
    read: bool,
    /// Where its positions are among the scan's, which are sorted by value.
    reads: Range<usize>,
    /// Read inside a loop that does not contain its definition.
    hoisted: bool,
    slot: Option<SlotName>,
    /// Whether the slot holds the value from here on: it has been stored, or
    /// it is a parameter, which a branch fills.
    stored: bool,
    /// The latch of the loop that carries it: its register is its own, and
    /// nothing evicts it, up to that position.
    carried_until: Option<usize>,
    /// The selected instruction that defines it again, for a value that is
    /// placed only where a read needs it ([`IsaBackend::rematerializable`]): an
    /// index into the scan's instructions.
    remat: Option<usize>,
    /// Whether its definition can be placed again, known before the scan: such
    /// a value is never stored, so it needs no slot.
    recompute: Recompute,
    /// How a read gets the value when no register holds it
    /// ([`IsaBackend::reread`]).
    reread: Reread,
    /// The general registers lent to nothing right after its definition, by
    /// number: the allocator's record of that point, which a store placed
    /// there behind the scan ([`Scan::store_at_definition`]) draws on.
    free_general: u64,
}

/// Whether a value's definition can be placed again, and what that reads.
#[derive(Clone, Copy)]
enum Recompute {
    No,
    /// It reads no register: a zero, an all-ones, an immediate, an x86
    /// RIP-relative pool load.
    Leaf,
    /// It reads one value: an aarch64 pool load reads the pool's base. A read
    /// of the value is a read of that too, because placing the definition
    /// again reads it.
    Reads(ValueName),
}

/// What the allocator knows of one loop before it places anything.
struct LoopFacts {
    /// Its first position and its last, the one backward branch.
    head: usize,
    latch: usize,
    /// The block that follows the latch's.
    exit: usize,
    /// How many times its body runs per call, an estimate's price for a fold
    /// whose range is not known.
    trips: u64,
    parent: Option<usize>,
    /// The head's parameters, and what the backward branch passes to them.
    params: Vec<ValueName>,
    latch_args: Vec<ValueName>,
}

impl LoopFacts {
    fn takes(&self, param: u64) -> bool {
        self.params.iter().any(|p| p.id == param)
    }
}

/// Every value's [`Life`], and the positions that read it.
struct Liveness {
    lives: Vec<Life>,
    /// `(value, position)` for every read, in layout order.
    reads: Vec<(u64, usize)>,
    /// Each loop, from its head to its one backward branch.
    loops: Vec<LoopFacts>,
    /// How many instructions there are.
    positions: usize,
}

impl Liveness {
    fn of<B: IsaBackend>(
        function: &Function<B>,
        prices: &Choices<'_, impl Prices>,
    ) -> (Self, Budget) {
        let lives = function
            .classes
            .iter()
            .map(|&class| Life {
                class,
                def: 0,
                from: 0,
                last: 0,
                read: false,
                reads: 0..0,
                hoisted: false,
                slot: None,
                stored: false,
                carried_until: None,
                remat: None,
                recompute: Recompute::No,
                reread: Reread::Slot,
                free_general: 0,
            })
            .collect();

        let mut starts = Vec::with_capacity(function.blocks.len());
        let mut position = 0;
        for block in &function.blocks {
            starts.push(position);
            position += block.insts.len();
        }
        let at: BTreeMap<Label, usize> = function
            .blocks
            .iter()
            .enumerate()
            .map(|(i, block)| (block.label, i))
            .collect();
        let mut live = Self {
            lives,
            reads: Vec::new(),
            loops: function
                .loops
                .iter()
                .map(|l| LoopFacts {
                    head: 0,
                    latch: 0,
                    exit: 0,
                    trips: l.trips.weight(),
                    parent: l.parent,
                    params: Vec::new(),
                    latch_args: Vec::new(),
                })
                .collect(),
            positions: 0,
        };
        for (block, &start) in function.blocks.iter().zip(&starts) {
            for param in &block.params {
                let life = &mut live.lives[param.id as usize];
                (life.def, life.from, life.last) = (start, start, start);
            }
        }

        // A loop is the run of positions from its head to its one backward
        // branch.
        let mut position = 0;
        for (i, block) in function.blocks.iter().enumerate() {
            position += block.insts.len();
            let targets = block.insts.last().into_iter().flat_map(|p| &p.operands);
            for operand in targets {
                let Operand::Target(target) = operand else {
                    continue;
                };
                if at[&target.label] > i {
                    continue;
                }
                let l = function
                    .loops
                    .iter()
                    .position(|l| l.head == target.label)
                    .expect("a backward branch targets a loop's head");
                let facts = &mut live.loops[l];
                facts.head = starts[at[&target.label]];
                facts.latch = position - 1;
                facts.exit = i + 1;
                facts.params = function.blocks[at[&target.label]].params.clone();
                facts.latch_args = target.args.clone();
            }
        }
        live.positions = position;

        // A trial compares placing each repeatable definition once against
        // placing it at its reads. Resolve this before computing dependencies,
        // carry costs and the mandatory narrow frame reserve.
        let direct = (prices.graph.is_some() || prices.base.price_definitions()).then(|| {
            let mut counts = alloc::vec![0usize; function.classes.len()];
            for operand in function
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .flat_map(|p| &p.operands)
            {
                match operand {
                    Operand::Reg { value, access } if access.reads() => {
                        counts[value.id as usize] += 1
                    }
                    Operand::Target(t) => {
                        for arg in &t.args {
                            counts[arg.id as usize] += 1;
                        }
                    }
                    Operand::Reg { .. } | Operand::Frame(_) => {}
                }
            }
            counts
        });
        let mut floor = [0usize; 4];
        let mut position = 0;
        for block in &function.blocks {
            for pushed in &block.insts {
                let mut reread = B::reread(&pushed.inst);
                let mut deferred = false;
                if B::rematerializable(&pushed.inst)
                    && let [Operand::Reg { value, .. }, reads @ ..] = &pushed.operands[..]
                {
                    let life = &mut live.lives[value.id as usize];
                    let mut reads = reads.iter().filter_map(|operand| match operand {
                        Operand::Reg { value, .. } => Some(*value),
                        Operand::Target(_) | Operand::Frame(_) => None,
                    });
                    let operand = reads.next();
                    if let Some(counts) = &direct
                        && counts[value.id as usize] != 0
                        && !prices.at(value.id).defer(
                            value.id,
                            policy::Definition {
                                pool: matches!(reread, Reread::Pool),
                                idiom: matches!(reread, Reread::Idiom),
                                dependent: operand.is_some(),
                                reads: counts[value.id as usize],
                            },
                        )
                    {
                        reread = Reread::Slot;
                    } else {
                        life.recompute = operand.map_or(Recompute::Leaf, Recompute::Reads);
                        deferred = true;
                    }
                    assert!(
                        reads.next().is_none(),
                        "a rematerializable instruction reads at most one value"
                    );
                }
                // The scan pins all reads and their recomputation chains.
                // Count tied writes separately in case the live input needs
                // copying. A carried parameter's new home is already charged
                // to carry capacity, its incoming argument is a pinned read.
                // A deferred definition is not placed here — its reads are
                // accounted for at each use via `Liveness::read` — so skip
                // recording a read at its definition site (otherwise an
                // unused deferred definition leaves its base held past its
                // last recorded read when `instruction` returns early).
                let mut needed = [0usize; 4];
                for operand in &pushed.operands {
                    match operand {
                        Operand::Reg { value, access } if access.reads() => {
                            if !deferred {
                                live.read(*value, position, &mut needed);
                            }
                        }
                        Operand::Reg { value, .. } => {
                            needed[value.class.file() as usize] += 1;
                            let life = &mut live.lives[value.id as usize];
                            (life.def, life.from, life.last) = (position, position, position);
                            life.reread = reread;
                        }
                        Operand::Target(target) => {
                            for &arg in &target.args {
                                live.read(arg, position, &mut needed);
                            }
                            let params = &function.blocks[at[&target.label]].params;
                            for param in params {
                                let life = &mut live.lives[param.id as usize];
                                life.from = life.from.min(position);
                                life.last = life.last.max(position);
                            }
                        }
                        Operand::Frame(_) => unreachable!("selection names no frame slot"),
                    }
                }
                if needed[FileId::Vector as usize] > 0 {
                    needed[FileId::General as usize] += B::VECTOR_SPILL_GPRS;
                }
                for (peak, n) in floor.iter_mut().zip(needed) {
                    *peak = (*peak).max(n);
                }
                position += 1;
            }
        }
        (live, floor)
    }

    /// Group the reads by value, and give each value the range of the returned
    /// positions that are its own.
    fn index_reads(&mut self) -> Vec<usize> {
        self.reads.sort_unstable();
        let mut start = 0;
        while let Some(&(value, _)) = self.reads.get(start) {
            let len = self.reads[start..].partition_point(|&(v, _)| v == value);
            self.lives[value as usize].reads = start..start + len;
            start += len;
        }
        self.reads.iter().map(|&(_, position)| position).collect()
    }

    /// Value `v` is read at `position`.
    fn read(&mut self, v: ValueName, position: usize, needed: &mut Budget) {
        needed[v.class.file() as usize] += 1;
        self.reads.push((v.id, position));
        let life = &mut self.lives[v.id as usize];
        life.read = true;
        life.last = life.last.max(position);
        for facts in &self.loops {
            if (facts.head..=facts.latch).contains(&position) && life.def < facts.head {
                life.last = life.last.max(facts.latch);
                life.hoisted = true;
            }
        }
        if let Recompute::Reads(base) = life.recompute {
            self.read(base, position, needed);
        }
    }
}

/// Give every narrow value that is read a slot; lay the narrow region out for
/// them. A vector value's slot is leased when it is first stored.
fn layout(
    lives: &mut [Life],
    frame: &mut Frame,
    prices: &Choices<'_, impl Prices>,
) -> Result<(), CompileError> {
    let mut narrow: Vec<usize> = (0..lives.len())
        .filter(|&id| {
            lives[id].read
                && matches!(lives[id].recompute, Recompute::No)
                && matches!(
                    lives[id].class,
                    ClassId::Pointer | ClassId::Integer | ClassId::Opmask
                )
        })
        .collect();
    if prices.ordered(Order::Narrow) {
        narrow.sort_by_cached_key(|&id| {
            (
                lives[id].from,
                prices.rank(Order::Narrow, id as u64, id as u64),
            )
        });
    } else {
        narrow.sort_by_key(|&id| (lives[id].from, id));
    }

    // The peak number of narrow values live at once, by a difference array
    // over positions.
    let end = lives.iter().map(|life| life.last).max().unwrap_or(0) + 2;
    let mut delta = alloc::vec![0i64; end];
    for &id in &narrow {
        delta[lives[id].from] += 1;
        delta[lives[id].last + 1] -= 1;
    }
    let peak = delta
        .iter()
        .scan(0, |live, d| {
            *live += d;
            Some(*live)
        })
        .max()
        .unwrap_or(0);
    frame.reserve_narrow(peak as u64)?;

    let mut leases: BTreeMap<usize, SlotLease> = BTreeMap::new();
    let mut active: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::new();
    for id in narrow {
        while let Some(&Reverse((last, done))) = active.peek() {
            if last >= lives[id].from {
                break;
            }
            active.pop();
            frame.release(leases.remove(&done).expect("an active value holds a slot"));
        }
        let lease = frame.lease_narrow(id as u64, prices.at(id as u64));
        lives[id].slot = Some(lease.name());
        leases.insert(id, lease);
        active.push(Reverse((lives[id].last, id)));
    }
    Ok(())
}

/// The price may leave extra leases free. A carry must never claim the
/// space needed to place an instruction, even for an all-zero price row.
fn carry_capacity(available: usize, needed: usize, reserve: u128) -> usize {
    let keep = reserve.max(needed as u128).min(available as u128);
    available - usize::try_from(keep).expect("bounded by the physical register count")
}

/// The values each loop carries in registers, from before its head to its
/// latch: the ones whose reads inside it save the most reloads, while no loop
/// has more of a file's registers carried than the file's budget.
///
/// A candidate is a value live into a loop's head, or one of its parameters,
/// and `prices` says what its reads inside the loop would cost: one reload
/// per read per time the read runs, and for a parameter one store per trip.
/// A carry that saves nothing at those prices is not a candidate.
/// Consider overlapping scopes once per value, outermost first by default.
/// Disjoint siblings may carry the same value independently.
fn plan_carries(
    live: &Liveness,
    reads: &[usize],
    budget: Budget,
    prices: &Choices<'_, impl Prices>,
) -> Vec<Vec<u64>> {
    let loops = &live.loops;

    // What one read costs, by position: the trips of the innermost loop it is
    // in. A nest is listed outer loop first.
    let mut trips_at = alloc::vec![1u64; live.positions];
    for facts in loops {
        trips_at[facts.head..=facts.latch].fill(facts.trips);
    }

    // A carry across a loop is live across every loop inside it.
    let mut inside: Vec<Vec<usize>> = (0..loops.len()).map(|l| alloc::vec![l]).collect();
    for (j, facts) in loops.iter().enumerate() {
        let mut outer = facts.parent;
        while let Some(o) = outer {
            inside[o].push(j);
            outer = loops[o].parent;
        }
    }

    let mut candidates = Vec::new();
    let mut scopes = Vec::new();
    for (id, life) in live.lives.iter().enumerate() {
        let file = life.class.file();
        if !life.read || budget[file as usize] == 0 {
            continue;
        }
        let own = &reads[life.reads.clone()];
        let mut chosen: Vec<usize> = Vec::new();
        scopes.clear();
        for (l, facts) in loops.iter().enumerate() {
            // A loop's parameters are defined at its head.
            let param = life.def == facts.head && facts.takes(id as u64);
            if life.def >= facts.head && !param {
                continue;
            }
            let (from, to) = (
                own.partition_point(|&p| p < facts.head),
                own.partition_point(|&p| p <= facts.latch),
            );
            if from != to {
                scopes.push((l, param, from, to));
            }
        }
        let prices = prices.at(id as u64);
        if prices.ordered(Order::CarryScope) {
            scopes
                .sort_by_cached_key(|&(l, ..)| prices.rank(Order::CarryScope, id as u64, l as u64));
        }
        for &(l, param, from, to) in &scopes {
            let facts = &loops[l];
            let covered = chosen
                .iter()
                .any(|&o| loops[o].head <= facts.latch && facts.head <= loops[o].latch);
            if covered {
                continue;
            }
            // Trips are at most `u64::MAX`, so no count of reads a function
            // can hold overflows a column.
            let visits = own[from..to].iter().map(|&p| u128::from(trips_at[p])).sum();
            let mut saved = Saved::default();
            *match life.reread {
                Reread::Slot => &mut saved.reloads,
                Reread::Pool => &mut saved.pool_reads,
                Reread::Idiom => &mut saved.idioms,
            } = visits;
            if param {
                saved.latch_stores = u128::from(facts.trips);
            }
            let weight = prices.carry(id as u64, l, saved);
            if weight == 0 {
                continue;
            }
            chosen.push(l);
            candidates.push(Candidate {
                weight,
                tie: prices.rank(Order::CarryTie, id as u64, id as u64),
                class: file,
                live_across: inside[l].clone(),
                root: (id as u64, l),
            });
        }
    }

    let mut plan = alloc::vec![Vec::new(); loops.len()];
    for (value, l) in policy::carried(candidates, loops.len(), budget) {
        plan[l].push(value);
    }
    plan
}

/// The allocator: one scan in layout order, binding every value to leases of
/// `pool` and slots of `frame`.
pub(in crate::codegen::emit) struct LinearScan<'m, B: IsaBackend, M> {
    pub(in crate::codegen::emit) pool: &'m Pool<B>,
    pub(in crate::codegen::emit) frame: &'m mut Frame,
    /// Where the frame's size goes when the scan ends: what the `Enter` and
    /// `Ret` it bound read.
    pub(in crate::codegen::emit) frame_bytes: &'m FrameBytes,
    /// What carries and evictions cost on the target.
    pub(in crate::codegen::emit) prices: &'m M,
}

impl<'m, B: IsaBackend, M: Prices> Pass for LinearScan<'m, B, M> {
    type Input = Function<B>;
    type Output = Allocated<'m, B>;

    fn run(self, function: Function<B>) -> Result<Allocated<'m, B>, CompileError> {
        self.allocate(function)
    }
}

impl<'m, B: IsaBackend, M: Prices> RegisterAllocator<'m, B> for LinearScan<'m, B, M> {
    /// # Errors
    /// [`CompileError::BudgetExceeded`] when the narrow region passes 4,096 slots
    /// or the frame passes `MAX_FRAME`, or a carry plan exhausts a file.
    ///
    /// # Panics
    /// A selection bug, never a fact about a kernel: an instruction holding more
    /// registers of a file than the file has, a `Flags` value read after another
    /// flags write or held to the end of its block, a carried value that is not in
    /// its register at its loop's latch, a loop parameter read past the latch, a
    /// backward branch whose moves form a register cycle (no producer before a loop
    /// passes one parameter to another), a value dropped at a join that is in no
    /// slot, a block no scanned branch reaches, a loop's exit reached by anything
    /// but its latch, or an entry block whose first instruction does not make the
    /// frame.
    fn allocate(self, function: Function<B>) -> Result<Allocated<'m, B>, CompileError> {
        let Self {
            pool,
            frame,
            frame_bytes,
            prices,
        } = self;
        let choices = Choices {
            base: prices,
            graph: prices.has_focus().then(|| ValueGraph::of(&function)),
        };
        let (mut live, floor) = Liveness::of(&function, &choices);
        let reads = live.index_reads();
        layout(&mut live.lives, frame, &choices)?;
        let hoisted = live.lives.iter().filter(|life| life.hoisted).count() as u64;
        let beyond = |file, reserve| {
            carry_capacity(pool.file.members(file).len(), floor[file as usize], reserve)
        };
        let budget = [
            beyond(FileId::Vector, prices.vector_reserve()),
            beyond(FileId::General, prices.general_reserve()),
            beyond(
                FileId::Opmask,
                prices.opmask_reserve(pool.file.members(FileId::Opmask).len()),
            ),
            0, // Flags cannot survive a block boundary.
        ];
        let plan = plan_carries(&live, &reads, budget, &choices);
        let Liveness {
            mut lives, loops, ..
        } = live;

        let leases = Leases::new(pool);
        let mut free: [Vec<Lent<B>>; 4] = [
            leases.vector.into_iter().map(Lent::Vector).collect(),
            leases.general.into_iter().map(Lent::General).collect(),
            leases.opmask.into_iter().map(Lent::Opmask).collect(),
            leases.flags.into_iter().map(Lent::Flags).collect(),
        ];
        // The ABI's registers are the entry parameters' to begin with.
        let entry = [function.entry.ctx.name(), function.entry.out.name()];
        let mut held = Held(Vec::new());
        let abi = [leases.entry.ctx, leases.entry.out];
        for (value, lease) in entry.iter().zip(abi) {
            held.insert(value.id, Lent::General(lease));
        }
        // One nothing reads is dead on arrival, which the scan would find only
        // after the first instruction.
        for value in entry {
            if lives[value.id as usize].reads.is_empty() {
                let lent = held.remove(value.id).expect("an entry value is held");
                free[lent.file() as usize].push(lent);
            }
        }
        // The ABI registers are stored, if they ever are, right after the entry
        // block's first instruction, which makes the frame.
        let mut defined: Vec<Option<(usize, usize)>> = alloc::vec![None; lives.len()];
        let free_general = general_mask(&free[FileId::General as usize]);
        for value in entry {
            defined[value.id as usize] = Some((0, 0));
            lives[value.id as usize].free_general = free_general;
        }

        let mut labels = function.labels;
        let text_end = labels.mint();
        let blocks_at = function
            .blocks
            .iter()
            .enumerate()
            .map(|(i, block)| (block.label, (i, block.params.clone())))
            .collect();
        let loop_at = function
            .loops
            .iter()
            .enumerate()
            .map(|(i, l)| (l.head, i))
            .collect();
        let mut scan = Scan {
            pool,
            frame: &mut *frame,
            frame_bytes,
            prices: choices,
            reads,
            lives,
            blocks_at,
            loops,
            plan,
            loop_at,
            active: Vec::new(),
            want: BTreeMap::new(),
            edges: BTreeMap::new(),
            pressure: Pressure::at_entry(pool, &free),
            free,
            held,
            pinned: Vec::new(),
            next: function.classes.len() as u64,
            defined,
            free_general_at_entry: alloc::vec![0; function.blocks.len()],
            deferred: Vec::new(),
            records: Vec::new(),
            late: BTreeMap::new(),
            at: function.blocks[0].label,
            block: 0,
            position: 0,
        };

        let mut shapes = Vec::with_capacity(function.blocks.len());
        for block in function.blocks {
            scan.at = block.label;
            scan.records.push(Vec::new());
            scan.head(block.label)?;
            for pushed in block.insts {
                scan.instruction(pushed)?;
                scan.position += 1;
            }
            let flags = scan
                .held
                .iter()
                .find_map(|(id, lent)| (lent.file() == FileId::Flags).then_some(id));
            if let Some(flags) = flags {
                panic!(
                    "value {flags} is a flags value live at the end of {:?}, and no flags value is live at a label",
                    block.label
                );
            }
            shapes.push((block.label, block.scope));
            scan.block += 1;
        }
        assert!(
            scan.held.0.is_empty() && scan.active.is_empty() && scan.edges.is_empty(),
            "values are held after the last instruction: {:?}, loops are open (by index): {:?}, and branches to {:?} were never arrived at",
            scan.held.iter().map(|(id, _)| id).collect::<Vec<_>>(),
            scan.active.iter().map(|a| a.index).collect::<Vec<_>>(),
            scan.edges.keys()
        );
        let Scan {
            records,
            mut late,
            pressure,
            plan,
            ..
        } = scan;
        let carried = plan
            .iter()
            .try_fold(0u64, |count, values| {
                count.checked_add(u64::try_from(values.len()).expect("loop carry count fits u64"))
            })
            .expect("total loop carries exceed u64");

        let slots = frame.minted();
        let writes = pool.writes();
        let saved = pool.callee_saved().save_mask(writes);
        frame_bytes.set(frame.bytes(), saved);
        let mut blocks = Vec::with_capacity(records.len());
        for (b, (block, (label, scope))) in records.into_iter().zip(shapes).enumerate() {
            let mut insts = late.remove(&StorePoint::Entry(b)).unwrap_or_default();
            for (k, emitted) in block.into_iter().enumerate() {
                insts.push(emitted);
                insts.extend(late.remove(&StorePoint::After(b, k)).unwrap_or_default());
            }
            blocks.push(Block {
                label,
                params: Vec::new(),
                insts,
                scope,
            });
        }
        assert!(
            late.is_empty(),
            "stores were placed at points no block has: {:?}",
            late.keys()
        );

        Ok(Allocated {
            blocks,
            loops: function.loops,
            constants: function.constants,
            labels,
            text_end,
            writes,
            pressure,
            carried,
            frame_bytes: frame.bytes(),
            slots,
            hoisted,
            scheduled: function.scheduled,
        })
    }
}

/// Where an evicted value's store goes in the blocks.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum StorePoint {
    /// Right after the record at this block and index.
    After(usize, usize),
    /// At the start of this block.
    Entry(usize),
}

/// A loop the scan is inside: where its carried values live.
struct Active {
    index: usize,
    /// Each carried parameter: its lease, taken at the loop's entry, is its
    /// home to the latch.
    homes: Vec<u64>,
    /// Each carried value defined before the loop, and its register.
    carried: Vec<(u64, u8)>,
}

/// The register each value in one holds, by file and number, in id order.
type Residents = Vec<(u64, (FileId, u8))>;

/// The values in a register and their leases, in id order: a file's registers
/// are few, so a search of them is short, and nothing is allocated per value.
struct Held<'m, B: IsaBackend>(Vec<(u64, Lent<'m, B>)>);

/// The registers of `leases`, by number, as a mask.
fn general_mask<B: IsaBackend>(leases: &[Lent<'_, B>]) -> u64 {
    leases
        .iter()
        .fold(0, |mask, lent| mask | 1 << lent.number())
}

impl<'m, B: IsaBackend> Held<'m, B> {
    fn at(&self, id: u64) -> Result<usize, usize> {
        self.0.binary_search_by_key(&id, |&(held, _)| held)
    }

    fn get(&self, id: u64) -> Option<&Lent<'m, B>> {
        Some(&self.0[self.at(id).ok()?].1)
    }

    /// A lease is a register, so a value already held cannot take another:
    /// the one it had would be dropped, and its register lost.
    fn insert(&mut self, id: u64, lent: Lent<'m, B>) {
        let Err(at) = self.at(id) else {
            panic!("value {id} is already in a register");
        };
        self.0.insert(at, (id, lent));
    }

    fn remove(&mut self, id: u64) -> Option<Lent<'m, B>> {
        Some(self.0.remove(self.at(id).ok()?).1)
    }

    fn iter(&self) -> impl Iterator<Item = (u64, &Lent<'m, B>)> {
        self.0.iter().map(|(id, lent)| (*id, lent))
    }
}

/// What a forward branch leaves for the block it reaches.
struct Edge {
    /// The position of the branch.
    from: usize,
    residents: Residents,
}

/// One register-to-register move of a branch's parallel move: the argument
/// into the parameter's lease.
struct Move {
    arg: ValueName,
    param: ValueName,
}

/// Ordered producer links before the scan consumes the selected instructions.
/// Entry values and phi parameters are typed leaves, so queries cannot follow
/// a loop backedge. Value numbers index this table but never become tokens.
struct ValueGraph<M: Prices> {
    nodes: Vec<Definition<M>>,
    reads: Vec<usize>,
    // At most one installed model per distinct edit vector in this scan.
    models: RefCell<BTreeMap<M::Edits, Rc<M>>>,
}

struct Definition<M> {
    token: u64,
    reads: Range<usize>,
    allocation: OnceCell<Option<Rc<M>>>,
    eviction: OnceCell<Option<Rc<M>>>,
    retie: OnceCell<Option<Rc<M>>>,
}

impl<M> Definition<M> {
    fn leaf(token: u64) -> Self {
        Self {
            token,
            reads: 0..0,
            allocation: OnceCell::new(),
            eviction: OnceCell::new(),
            retie: OnceCell::new(),
        }
    }
}

impl<M: Prices> ValueGraph<M> {
    fn of<B: IsaBackend>(function: &Function<B>) -> Self {
        let mut graph = Self {
            nodes: function
                .classes
                .iter()
                .map(|&c| Definition::leaf(1 + c as u64))
                .collect(),
            reads: Vec::new(),
            models: RefCell::default(),
        };
        for inst in function.blocks.iter().flat_map(|block| &block.insts) {
            graph.record::<B>(inst);
        }
        graph
    }

    fn record<B: IsaBackend>(&mut self, instruction: &Pushed<B::Inst<Selected>>) {
        let start = self.reads.len();
        for operand in &instruction.operands {
            if let Operand::Reg {
                value,
                access: Access::Read,
            } = operand
            {
                self.reads.push(value.id as usize);
            }
        }
        for operand in &instruction.operands {
            if let Operand::Reg { value, access } = operand
                && !access.reads()
            {
                let id = value.id as usize;
                // Spills and copies can mint new temporaries during the scan.
                // A skipped id has no selected definition and cannot be read.
                if id >= self.nodes.len() {
                    self.nodes.resize_with(id + 1, || Definition::leaf(0));
                }
                let node = &mut self.nodes[id];
                assert!(node.allocation.get().is_none(), "redefined a priced value");
                node.token = B::opcode_token(&instruction.inst);
                node.reads = start..self.reads.len();
            }
        }
    }

    fn probe(&self, id: u64, path: &[u16]) -> Option<u64> {
        let mut node = &self.nodes[id as usize];
        for &port in path {
            let producer = self.reads[node.reads.clone()].get(usize::from(port))?;
            node = &self.nodes[*producer];
        }
        Some(node.token)
    }
}

/// Bind prices to a value once, even if it spills and reloads repeatedly.
/// Live register constraints and order positions are always scored afresh.
struct Choices<'m, M: Prices> {
    base: &'m M,
    graph: Option<ValueGraph<M>>,
}

impl<M: Prices> Choices<'_, M> {
    fn for_site(&self, scope: &'static str, value: u64) -> &M {
        let Some(graph) = &self.graph else {
            return self.base;
        };
        let node = &graph.nodes[value as usize];
        let cell = match scope {
            "allocation" => &node.allocation,
            "eviction" => &node.eviction,
            "retie" => &node.retie,
            _ => panic!("unregistered allocator scope"),
        };
        cell.get_or_init(|| {
            let edits = self.base.edits(scope, &|path| graph.probe(value, path))?;
            let mut table = graph.models.borrow_mut();
            Some(Rc::clone(table.entry(edits).or_insert_with_key(|edits| {
                Rc::new(self.base.apply_edits(edits))
            })))
        })
        .as_deref()
        .unwrap_or(self.base)
    }

    fn at(&self, id: u64) -> &M {
        self.for_site("allocation", id)
    }

    fn ordered(&self, order: Order) -> bool {
        self.graph.is_some() || self.base.ordered(order)
    }

    fn rank(&self, order: Order, value: u64, position: u64) -> u128 {
        self.at(value).rank(order, value, position)
    }
}

/// The scan's state: which registers are free, which values are in one, and
/// the instructions placed so far.
struct Scan<'f, 'm, B: IsaBackend, M: Prices> {
    pool: &'m Pool<B>,
    frame: &'f mut Frame,
    frame_bytes: &'m FrameBytes,
    prices: Choices<'m, M>,
    lives: Vec<Life>,
    /// The position of every read, by value and then by position.
    reads: Vec<usize>,
    /// Each block's index and parameters, by label: what a branch's arguments
    /// are stored to.
    blocks_at: BTreeMap<Label, (usize, Vec<ValueName>)>,
    loops: Vec<LoopFacts>,
    /// The values each loop carries (see [`plan_carries`]), and each loop's
    /// index by its head.
    plan: Vec<Vec<u64>>,
    loop_at: BTreeMap<Label, usize>,
    /// The loops the scan is inside, innermost last.
    active: Vec<Active>,
    /// A value a backward branch passes, by the parameter it is passed to: it
    /// is written into that parameter's register when that is free of any
    /// other use, which makes the branch's move for it nothing.
    want: BTreeMap<u64, u64>,
    /// What each forward branch left for the block it reaches, by block, until
    /// the scan gets there.
    edges: BTreeMap<Label, Vec<Edge>>,
    /// The leases nothing holds, by file.
    free: [Vec<Lent<'m, B>>; 4],
    pressure: Pressure,
    /// The values in a register, by id.
    held: Held<'m, B>,
    /// The values the instruction being placed reads or defines: the ones
    /// eviction leaves alone.
    pinned: Vec<u64>,
    /// The next value id the allocator mints.
    next: u64,
    /// Where each value is defined: a block, and an index into its records.
    defined: Vec<Option<(usize, usize)>>,
    /// By block, the general registers lent to nothing when the scan arrived:
    /// the record a store placed at the block's entry draws on.
    free_general_at_entry: Vec<u64>,
    /// The definitions the backend can recompute, held back from where they
    /// were selected ([`Self::defer`]) and placed where a read needs them; a
    /// [`Life::remat`] names one by index. One is out while it is being placed.
    deferred: Vec<Option<B::Inst<Selected>>>,
    /// The instructions placed so far, bound, by block.
    records: Vec<Vec<Emitted<'m, B>>>,
    /// The stores of evicted values, bound, by where each goes.
    late: BTreeMap<StorePoint, Vec<Emitted<'m, B>>>,
    /// Where the scan is, for what it says when a function cannot be allocated.
    at: Label,
    block: usize,
    position: usize,
}

impl<'m, B: IsaBackend, M: Prices> Scan<'_, 'm, B, M> {
    /// One selected instruction: its reads in registers, the loops it enters
    /// carrying theirs, its branch arguments passed, itself, and the registers
    /// it is done with returned.
    fn instruction(&mut self, pushed: Pushed<B::Inst<Selected>>) -> Result<(), CompileError> {
        if B::rematerializable(&pushed.inst) {
            let Some(Operand::Reg {
                value,
                access: Access::Write,
            }) = pushed.operands.first()
            else {
                panic!("a repeatable instruction must define its first operand")
            };
            if !matches!(self.lives[value.id as usize].recompute, Recompute::No) {
                self.defer(pushed);
                return Ok(());
            }
        }
        let targets: Vec<&Target> = pushed
            .operands
            .iter()
            .filter_map(|operand| match operand {
                Operand::Target(target) => Some(target),
                Operand::Reg { .. } | Operand::Frame(_) => None,
            })
            .collect();
        let args: Vec<ValueName> = targets
            .iter()
            .flat_map(|target| target.args.iter().copied())
            .collect();
        let reads = || {
            let operands = pushed.operands.iter();
            let reads = operands.filter_map(|operand| match operand {
                Operand::Reg { value, access } if access.reads() => Some(*value),
                Operand::Reg { .. } | Operand::Target(_) | Operand::Frame(_) => None,
            });
            reads.chain(args.iter().copied())
        };
        self.pinned.clear();
        for read in reads() {
            self.pin(read.id);
        }
        if self.prices.ordered(Order::Read) {
            let mut pending: Vec<_> = reads().enumerate().collect();
            pending.sort_by_cached_key(|&(port, read)| {
                self.prices.rank(Order::Read, read.id, port as u64)
            });
            for (_, read) in pending {
                if self.held.get(read.id).is_none() {
                    self.reload_into(read)?;
                }
            }
        } else {
            for read in reads() {
                if self.held.get(read.id).is_none() {
                    self.reload_into(read)?;
                }
            }
        }
        for target in &targets {
            if let Some(l) = self.entered(target) {
                self.enter(l)?;
            }
        }
        for target in &targets {
            self.pass(target, &args)?;
        }
        let forward: Vec<Label> = targets
            .iter()
            .map(|target| target.label)
            .filter(|label| self.blocks_at[label].0 > self.block)
            .collect();
        self.emit(pushed, Origin::Selected)?;
        self.release_dead();
        for target in forward {
            self.leave(target);
        }
        Ok(())
    }

    /// Leave `value` alone while the instruction being placed is, and what
    /// placing its definition again would read: [`Liveness`] counts that read
    /// here, so it is held to this position even when it is not needed.
    fn pin(&mut self, value: u64) {
        self.pinned.push(value);
        if let Recompute::Reads(base) = self.lives[value as usize].recompute {
            self.pin(base.id);
        }
    }

    /// Hold `pushed`, a definition the backend can recompute, until a read
    /// needs its value in a register ([`Self::reload_into`]). One nothing reads
    /// is never placed.
    ///
    /// # Panics
    /// When the instruction does more than define one value first and read
    /// others, or defines flags, which a placement elsewhere could clobber.
    fn defer(&mut self, pushed: Pushed<B::Inst<Selected>>) {
        let [
            Operand::Reg {
                value,
                access: Access::Write,
            },
            reads @ ..,
        ] = &pushed.operands[..]
        else {
            panic!("a rematerializable instruction defines one value, first, and reads others")
        };
        assert!(
            reads.iter().all(|operand| matches!(
                operand,
                Operand::Reg {
                    access: Access::Read,
                    ..
                }
            )),
            "a rematerializable instruction defines one value and otherwise only reads"
        );
        let value = *value;
        assert_ne!(
            value.class,
            ClassId::Flags,
            "{value:?} is rematerializable, and a rematerialization would clobber the flags"
        );
        self.lives[value.id as usize].remat = Some(self.deferred.len());
        self.deferred.push(Some(pushed.inst));
    }

    /// The loop `target` is the way into: a forward branch to its head.
    fn entered(&self, target: &Target) -> Option<usize> {
        let forward = self.blocks_at[&target.label].0 > self.block;
        self.loop_at.get(&target.label).copied().filter(|_| forward)
    }

    /// Whether the scan is inside the region `value` is carried across, so its
    /// register is its own.
    fn kept(&self, value: u64) -> bool {
        let carried = self.lives.get(value as usize).and_then(|l| l.carried_until);
        carried.is_some_and(|latch| self.position <= latch)
    }

    /// Whether `value` is wanted after the instruction being placed: it is
    /// read again, or its loop has not reached its latch.
    fn live_after(&self, value: u64) -> bool {
        let carried = self.lives.get(value as usize).and_then(|l| l.carried_until);
        self.next_read(value).is_some() || carried.is_some_and(|latch| self.position < latch)
    }

    /// Enter loop `l`: its carried values are in registers before its head and
    /// are kept there to its latch. A parameter's register is chosen by the
    /// branch that fills it ([`Self::home`]).
    fn enter(&mut self, l: usize) -> Result<(), CompileError> {
        let latch = self.loops[l].latch;
        for &value in &self.plan[l] {
            self.lives[value as usize].carried_until = Some(latch);
        }
        for value in self.plan[l].clone() {
            let life = &self.lives[value as usize];
            let name = ValueName {
                id: value,
                class: life.class,
            };
            if !self.loops[l].takes(value) && self.held.get(value).is_none() {
                self.reload_into(name)?;
            }
        }
        self.active.push(Active {
            index: l,
            homes: Vec::new(),
            carried: Vec::new(),
        });
        Ok(())
    }

    /// The start of block `label`, in the state every forward branch to it
    /// agrees on ([`Self::arrive`]). A loop's head is entered in one state
    /// however it is reached: the carried values in their registers and
    /// everything else in its slot, which `flush` makes true.
    fn head(&mut self, label: Label) -> Result<(), CompileError> {
        self.arrive(label);
        self.free_general_at_entry[self.block] = general_mask(&self.free[FileId::General as usize]);
        let Some(&l) = self.loop_at.get(&label) else {
            return Ok(());
        };
        self.flush()?;
        let facts = &self.loops[l];
        let active = self.active.last_mut().expect("a head is entered");
        assert_eq!(
            active.index, l,
            "{label:?} is entered from outside its loop"
        );
        for &value in self.plan[l].iter().filter(|&&v| !facts.takes(v)) {
            let lent = self.held.get(value);
            let lent = lent.expect("a value carried across a loop is in a register at its head");
            active.carried.push((value, lent.number()));
        }
        let mut homes: Vec<_> = facts
            .latch_args
            .iter()
            .zip(&facts.params)
            .filter(|(arg, param)| active.homes.contains(&param.id) && !facts.takes(arg.id))
            .enumerate()
            .collect();
        if self.prices.ordered(Order::Home) {
            homes.sort_by_cached_key(|&(port, (arg, param))| {
                self.prices
                    .at(arg.id)
                    .rank(Order::Home, param.id, port as u64)
            });
        }
        for (_, (arg, param)) in homes {
            self.want.entry(arg.id).or_insert(param.id);
        }
        Ok(())
    }

    /// Leave the state as it is for `label`, a block after this one, which
    /// takes it up when the scan gets there.
    fn leave(&mut self, label: Label) {
        let residents: Residents = self
            .held
            .iter()
            .map(|(id, lent)| {
                assert!(
                    (id as usize) < self.lives.len() && lent.file() != FileId::Flags,
                    "value {id} is held at a branch to {label:?}, and no flags value, and no value the allocator made, is live at a label"
                );
                (id, (lent.file(), lent.number()))
            })
            .collect();
        let from = self.position;
        self.edges
            .entry(label)
            .or_default()
            .push(Edge { from, residents });
    }

    /// Enter the block at `label` in the state every forward branch to it
    /// leaves agreeing: a value is in a register when it is in the same one
    /// on every path that defines it, and nothing else is. A value some path
    /// has evicted is read from its slot after the join, and a register a path
    /// filled with a reload that the others did not make is free again: a
    /// reload made inside an arm dies at the arm's end.
    ///
    /// # Panics
    /// When a branch to the block was never scanned, or a value that would
    /// be dropped is in no slot, or a carried value is not in a register on
    /// every path, or the block is a loop's exit and anything but the latch
    /// reaches it.
    fn arrive(&mut self, label: Label) {
        if self.block == 0 {
            return;
        }
        let edges = self
            .edges
            .remove(&label)
            .unwrap_or_else(|| panic!("{label:?} is reached by no branch the scan has seen"));
        // A loop-defined value is stored once at the exit ([`Self::store_point`]),
        // which is sound while the latch is the only way there.
        for l in self.loops.iter().filter(|l| l.exit == self.block) {
            assert!(
                matches!(edges[..], [Edge { from, .. }] if from == l.latch),
                "{label:?} is the exit of the loop latched at {}, and is reached from {:?}: a loop's exit has one predecessor, its latch",
                l.latch,
                edges.iter().map(|e| e.from).collect::<Vec<_>>()
            );
        }
        // The block after the branch, entered by it alone, is in its state.
        if let [Edge { from, .. }] = edges[..]
            && from + 1 == self.position
        {
            return;
        }
        let start = self.position;
        let mut ids: Vec<u64> = edges
            .iter()
            .flat_map(|e| e.residents.iter().map(|&(id, _)| id))
            .collect();
        ids.sort_unstable();
        ids.dedup();
        let mut agreed = Residents::new();
        for id in ids {
            let life = &self.lives[id as usize];
            let carried = life.carried_until.is_some_and(|latch| start <= latch);
            if !carried && !self.read_from(id, start) {
                continue;
            }
            let mut register = None;
            let mut kept = true;
            for edge in &edges {
                let at = edge.residents.binary_search_by_key(&id, |&(held, _)| held);
                match (at.ok().map(|i| edge.residents[i].1), register) {
                    (Some(at), None) => register = Some(at),
                    (Some(at), Some(first)) => kept &= at == first,
                    // On a path the definition comes after, the value does not
                    // exist, and takes its register from the paths where it
                    // does. On any other it was evicted, or placed again there.
                    (None, _) => {
                        kept &= life.def > edge.from && life.remat.is_none();
                    }
                }
            }
            let register = register.expect("a candidate is in a register on some path");
            match kept {
                true => {
                    agreed.push((id, register));
                }
                false => {
                    assert!(
                        !carried && (life.stored || life.remat.is_some()),
                        "value {id} is not in the same register on every path to {label:?}, and is in no slot"
                    );
                }
            }
        }
        self.restore(&agreed);
    }

    /// Whether `value` is read at `position` or after.
    fn read_from(&self, value: u64, position: usize) -> bool {
        let own = &self.reads[self.lives[value as usize].reads.clone()];
        own.partition_point(|&p| p < position) < own.len()
    }

    /// Put the leases where `residents` says: each value in its register,
    /// every other register free.
    fn restore(&mut self, residents: &Residents) {
        let held = self.held.0.drain(..).map(|(_, lent)| lent);
        let free = self.free.iter_mut().flat_map(|bank| bank.drain(..));
        let mut leases: Vec<Lent<'m, B>> = held.chain(free).collect();
        for &(id, (file, number)) in residents {
            let at = leases
                .iter()
                .position(|lent| lent.file() == file && lent.number() == number);
            let at = at.unwrap_or_else(|| panic!("value {id} is in a register no lease has"));
            let lent = leases.swap_remove(at);
            self.held.insert(id, lent);
        }
        for lent in leases {
            self.free[lent.file() as usize].push(lent);
        }
        for file in [
            FileId::Vector,
            FileId::General,
            FileId::Opmask,
            FileId::Flags,
        ] {
            self.pressure.observe(file, self.free[file as usize].len());
        }
    }

    /// Pass `target`'s arguments to its parameters. A parameter the loop
    /// carries is in a register: the entering branch gives it one
    /// ([`Self::home`]), and a backward branch moves its argument there. Any
    /// other is stored to its slot. Every argument is in a register before the
    /// first one is passed, so the moves are a parallel move however they
    /// overlap.
    fn pass(&mut self, target: &Target, args: &[ValueName]) -> Result<(), CompileError> {
        let params = self.blocks_at[&target.label].1.clone();
        let back = self.blocks_at[&target.label].0 <= self.block;
        let carrying = self.loop_at.get(&target.label).copied();
        let mut moves = Vec::new();
        assert_eq!(
            target.args.len(),
            params.len(),
            "loop argument count mismatch"
        );
        let mut ports: Vec<_> = (0..params.len()).collect();
        if self.prices.ordered(Order::Parameter) {
            ports.sort_by_cached_key(|&port| {
                self.prices.at(target.args[port].id).rank(
                    Order::Parameter,
                    params[port].id,
                    port as u64,
                )
            });
        }
        for port in ports {
            let arg = target.args[port];
            let param = &params[port];
            if arg.id == param.id || !self.lives[param.id as usize].read {
                continue;
            }
            let l = carrying.expect("only a loop's head takes parameters");
            let carried = self.plan[l].contains(&param.id);
            match (carried, back) {
                (true, false) => {
                    let lent = self.home(arg, args)?;
                    let active = self.active.last_mut().expect("a loop is being entered");
                    active.homes.push(param.id);
                    self.held.insert(param.id, lent);
                }
                (true, true) => moves.push((arg, *param)),
                (false, _) => {
                    let slot = self.slot(*param)?;
                    self.lives[param.id as usize].stored = true;
                    for pushed in self.spill_of(arg, slot) {
                        self.emit(pushed, Origin::Spill)?;
                    }
                }
            }
        }
        if let Some(l) = carrying.filter(|_| back) {
            self.latch(l, &moves);
        }
        Ok(())
    }

    /// A live or shared argument requires a copy. Otherwise the argument's
    /// register competes with any free register that could hold a copy.
    fn home(&mut self, arg: ValueName, args: &[ValueName]) -> Result<Lent<'m, B>, CompileError> {
        let once = args.iter().filter(|other| other.id == arg.id).count() == 1;
        if !once || self.live_after(arg.id) {
            return self.copy_of(arg);
        }
        let source = self.held.get(arg.id).expect("an argument is held");
        let file = source.file();
        let keep = self.destination(arg.id, source, Seat::Home);
        let copy = self.free[file as usize]
            .iter()
            .map(|lent| self.destination(arg.id, lent, Seat::Copy))
            .min();
        if copy.is_some_and(|cost| cost < keep) {
            let home = self.copy_of(arg)?;
            let old = self
                .held
                .remove(arg.id)
                .expect("the copied argument was pinned");
            self.free[file as usize].push(old);
            return Ok(home);
        }
        Ok(self.held.remove(arg.id).expect("an argument is held"))
    }

    /// The backward branch of loop `l`: move each carried parameter's argument
    /// into the parameter's register, and leave the loop.
    ///
    /// # Panics
    /// When a carried value is not in the register it had at the head, a
    /// parameter is read past the latch, or the moves form a register cycle.
    fn latch(&mut self, l: usize, moves: &[(ValueName, ValueName)]) {
        let active = self.active.pop().expect("a latch is inside its loop");
        assert_eq!(active.index, l, "{:?} closes a loop it is not in", self.at);
        for &(value, number) in &active.carried {
            let at = self.held.get(value).map(|lent| lent.number());
            assert_eq!(
                at,
                Some(number),
                "value {value} is carried across the loop headed {:?}, and is not in its register at the latch",
                self.loops[l].head
            );
        }
        for param in &self.loops[l].params {
            assert!(
                self.next_read(param.id).is_none(),
                "{param:?} is read after the latch of its loop, where the next trip's value has replaced it"
            );
        }
        let mut pending = Vec::new();
        for &(arg, param) in moves {
            assert!(
                active.homes.contains(&param.id),
                "a carried parameter has a home"
            );
            // The parameter's register is its own to the latch, so the move is
            // into its lease. A parameter holding none gave its register to the
            // argument when that was defined ([`Self::write_plain`]), and its
            // move is nothing.
            if self.held.get(param.id).is_some() {
                pending.push(Move { arg, param });
            }
        }
        self.sequence(pending);
        self.want.retain(|_, param| !active.homes.contains(param));
        let carried = active.carried.iter().map(|&(value, _)| value);
        self.pinned
            .extend(carried.chain(active.homes.iter().copied()));
    }

    /// Emit `pending`, a parallel move, in an order no move overwrites what
    /// another reads.
    ///
    /// # Panics
    /// When the moves form a register cycle: no selected function passes one
    /// loop parameter to another, so breaking one through a fresh value lands
    /// with its first producer.
    fn sequence(&mut self, mut pending: Vec<Move>) {
        while !pending.is_empty() {
            // A move may go when no other reads the register it writes: every
            // value is in a lease of its own, so that is the parameter itself
            // being passed on.
            let free = pending
                .iter()
                .enumerate()
                .filter(|(_, m)| !pending.iter().any(|other| other.arg.id == m.param.id))
                .min_by_key(|&(port, m)| {
                    self.prices
                        .at(m.arg.id)
                        .rank(Order::Move, m.param.id, port as u64)
                })
                .map(|(port, _)| port);
            let free = free.unwrap_or_else(|| {
                panic!(
                    "{:?}: a backward branch's moves form a register cycle; no selected function passes a loop parameter to another",
                    self.at
                )
            });
            let m = pending.remove(free);
            self.move_register(&m);
        }
    }

    /// Copy `m.arg` into the lease of `m.param`, which nothing reads again.
    fn move_register(&mut self, m: &Move) {
        let mut insts = Vec::new();
        let mut spiller = Spiller::<B>::new(&mut self.next, &mut insts);
        let copy = B::copy(&mut spiller, m.arg);
        for pushed in insts {
            let inst = self.bind(&pushed.inst, &[(copy.id, m.param.id)]);
            self.records[self.block].push(Emitted {
                inst,
                origin: Origin::Copy,
            });
        }
    }

    /// Make `value` resident: define it again if it is rematerializable, and
    /// otherwise reload it from its slot, into the register the instruction
    /// will read it from. It stays there until something needs the register.
    fn reload_into(&mut self, value: ValueName) -> Result<(), CompileError> {
        assert_ne!(
            value.class,
            ClassId::Flags,
            "{value:?} is read at instruction {} of {:?}, which does not hold the flags",
            self.position,
            self.at
        );
        let life = &self.lives[value.id as usize];
        if let Some(at) = life.remat {
            let recompute = life.recompute;
            let mut operands = alloc::vec![Operand::Reg {
                value,
                access: Access::Write,
            }];
            if let Recompute::Reads(base) = recompute {
                // The definition reads, so what it reads is placed first, and
                // kept while it is.
                self.pin(base.id);
                if self.held.get(base.id).is_none() {
                    self.reload_into(base)?;
                }
                operands.push(Operand::Reg {
                    value: base,
                    access: Access::Read,
                });
            }
            let inst = self.deferred[at]
                .take()
                .expect("a definition is placed again one read at a time");
            let placed = self.place(&inst, &operands, Origin::Remat);
            self.deferred[at] = Some(inst);
            return placed;
        }
        let life = &self.lives[value.id as usize];
        let slot = life
            .slot
            .filter(|_| life.stored)
            .unwrap_or_else(|| panic!("{value:?} is read while in no register and in no slot"));
        let mut insts = Vec::new();
        let mut spiller = Spiller::<B>::new(&mut self.next, &mut insts);
        let slot = self.frame.slot(slot);
        let fresh = B::reload(&mut spiller, value.class, slot);
        for pushed in insts {
            self.emit(pushed, Origin::Reload)?;
        }
        let lent = self.held.remove(fresh.id).expect("a reload is held");
        self.held.insert(value.id, lent);
        Ok(())
    }

    /// The instructions that store `value`, which is in a register, to `slot`.
    fn spill_of(&mut self, value: ValueName, slot: SlotName) -> Vec<Pushed<B::Inst<Selected>>> {
        let mut insts = Vec::new();
        let mut spiller = Spiller::<B>::new(&mut self.next, &mut insts);
        let slot = self.frame.slot(slot);
        B::spill(&mut spiller, value, slot);
        insts
    }

    /// `value`'s slot, leasing a vector value's now.
    fn slot(&mut self, value: ValueName) -> Result<SlotName, CompileError> {
        let life = &mut self.lives[value.id as usize];
        if let Some(slot) = life.slot {
            return Ok(slot);
        }
        assert_eq!(
            life.class,
            ClassId::Vector,
            "{value:?} is stored, and the narrow region was laid out for the values that are read"
        );
        assert!(
            (life.from..=life.last).contains(&self.position),
            "{value:?} is stored at {}, outside its span {}..={}",
            self.position,
            life.from,
            life.last
        );
        let slot =
            self.frame
                .lease_vector(value.id, life.from..=life.last, self.prices.at(value.id))?;
        life.slot = Some(slot);
        Ok(slot)
    }

    /// Where `value`'s store goes: right after its definition, or, when it is
    /// defined in a loop that is over by now, at the loop's exit, where it
    /// runs once and not every trip. Either dominates every read the slot is
    /// for, and the value has stayed in its register since the definition.
    fn store_point(
        &self,
        value: u64,
        insts: &[Pushed<B::Inst<Selected>>],
    ) -> Result<StorePoint, CompileError> {
        let needs_address = insts.iter().flat_map(|p| &p.operands).any(
            |op| matches!(op, Operand::Reg { value: v, .. } if v.id as usize >= self.lives.len()),
        );
        let life = &self.lives[value as usize];
        let exits = self
            .loops
            .iter()
            .filter(|l| (l.head..=l.latch).contains(&life.def) && l.latch < self.position)
            .map(|l| StorePoint::Entry(l.exit));
        let definition = self.defined[value as usize].map(|(b, i)| StorePoint::After(b, i));
        exits
            .chain(definition)
            .filter(|point| {
                !needs_address
                    || match point {
                        StorePoint::After(..) => life.free_general != 0,
                        StorePoint::Entry(block) => self.free_general_at_entry[*block] != 0,
                    }
            })
            .enumerate()
            .min_by_key(|&(index, _)| self.prices.rank(Order::Store, value, index as u64))
            .map(|(_, at)| at)
            .ok_or(CompileError::BudgetExceeded(
                "no dominating spill location with a free address register",
            ))
    }

    /// Store `value`, which is in its defining register, right after its
    /// definition, unless that is done, or it can be defined again instead.
    fn store_at_definition(&mut self, value: u64) -> Result<(), CompileError> {
        let life = &self.lives[value as usize];
        if life.stored || life.remat.is_some() {
            return Ok(());
        }
        let name = ValueName {
            id: value,
            class: life.class,
        };
        let slot = self.slot(name)?;
        self.lives[value as usize].stored = true;
        let insts = self.spill_of(name, slot);
        let at = self.store_point(value, &insts)?;
        // The point the store follows is behind the scan, where no lease can be
        // taken. The store reads `value` from the register it has held since
        // its definition, and the address of a slot too deep for it to encode
        // from a general register the allocator's record of that point says
        // was lent to nothing: the pool's one past-tense lease, which the
        // address value holds for the binding alone.
        let mut address = None;
        for operand in insts.iter().flat_map(|pushed| &pushed.operands) {
            match operand {
                Operand::Reg { value: read, .. } if read.id == value => {}
                Operand::Reg {
                    value: pointer,
                    access,
                } if pointer.id as usize >= self.lives.len() => {
                    assert_eq!(
                        pointer.class,
                        ClassId::Pointer,
                        "{pointer:?} is not a slot's address"
                    );
                    if !access.reads() {
                        let number = self.general_free_at(value, at)?;
                        self.pressure
                            .late_address(self.general_mask_at(value, at), number);
                        self.held.insert(pointer.id, self.pool.past(number));
                        assert!(
                            address.replace(pointer.id).is_none(),
                            "a slot's address is one value"
                        );
                    }
                }
                Operand::Reg { value: read, .. } => panic!(
                    "the store of {value} after its definition reads {read:?}, a register at a point the scan has left"
                ),
                Operand::Target(_) | Operand::Frame(_) => {}
            }
        }
        for pushed in &insts {
            let inst = self.bind(&pushed.inst, &[]);
            self.late.entry(at).or_default().push(Emitted {
                inst,
                origin: Origin::Spill,
            });
        }
        if let Some(address) = address {
            assert!(
                self.held.remove(address).is_some(),
                "the address value held the past-tense lease for the binding"
            );
        }
        Ok(())
    }

    fn general_mask_at(&self, value: u64, at: StorePoint) -> u64 {
        match at {
            StorePoint::After(..) => self.lives[value as usize].free_general,
            StorePoint::Entry(block) => self.free_general_at_entry[block],
        }
    }

    /// A general register lent to nothing at `at`, where `value`'s store goes,
    /// from the allocator's record of that point ([`Life::free_general`],
    /// [`Self::free_general_at_entry`]). Rank those as [`Self::acquire`] would.
    ///
    /// # Errors
    /// [`CompileError::BudgetExceeded`] when every general register was lent
    /// there.
    fn general_free_at(&self, value: u64, at: StorePoint) -> Result<u8, CompileError> {
        let free = self.general_mask_at(value, at);
        let callee_saved = self.pool.callee_saved();
        self.pool.file
            .members(FileId::General)
            .iter()
            .copied()
            .filter(|&number| free & 1 << number != 0)
            .min_by_key(|&number| {
                let extended = !B::FILE.members(FileId::General).contains(&number);
                let [reuse, register] = self.prices.at(value).destination(
                    value,
                    policy::Destination {
                        number,
                        seat: Seat::Free,
                        extended,
                    },
                );
                let tier = callee_saved.tier(FileId::General, number);
                (reuse, tier, register, number)
            })
            .ok_or(CompileError::BudgetExceeded(
                "a vector slot past the reach of one store, defined where every general register was lent",
            ))
    }

    /// Drop every value from its register but the carried ones, storing the
    /// ones not yet stored: what a loop head expects of the state it is
    /// entered in.
    fn flush(&mut self) -> Result<(), CompileError> {
        let mut dropped: Vec<u64> = self
            .held
            .iter()
            .map(|(id, _)| id)
            .filter(|&id| !self.kept(id))
            .collect();
        if self.prices.ordered(Order::Flush) {
            dropped.sort_by_cached_key(|&id| self.prices.rank(Order::Flush, id, id));
        }
        for id in dropped {
            self.store_at_definition(id)?;
            let lent = self.held.remove(id).expect("the key was just read");
            self.free[lent.file() as usize].push(lent);
        }
        Ok(())
    }

    /// The first position after this one that reads `value`.
    fn next_read(&self, value: u64) -> Option<usize> {
        let own = &self.reads[self.lives.get(value as usize)?.reads.clone()];
        own.get(own.partition_point(|&p| p <= self.position))
            .copied()
    }

    /// Whether `value` is read after the instruction being placed, by the
    /// code below it or by the next trip of a loop it is live across: a loop
    /// inside the value's own, which the value outlives.
    fn read_again(&self, value: u64) -> bool {
        let life = &self.lives[value as usize];
        let own = &self.reads[life.reads.clone()];
        let around = |l: &LoopFacts| {
            life.def < l.head
                && (l.head..=l.latch).contains(&self.position)
                && own.iter().any(|p| (l.head..=l.latch).contains(p))
        };
        self.next_read(value).is_some() || self.loops.iter().any(around)
    }

    /// Rank only leases the scan can transfer to the new value.
    ///
    /// At equal reuse priority, volatile registers always precede registers
    /// that require lazy callee-save preservation so kernels that fit in the
    /// volatile bank pay zero save/restore overhead.
    #[inline]
    fn destination(
        &self,
        value: u64,
        lent: &Lent<'m, B>,
        seat: Seat,
    ) -> (u128, super::resource::RegisterTier, u128, u8) {
        let number = lent.number();
        let [reuse, register] = self.prices.at(value).destination(
            value,
            policy::Destination {
                number,
                seat,
                extended: lent.extended(),
            },
        );
        (reuse, lent.tier(), register, number)
    }

    fn acquire(&mut self, value: ValueName) -> Result<Lent<'m, B>, CompileError> {
        let file = value.class.file();
        if self.free[file as usize].is_empty() {
            self.evict(file)?;
        }
        let best = self.free[file as usize]
            .iter()
            .enumerate()
            .min_by_key(|(_, lent)| self.destination(value.id, lent, Seat::Free))
            .map(|(i, _)| i)
            .expect("eviction frees a register or panics");
        Ok(self.free[file as usize].swap_remove(best))
    }

    /// Pinned, temporary and carried registers cannot fund a copy or a write.
    fn evictable(&self, file: FileId) -> impl Iterator<Item = u64> + '_ {
        self.held.iter().filter_map(move |(id, lent)| {
            (lent.file() == file
                && file != FileId::Flags
                && (id as usize) < self.lives.len()
                && !self.pinned.contains(&id)
                && !self.kept(id))
            .then_some(id)
        })
    }

    /// Free a register of `file`: the one whose value costs the least to give
    /// up, which is stored first if the slot does not hold it.
    ///
    /// # Panics
    /// When every register of the file holds a value the instruction needs, or
    /// the file is the flags, which cannot be stored.
    fn evict(&mut self, file: FileId) -> Result<(), CompileError> {
        let rank = |id: u64| {
            let life = &self.lives[id as usize];
            // A value defined again where it is read has no slot and never
            // will, so it is neither stored nor waiting to be.
            let (stored, unstored) = match life.remat {
                Some(_) => (false, false),
                None => (life.stored, !life.stored),
            };
            let nearness = self
                .next_read(id)
                .map_or(0, |next| u64::MAX - (next - self.position) as u64);
            let given_up = Eviction {
                stored,
                unstored,
                rematerialize: life.remat.is_some(),
                pool: life.remat.is_some() && matches!(life.reread, Reread::Pool),
                nearness,
            };
            // The definition is immutable across spills. The live inputs
            // above still change at every decision.
            (
                self.prices.for_site("eviction", id).eviction(id, given_up),
                id,
            )
        };
        let victim = self.evictable(file).map(rank).min();
        let Some((_, victim)) = victim else {
            if self
                .held
                .iter()
                .any(|(id, lent)| lent.file() == file && self.kept(id))
            {
                return Err(CompileError::BudgetExceeded(
                    "loop carries leave no evictable register for this placement",
                ));
            }
            panic!(
                "instruction {} of {:?} holds more {file:?} registers than the file has",
                self.position, self.at
            )
        };
        self.store_at_definition(victim)?;
        let lent = self.held.remove(victim).expect("the victim is held");
        self.free[file as usize].push(lent);
        Ok(())
    }

    /// Place `pushed`, whose reads are in registers. A write takes a free
    /// lease, or one an eviction frees; a plain write may take the lease of a
    /// read that is dead after a selected instruction; a tied write takes its
    /// read's, after a copy if the read is read again.
    fn emit(
        &mut self,
        pushed: Pushed<B::Inst<Selected>>,
        origin: Origin,
    ) -> Result<(), CompileError> {
        if origin != Origin::Selected
            && let Some(graph) = &mut self.prices.graph
        {
            graph.record::<B>(&pushed);
        }
        self.place(&pushed.inst, &pushed.operands, origin)
    }

    /// Place instruction `inst`, whose operands are `operands`, as
    /// [`Self::emit`] does, and bind it: its reads in the state it reads them
    /// in, its writes in the state it leaves.
    fn place(
        &mut self,
        inst: &B::Inst<Selected>,
        operands: &[Operand],
        origin: Origin,
    ) -> Result<(), CompileError> {
        let retied = (origin == Origin::Selected)
            .then(|| self.try_retie(inst, operands))
            .flatten();
        let (inst, operands) = match &retied {
            Some((inst, operands)) => (inst, operands.as_slice()),
            None => (inst, operands),
        };
        // Values bound through another's lease: a read whose register a write
        // of this instruction takes.
        let mut via: Vec<(u64, u64)> = Vec::new();
        for operand in operands {
            let Operand::Reg {
                value,
                access: Access::Tied { read },
            } = operand
            else {
                continue;
            };
            let Operand::Reg { value: tied, .. } = operands[*read] else {
                unreachable!("a tie names a register operand")
            };
            // A tied update such as STR Q, [cursor], #16 already writes
            // exactly the next value of its own carried parameter.
            let update = self.want.get(&value.id) == Some(&tied.id) && !self.read_again(tied.id);
            if update {
                self.lives[value.id as usize].carried_until =
                    self.lives[tied.id as usize].carried_until;
            }
            let lent = match !update && self.live_after(tied.id) {
                false => {
                    via.push((tied.id, value.id));
                    self.held.remove(tied.id).expect("a tied read is held")
                }
                true => self.copy_of(tied)?,
            };
            self.pinned.push(value.id);
            self.held.insert(value.id, lent);
        }
        for operand in operands {
            if let Operand::Reg {
                value,
                access: Access::Early,
            } = operand
            {
                self.write(*value)?;
            }
        }
        // The reads nothing reads again (a value the allocator made is read
        // once, by the instruction after the one that defines it) keep their
        // leases until the instruction is bound: a plain write may take one
        // ([`Self::write_plain`]), and the rest are returned after.
        let mut dying: Vec<u64> = Vec::new();
        for operand in operands {
            let Operand::Reg {
                value,
                access: Access::Read,
            } = operand
            else {
                continue;
            };
            let minted = value.id as usize >= self.lives.len();
            let dies = (origin == Origin::Selected || minted) && !self.live_after(value.id);
            if dies && self.held.get(value.id).is_some() && !dying.contains(&value.id) {
                dying.push(value.id);
            }
        }
        for operand in operands {
            if let Operand::Reg {
                value,
                access: Access::Write,
            } = operand
            {
                self.write_plain(*value, &mut dying, &mut via)?;
            }
        }
        let mut binder = self.binder(&via);
        let mut bound = B::walk(inst, &mut binder);
        // Binding may give a dying input's location to the result. Only
        // values that preceded this call AND survive it need protection.
        if let Some(mask) = B::call_live(&mut bound) {
            let mut live = [0u64; 4];
            for (id, lease) in self.held.iter() {
                if !self.live_after(id)
                    || operands.iter().any(|op| {
                        matches!(op,
                            Operand::Reg{value,access} if value.id == id && !access.reads()
                        )
                    })
                {
                    continue;
                }
                live[lease.file() as usize] |= 1u64 << lease.number();
            }
            assert!(mask.replace(live).is_none(), "call bound twice");
        }
        assert!(
            (self.block, self.records[self.block].len()) != (0, 0) || binder.framed,
            "the entry block's first instruction does not make the frame, so the ABI registers have nowhere to be stored"
        );
        for id in dying {
            let lent = self.held.remove(id);
            let lent = lent.expect("a dying read is held until its instruction is bound");
            self.free[lent.file() as usize].push(lent);
        }
        if origin == Origin::Selected {
            let at = (self.block, self.records[self.block].len());
            let free_general = general_mask(&self.free[FileId::General as usize]);
            for operand in operands {
                let Operand::Reg { value, access } = operand else {
                    continue;
                };
                if !access.reads() {
                    self.defined[value.id as usize] = Some(at);
                    self.lives[value.id as usize].free_general = free_general;
                }
            }
        }
        self.records[self.block].push(Emitted {
            inst: bound,
            origin,
        });
        Ok(())
    }

    /// Compare the selected tie with equivalent destructive encodings the
    /// backend offers. A still-live input requires a register for a copy.
    fn try_retie(
        &self,
        inst: &B::Inst<Selected>,
        operands: &[Operand],
    ) -> Option<(B::Inst<Selected>, Vec<Operand>)> {
        for operand in operands {
            let Operand::Reg {
                value,
                access: Access::Tied { read },
            } = operand
            else {
                continue;
            };
            let Operand::Reg { value: tied, .. } = operands[*read] else {
                unreachable!("a tie names a register operand")
            };
            let update = self.want.get(&value.id) == Some(&tied.id) && !self.read_again(tied.id);
            let copy = !update && self.live_after(tied.id);
            let file = tied.class.file();
            let can_copy =
                || !self.free[file as usize].is_empty() || self.evictable(file).next().is_some();
            // Compare every legal destructive encoding in the same context.
            let prices = self.prices.for_site("retie", value.id);
            let mut best = (!copy || can_copy()).then(|| {
                prices.retie(
                    value.id,
                    policy::Tie {
                        port: *read,
                        changed: false,
                        copy,
                        update,
                    },
                )
            });
            let mut selected = None;
            for (alt_read, alt_op) in operands.iter().enumerate() {
                let Operand::Reg {
                    value: alt_val,
                    access: Access::Read,
                } = alt_op
                else {
                    continue;
                };
                if alt_read == *read
                    || alt_val.id == tied.id
                    || alt_val.class.file() != tied.class.file()
                {
                    continue;
                }
                let already_tied = operands.iter().any(|op| {
                    matches!(
                        op,
                        Operand::Reg {
                            access: Access::Tied { read: r },
                            ..
                        } if matches!(operands[*r], Operand::Reg { value: v, .. } if v.id == alt_val.id)
                    )
                });
                if already_tied {
                    continue;
                }
                let alt_update =
                    self.want.get(&value.id) == Some(&alt_val.id) && !self.read_again(alt_val.id);
                let Some(new_inst) = B::retie_to_read(inst, operands, alt_read) else {
                    continue;
                };
                let alt_copy = !alt_update && self.live_after(alt_val.id);
                if alt_copy && !can_copy() {
                    continue;
                }
                let price = prices.retie(
                    value.id,
                    policy::Tie {
                        port: alt_read,
                        changed: true,
                        copy: alt_copy,
                        update: alt_update,
                    },
                );
                if best.is_none_or(|cost| price < cost) {
                    best = Some(price);
                    selected = Some((new_inst, *alt_val));
                }
            }
            if let Some((new_inst, alt_val)) = selected {
                return Some(self.verify_retie(new_inst, *value, alt_val));
            }
        }
        None
    }

    /// Recompute the operands of a re-tied instruction and assert that the
    /// tied write now overwrites the requested input or its copy.
    fn verify_retie(
        &self,
        new_inst: B::Inst<Selected>,
        expected_write: ValueName,
        expected_read: ValueName,
    ) -> (B::Inst<Selected>, Vec<Operand>) {
        let new_operands = inst_operands::<B>(&new_inst);
        assert!(
            new_operands.iter().any(|op| {
                let Operand::Reg {
                    value: new_val,
                    access: Access::Tied { read: new_read },
                } = op
                else {
                    return false;
                };
                let Operand::Reg {
                    value: new_tied, ..
                } = new_operands[*new_read]
                else {
                    return false;
                };
                new_val.id == expected_write.id && new_tied.id == expected_read.id
            }),
            "retie_to_read did not tie {expected_write:?} to read {expected_read:?}"
        );
        (new_inst, new_operands)
    }

    /// `inst`, bound: each operand's token comes from the lease its value
    /// holds, or, for a value in `via`, from the lease of the value named for
    /// it ([`Binder`]).
    fn bind(&self, inst: &B::Inst<Selected>, via: &[(u64, u64)]) -> B::Inst<Bound<'m, B>> {
        B::walk(inst, &mut self.binder(via))
    }

    fn binder<'a>(&'a self, via: &'a [(u64, u64)]) -> Binder<'a, 'm, B> {
        Binder {
            held: &self.held,
            via,
            frame: &*self.frame,
            frame_bytes: self.frame_bytes,
            framed: false,
        }
    }

    /// Define `value` in a free lease, or one an eviction frees.
    fn write(&mut self, value: ValueName) -> Result<(), CompileError> {
        let lent = self.acquire(value)?;
        self.pressure
            .observe(lent.file(), self.free[lent.file() as usize].len());
        self.pinned.push(value.id);
        self.held.insert(value.id, lent);
        Ok(())
    }

    /// A plain write can also reuse a dying read or the dead parameter
    /// whose next value it defines. Neither is available to an early write.
    fn write_plain(
        &mut self,
        value: ValueName,
        dying: &mut Vec<u64>,
        via: &mut Vec<(u64, u64)>,
    ) -> Result<(), CompileError> {
        enum Place {
            Home(u64),
            Dying(usize, u64),
            Free(usize),
        }
        let file = value.class.file();
        let home = self
            .want
            .get(&value.id)
            .copied()
            .filter(|&param| !self.read_again(param))
            .and_then(|param| {
                self.held.get(param).map(|lent| {
                    (
                        self.destination(value.id, lent, Seat::Home),
                        Place::Home(param),
                    )
                })
            });
        let dead = dying.iter().enumerate().filter_map(|(at, &id)| {
            let lent = self.held.get(id)?;
            (lent.file() == file).then(|| {
                (
                    self.destination(value.id, lent, Seat::Dying),
                    Place::Dying(at, id),
                )
            })
        });
        let free = self.free[file as usize]
            .iter()
            .enumerate()
            .map(|(at, lent)| {
                (
                    self.destination(value.id, lent, Seat::Free),
                    Place::Free(at),
                )
            });
        let best = home
            .into_iter()
            .chain(dead)
            .chain(free)
            .min_by_key(|(cost, _)| *cost);
        let lent = match best.map(|(_, place)| place) {
            Some(Place::Home(param)) => {
                self.lives[value.id as usize].carried_until =
                    self.lives[param as usize].carried_until;
                via.push((param, value.id));
                self.pinned.push(value.id);
                let lent = self.held.remove(param).expect("the selected home is held");
                self.held.insert(value.id, lent);
                return Ok(());
            }
            Some(Place::Dying(at, id)) => {
                dying.swap_remove(at);
                via.push((id, value.id));
                self.held.remove(id).expect("a dying read is held")
            }
            Some(Place::Free(at)) => self.free[file as usize].swap_remove(at),
            None => self.acquire(value)?,
        };
        self.pressure.observe(file, self.free[file as usize].len());
        self.pinned.push(value.id);
        self.held.insert(value.id, lent);
        Ok(())
    }

    /// A copy of `value` in a fresh register: the lease it holds.
    fn copy_of(&mut self, value: ValueName) -> Result<Lent<'m, B>, CompileError> {
        let mut insts = Vec::new();
        let mut spiller = Spiller::<B>::new(&mut self.next, &mut insts);
        let copy = B::copy(&mut spiller, value);
        for pushed in insts {
            self.emit(pushed, Origin::Copy)?;
        }
        Ok(self.held.remove(copy.id).expect("a copy is held"))
    }

    /// Return the leases of the values that nothing reads again. Only a value
    /// the instruction read or defined can have just become one: the pinned.
    fn release_dead(&mut self) {
        for &id in &self.pinned {
            if self.live_after(id) {
                continue;
            }
            if let Some(lent) = self.held.remove(id) {
                self.free[lent.file() as usize].push(lent);
            }
        }
        debug_assert!(
            self.held.iter().all(|(id, _)| self.live_after(id)),
            "a value nothing reads again is held past the instruction that last touched it"
        );
    }
}

/// How the scan binds an instruction as it places it: each operand becomes a
/// token borrowed from the lease its value holds, the information the scan has
/// in hand at that point.
struct Binder<'a, 'm, B: IsaBackend> {
    held: &'a Held<'m, B>,
    /// Values bound through another value's lease: a read whose register a
    /// write of the same instruction took, and a latch move's copy, which
    /// writes the parameter's.
    via: &'a [(u64, u64)],
    frame: &'a Frame,
    frame_bytes: &'m FrameBytes,
    /// Whether the instruction asked for the frame's size.
    framed: bool,
}

impl<'a, 'm, B: IsaBackend> Binder<'a, 'm, B> {
    /// The lease value `id` is bound through.
    fn lent(&self, id: u64) -> &'a Lent<'m, B> {
        let through = || {
            self.via
                .iter()
                .find(|&&(value, _)| value == id)
                .map(|&(_, w)| w)
        };
        self.held
            .get(id)
            .or_else(|| self.held.get(through()?))
            .unwrap_or_else(|| panic!("value {id} is in no register"))
    }
}

impl<'m, B: IsaBackend> Rebind<Bound<'m, B>> for Binder<'_, 'm, B> {
    fn read<C: Class>(&mut self, v: Value<C>) -> In<'m, B, C> {
        C::File::lease(self.lent(v.id)).read()
    }
    fn write<C: Class>(&mut self, d: &build::Def<C>) -> Out<'m, B, C> {
        C::File::lease(self.lent(d.value().id)).write()
    }
    fn early<C: Class>(&mut self, d: &build::Early<C>) -> Out<'m, B, C> {
        C::File::lease(self.lent(d.value().id)).write()
    }
    fn tie<C: Class>(&mut self, t: &build::Tie<C>) -> InOut<'m, B, C> {
        C::File::lease(self.lent(t.write().id)).tie()
    }
    fn slot(&mut self, s: SlotName) -> FrameSlot {
        self.frame.slot(s)
    }
    fn target(&mut self, t: &Target) -> Label {
        t.label
    }
    fn frame_size(&mut self) -> &'m FrameBytes {
        self.framed = true;
        self.frame_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::egraph::decision::SearchModel;

    fn life(class: ClassId, def: usize, reads: Range<usize>, reread: Reread) -> Life {
        Life {
            class,
            def,
            from: def,
            last: def,
            read: !reads.is_empty(),
            reads,
            hoisted: false,
            slot: None,
            stored: false,
            carried_until: None,
            remat: None,
            recompute: Recompute::No,
            reread,
            free_general: 0,
        }
    }

    fn loop_facts(
        head: usize,
        latch: usize,
        trips: u64,
        parent: Option<usize>,
        params: Vec<ValueName>,
    ) -> LoopFacts {
        LoopFacts {
            head,
            latch,
            exit: 0,
            trips,
            parent,
            params,
            latch_args: Vec::new(),
        }
    }

    fn plan_carries(
        live: &Liveness,
        reads: &[usize],
        budget: Budget,
        prices: &impl Prices,
    ) -> Vec<Vec<u64>> {
        super::plan_carries(
            live,
            reads,
            budget,
            &Choices {
                base: prices,
                graph: None,
            },
        )
    }

    #[test]
    fn a_repriced_opmask_reserve_carries_only_spare_masks() {
        use crate::codegen::emit::avx512::Avx512;

        let bank = Avx512::FILE.members(FileId::Opmask);
        assert!(!bank.contains(&0));
        let live = Liveness {
            lives: (0..bank.len())
                .map(|i| life(ClassId::Opmask, 0, i..i + 1, Reread::Slot))
                .collect(),
            reads: Vec::new(),
            loops: alloc::vec![loop_facts(2, 6, 10, None, Vec::new())],
            positions: 8,
        };
        let reads = alloc::vec![4; bank.len()];
        let needed = 3; // Two mask reads and one write.
        let plan = |prices: &SearchModel| {
            let reserve = Prices::opmask_reserve(prices, bank.len());
            let masks = carry_capacity(bank.len(), needed, reserve);
            plan_carries(&live, &reads, [0, 0, masks, 0], prices)
        };
        let stock = SearchModel::production();
        assert_eq!(plan(stock), alloc::vec![Vec::<u64>::new()]);
        let trial = stock
            .reweighted([(("allocation.opmask_reserve", "available"), 0)])
            .unwrap();
        let held = plan(&trial);
        assert!(!held[0].is_empty());
        assert_eq!(held[0].len() + needed, bank.len());
        let single = trial
            .reweighted([(
                ("allocation.opmask_reserve", "fixed"),
                (bank.len() - 1) as u32,
            )])
            .unwrap();
        assert_eq!(plan(&single), alloc::vec![alloc::vec![0]]);
    }

    #[test]
    fn zero_weight_values_are_never_carried() {
        // Value 0 is a zero-memory idiom (`Reread::Idiom`) read 4 times in a
        // hot loop; value 1 is a pool constant (`Reread::Pool`) read once.
        // Even with ample budget, value 0 must never be planned as a carry.
        let reads = alloc::vec![5, 6, 7, 8, 9];
        let live = Liveness {
            lives: alloc::vec![
                life(ClassId::Vector, 0, 0..4, Reread::Idiom),
                life(ClassId::Vector, 1, 4..5, Reread::Pool),
            ],
            reads: Vec::new(),
            loops: alloc::vec![loop_facts(4, 10, 1000, None, Vec::new())],
            positions: 12,
        };
        let plan = plan_carries(&live, &reads, [4, 0, 0, 0], SearchModel::production());
        assert_eq!(plan, alloc::vec![alloc::vec![1]]);
    }

    #[test]
    fn spill_value_outbids_equally_read_pool_constant() {
        // Both values are read once inside the same loop, competing for 1 slot.
        // Value 0 (pool constant, weight 1) appears first in layout order, so
        // ties would favor it; value 1 (spilled, weight 2) must win.
        let reads = alloc::vec![5, 6];
        let live = Liveness {
            lives: alloc::vec![
                life(ClassId::Vector, 0, 0..1, Reread::Pool),
                life(ClassId::Vector, 1, 1..2, Reread::Slot),
            ],
            reads: Vec::new(),
            loops: alloc::vec![loop_facts(4, 8, 100, None, Vec::new())],
            positions: 10,
        };
        let plan = plan_carries(&live, &reads, [1, 0, 0, 0], SearchModel::production());
        assert_eq!(plan, alloc::vec![alloc::vec![1]]);
    }

    #[test]
    fn hot_inner_pool_constant_outbids_cold_outer_spill() {
        // Outer loop (0): trips = 4, positions 2..=12.
        // Inner loop (1): trips = 100, positions 5..=10.
        // Value 0: spilled root (weight 2), read once in outer loop only -> weight 4 * 2 = 8.
        // Value 1: pool constant (weight 1), read once in inner loop -> weight 100 * 1 = 100.
        // Budget = 1 vector register across both loops: value 1 must win.
        let reads = alloc::vec![3, 7];
        let live = Liveness {
            lives: alloc::vec![
                life(ClassId::Vector, 0, 0..1, Reread::Slot),
                life(ClassId::Vector, 1, 1..2, Reread::Pool),
            ],
            reads: Vec::new(),
            loops: alloc::vec![
                loop_facts(2, 12, 4, None, Vec::new()),
                loop_facts(5, 10, 100, Some(0), Vec::new()),
            ],
            positions: 14,
        };
        let plan = plan_carries(&live, &reads, [1, 0, 0, 0], SearchModel::production());
        assert_eq!(plan, alloc::vec![alloc::vec![1], Vec::new()]);
        let inner_first = SearchModel::production()
            .reweighted([(("allocation.carry_scope", "reverse"), 2)])
            .unwrap();
        let plan = plan_carries(&live, &reads, [1, 0, 0, 0], &inner_first);
        assert_eq!(plan, alloc::vec![Vec::new(), alloc::vec![1]]);
    }

    #[test]
    fn latch_stores_use_full_spill_weight() {
        // Loop param (id 1) is read once (reloads = 10 * 2 = 20) plus one latch
        // store per trip (latch_stores = 10 * 2 = 20) -> total 40.
        // Pool constant (id 0, weight 1) is read 3 times (reloads = 30).
        // With budget 1, the loop param must win (40 > 30); if latch_stores
        // were unweighted (20 + 10 = 30), id 0 would win on tie-break.
        let reads = alloc::vec![5, 6, 7, 8];
        let param = ValueName {
            id: 1,
            class: ClassId::Vector,
        };
        let live = Liveness {
            lives: alloc::vec![
                life(ClassId::Vector, 0, 0..3, Reread::Pool),
                life(ClassId::Vector, 4, 3..4, Reread::Slot),
            ],
            reads: Vec::new(),
            loops: alloc::vec![loop_facts(4, 10, 10, None, alloc::vec![param])],
            positions: 12,
        };
        let plan = plan_carries(&live, &reads, [1, 0, 0, 0], SearchModel::production());
        assert_eq!(plan, alloc::vec![alloc::vec![1]]);
    }

    #[test]
    fn weight_arithmetic_holds_huge_trips() {
        // A nest priced past `u64` weighs `u64::MAX` trips per read, and the
        // score of several such reads and a latch store must not overflow.
        let reads = alloc::vec![5, 6, 7];
        let param = ValueName {
            id: 0,
            class: ClassId::Vector,
        };
        let live = Liveness {
            lives: alloc::vec![
                life(ClassId::Vector, 4, 0..2, Reread::Slot),
                life(ClassId::Vector, 0, 2..3, Reread::Pool),
            ],
            reads: Vec::new(),
            loops: alloc::vec![loop_facts(4, 10, u64::MAX, None, alloc::vec![param])],
            positions: 12,
        };
        let plan = plan_carries(&live, &reads, [2, 0, 0, 0], SearchModel::production());
        assert_eq!(plan, alloc::vec![alloc::vec![0, 1]]);
    }
}
