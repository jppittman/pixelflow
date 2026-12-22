//! Discover reusable expressions on the final grid and on local sampling grids.
use alloc::collections::BTreeMap;
use alloc::{vec, vec::Vec};
use pixelflow_ir::{ExprArena, ExprData, ExprId, Kernel, Node, OpKind, Variance};

/// A static spatial expression read by the frame program.
#[derive(Debug)]
pub struct Candidate {
    /// Node in the linked arena.
    id: ExprId,
    spatial: Variance,
    /// Outermost operation.
    pub op: OpKind,
    /// Distinct work up to other independently cacheable frontier nodes.
    pub cost: usize,
    /// Incoming operand edges in the shared graph.
    pub readers: usize,
}

impl Candidate {
    /// Number of samples along each axis of the producer, before tiling.
    #[must_use]
    pub fn grid(&self, extent: [u32; 2]) -> [u32; 2] {
        self.spatial.project_coordinates(extent, 1)
    }
}

/// A binding equality required by a temporal alternative. Keep the exact
/// sample with the program to distinguish both signed zeros and NaN payloads.
#[derive(Clone, Copy, Debug)]
pub struct BindingGuard {
    slot: usize,
    sample: u32,
}

impl BindingGuard {
    /// The parameter removed from the specialized program.
    #[must_use]
    pub fn slot(self) -> usize {
        self.slot
    }

    /// Whether this invocation satisfies the specialization.
    #[must_use]
    pub fn matches(self, values: &[f32]) -> bool {
        values[self.slot].to_bits() == self.sample
    }
}

/// Bilinear reconstruction is permitted for continuous local applications on
/// this pixel-center grid. Samples beyond the rectangle clamp to its edge.
/// The horizon prices a bake once across repeated uses of the same program.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Reconstruction {
    /// Local extent, independent of the final drawable.
    pub grid: [u32; 2],
    /// Expected uses of this drawable and its fixed captures.
    pub frames: core::num::NonZeroU32,
}

pub(super) mod domain;
pub(super) mod window;

/// Permission to filter bounded continuous applications at drawable density.
#[derive(Clone, Copy, Debug)]
pub struct Automatic {
    /// Expected frames between changes to the captured artwork.
    pub frames: core::num::NonZeroU32,
}

/// Reconstruction policy at a scene boundary.
pub enum Sampling {
    /// Caller supplies a common native grid.
    Fixed(Reconstruction),
    /// Infer each grid independently from demand and coordinate spacing.
    Inferred(Automatic),
}
impl From<Reconstruction> for Sampling {
    fn from(value: Reconstruction) -> Self {
        Self::Fixed(value)
    }
}
impl From<Automatic> for Sampling {
    fn from(value: Automatic) -> Self {
        Self::Inferred(value)
    }
}

// A mask or a packed word cannot be reconstructed by interpolating f32 lanes.
// A conditional inherits the types of its two results, not its predicate.
fn continuous(a: &ExprArena, r: ExprId) -> bool {
    let mut values = a.dag().side_table(false);
    for n in a.dag().iter() {
        let value = match (n.get(), &*n.kids()) {
            (ExprData::Op(OpKind::If), &[_, l, r]) => values[l] && values[r],
            (ExprData::Const(pixelflow_ir::Lit::Mask(_)), _) => false,
            (ExprData::Reduce(header), _) => !header.fold().combine_op().is_bitwise_domain(),
            _ => !n.kind().is_bitwise_domain(),
        };
        values[n] = value;
    }
    values[a.at(r)]
}

/// Shared expression graph after coordinate substitution.
pub struct Plan<'a> {
    field: &'a Kernel,
    arena: ExprArena,
    root: ExprId,
    candidates: Vec<Candidate>,
}

fn reachable<'a>(arena: &'a ExprArena, root: ExprId, cuts: &[ExprId]) -> Vec<Node<'a, ExprData>> {
    let mut seen = arena.dag().side_table(false);
    for id in cuts {
        seen[arena.at(*id)] = true;
    }
    let mut work = vec![arena.at(root)];
    let mut result = Vec::new();
    while let Some(n) = work.pop() {
        if core::mem::replace(&mut seen[n], true) {
            continue;
        }
        result.push(n);
        work.extend(n.children());
    }
    result
}

fn read_price() -> usize {
    const MARGIN: usize = 10;
    MARGIN * OpKind::Gather.default_cost()
}

/// Application decisions surviving extraction.
#[derive(Default)]
pub struct Decisions {
    /// Distinct sites considered, including nested applications.
    pub calls: usize,
    /// Exact sites linked after extraction.
    pub retained: usize,
    /// Sites using a sampled implementation.
    pub sampled: usize,
    recipes: Vec<(super::manifold::DiscreteParam, Kernel, [u32; 2])>,
    /// Distinct selected planes, in recipe order.
    pub planes: Vec<pixelflow_ir::KernelKey>,
}

impl Decisions {
    /// Transfer the selected producers into a build-local scene image.
    #[must_use]
    pub fn into_recipes(self) -> Vec<(super::manifold::DiscreteParam, Kernel, [u32; 2])> {
        self.recipes
    }

    /// Link the selected producers and reserve their destinations without
    /// sampling. One cache can serve several specialized frame programs.
    #[must_use]
    pub fn prepare(&self) -> super::manifold::PlaneCache {
        super::manifold::PlaneCache::new(&self.recipes)
    }

    /// The arguments the selected planes read when they bake, which the
    /// residual field need not.
    pub fn uniforms(&self) -> impl Iterator<Item = &pixelflow_ir::arena::UniformDecl> {
        self.recipes
            .iter()
            .flat_map(|(_, body, _)| &body.link_signature().expanded.uniforms)
    }
}

impl<'a> Plan<'a> {
    /// Extract before coordinate substitution erases application boundaries.
    /// The caller grants the sampling contract and names every changing input.
    /// Other uniforms are fixed at their defaults. Only selected planes bake.
    /// Returns the open residual field and producer recipes. Attach the
    /// prepared cache to its manifold before rasterization.
    ///
    /// # Errors
    /// Propagates a refusal to admit the scheduling graph.
    pub fn repeated(
        field: &Kernel,
        extent: [u32; 2],
        varying: &[pixelflow_ir::Uniform],
        sampling: impl Into<Sampling>,
    ) -> Result<(Kernel, Decisions), pixelflow_search::runtime::OptimizationError> {
        use super::manifold::DiscreteParam;
        use alloc::collections::BTreeMap;
        use pixelflow_search::runtime::tiles::{Bake, repeated};
        assert!(!extent.contains(&0), "empty drawable");
        if varying.is_empty() || !field.root().names_a_kernel() {
            return Ok((field.clone(), Decisions::default()));
        }
        if field
            .root()
            .descendants()
            .any(|n| matches!(*n, ExprData::Apply(_)) && n.free_index().is_some())
        {
            return Ok((field.clone(), Decisions::default()));
        }
        // Lower open `Dwrt` nodes (outside `Apply` boundaries) before planning
        // caches so sibling symbolic derivatives (`DX`/`DY`, `aa`, `curl`) do
        // not disable `include_svg!` / `Kernel::by_ref` caching for the scene.
        let lowered_owner;
        let field = if field
            .root()
            .descendants()
            .any(|n| matches!(*n, ExprData::Op(OpKind::Dwrt)))
        {
            let mut arena = ExprArena::new();
            let r = arena.splice_term(field.term());
            let Ok(new_root) = pixelflow_ir::passes::lower_dwrt(&mut arena, r) else {
                return Ok((field.clone(), Decisions::default()));
            };
            lowered_owner = carry(Kernel::from_parts(arena, new_root), field);
            &lowered_owner
        } else {
            field
        };
        if field
            .linked()
            .root()
            .descendants()
            .any(|n| matches!(*n, ExprData::Op(OpKind::Dwrt | OpKind::RawGather)))
        {
            return Ok((field.clone(), Decisions::default()));
        }
        let sampling = sampling.into();
        let domains = match sampling {
            Sampling::Inferred(_) => {
                let inferred = domain::infer(field);
                if inferred.is_empty() {
                    return Ok((field.clone(), Decisions::default()));
                }
                inferred
            }
            Sampling::Fixed(_) => BTreeMap::new(),
        };
        let mut planes = BTreeMap::new();
        let chosen = repeated(field.term(), extent, |callee, a, args| {
            let key = callee.key();
            let local = callee.kernel().linked();
            if varying.iter().any(|u| local.uniforms().contains(&u.decl()))
                || local
                    .buffers()
                    .iter()
                    .any(|b| !field.buffer_data().any(|(id, _)| id == b.id))
            {
                return None;
            }
            let mut body = ExprArena::new();
            let r = body.splice_term(local.term());
            let v = pixelflow_ir::variance::table(body.dag())[body.at(r)];
            if !matches!(v, Variance::X | Variance::Y | Variance::COORDS) {
                return None;
            }
            let used = v.project_coordinates(args.map(Some), None);
            let moves = used.into_iter().flatten().any(|arg| {
                a.at(arg).descendants().any(|n| match *n {
                    ExprData::Uniform(id) => {
                        varying.iter().any(|u| u.decl() == *a.uniform_decl(id))
                    }
                    _ => false,
                })
            });
            if !moves
                || !continuous(&body, r)
                || body
                    .dag()
                    .iter()
                    .any(|n| matches!(*n, ExprData::Param(_) | ExprData::Placeholder(_)))
            {
                return None;
            }
            let [w, h] = extent;
            let area = u128::from(w) * u128::from(h);
            let (grid, span, frames, demanded) = match sampling {
                Sampling::Fixed(r) => {
                    assert!(!r.grid.contains(&0), "empty sampling domain");
                    let grid = v.project_coordinates(r.grid, 1);
                    (grid, grid.map(|n| n as f32), r.frames.get(), area)
                }
                Sampling::Inferred(policy) => {
                    let site = domains.get(&(key, args.map(|p| a.term(p).key())))?;
                    let d = site.domain(v)?;
                    // Each distinct shared guard halves the expected active frames.
                    let frames = policy.frames.get() >> d.uniform_guards.min(31);
                    (
                        d.grid,
                        d.span,
                        frames,
                        area.min(u128::from(d.grid[0]) * u128::from(d.grid[1])),
                    )
                }
            };
            if frames <= 1 {
                return None;
            }
            let cost: usize = body.dag().iter().map(|n| n.kind().default_cost()).sum();
            // The extractor prices opaque calls across the drawable. Normalize
            // one setup charge over the pixels that can actually use this grid.
            let samples = u128::from(grid[0]) * u128::from(grid[1]);
            const WRITE_COST: u128 = 1;
            let setup = ((cost as u128 + WRITE_COST) * samples * area)
                .div_ceil(u128::from(frames) * demanded);
            let scale = |i: usize| grid[i] as f32 / span[i];
            let scaled = |i: usize, factor: f32| {
                let c = [Kernel::x(), Kernel::y()][i].clone();
                if factor == 1. {
                    c
                } else {
                    c.mul(&Kernel::constant(factor))
                }
            };
            let (param, _, _) = planes
                .entry((key, grid, span.map(f32::to_bits)))
                .or_insert_with(|| (DiscreteParam::new(grid), producer(&local, grid, span), grid));
            let half = Kernel::constant(0.5);
            let [x, y] = v.project_coordinates(
                [
                    scaled(0, scale(0)).sub(&half),
                    scaled(1, scale(1)).sub(&half),
                ],
                Kernel::constant(0.),
            );
            let read = param.bilinear().at(x, y).linked();
            Some(Bake { read, setup })
        })?;
        let mut decisions = Decisions {
            calls: chosen.calls,
            retained: chosen.held,
            sampled: chosen.sampled.len(),
            planes: vec![],
            recipes: vec![],
        };
        let result = carry(
            Kernel::from_parts(chosen.plan.arena, chosen.plan.root),
            field,
        );
        for ((key, _, _), (param, body, grid)) in planes {
            if !result.buffers().iter().any(|d| param.matches(d)) {
                continue;
            }
            decisions.recipes.push((param, carry(body, field), grid));
            decisions.planes.push(key);
        }
        Ok((result, decisions))
    }

    /// Static frontier, most expensive first.
    #[must_use]
    pub fn candidates(&self) -> &[Candidate] {
        &self.candidates
    }

    /// Analyze the linked graph, counting shared work once.
    #[must_use]
    pub fn discover(field: &'a Kernel) -> Self {
        let mut arena = ExprArena::new();
        let root = arena.splice_term(field.linked().term());
        // Derivatives must see the continuous expression before sampling.
        if arena.dag().iter().any(|n| n.kind() == OpKind::Dwrt) {
            return Self {
                field,
                arena,
                root,
                candidates: Vec::new(),
            };
        }
        let spatial = pixelflow_ir::variance::table(arena.dag());
        let mut dynamic = arena.dag().side_table(false);
        let mut readers = arena.dag().side_table(0_usize);
        let mut boundary = arena.dag().side_table(false);
        boundary[arena.at(root)] = true;
        for node in arena.dag().iter() {
            let varying = match *node {
                ExprData::Uniform(_) | ExprData::Param(_) | ExprData::Placeholder(_) => true,
                ExprData::Buffer(b) => !field
                    .buffer_data()
                    .any(|(key, _)| key == arena.buffer_decl(b).id),
                _ => node.children().any(|c| dynamic[c]),
            };
            dynamic[node] = varying;
            for c in node.children() {
                readers[c] += 1;
                // A scalar can vary less than its consumer. Its last real
                // value before integer conversion is also a possible cut.
                // A branch alone does not create a new dependency.
                boundary[c] |=
                    varying || spatial[c] != spatial[node] || node.kind() == OpKind::TruncToInt;
            }
        }
        let mut candidates = Vec::new();
        let mut frontier = Vec::new();
        for node in arena.dag().iter() {
            let v = spatial[node];
            if dynamic[node]
                || !boundary[node]
                || !matches!(v, Variance::X | Variance::Y | Variance::COORDS)
            {
                continue;
            }
            let op = node.kind();
            if op.is_bitwise_domain() {
                continue;
            }
            let id = arena.id_of(node);
            // A blend can read both b and (a - b). Once b qualifies on its
            // own, the difference saves only the subtraction. Walk in DAG
            // order so a shared input is offered before its consumers.
            let cost = reachable(&arena, id, &frontier)
                .into_iter()
                .map(|n| n.kind().default_cost())
                .sum();
            if cost > read_price() {
                frontier.push(id);
            }
            candidates.push(Candidate {
                id,
                spatial: v,
                op,
                cost,
                readers: readers[node],
            });
        }
        candidates.sort_by_key(|c| core::cmp::Reverse(c.cost));
        Self {
            field,
            arena,
            root,
            candidates,
        }
    }
}

impl Plan<'_> {
    /// Select a bounded prefix of the static frontier. Compare the work
    /// actually removed by the whole cut with the cost of its table reads.
    /// A conservative margin covers address math, cache misses and guards.
    #[must_use]
    pub fn selected(&self, extent: [u32; 2]) -> &[Candidate] {
        self.selection(extent).0
    }

    fn selection(&self, [w, h]: [u32; 2]) -> (&[Candidate], usize) {
        const EXACT_INDICES: u64 = 1 << 24;
        let area = u64::from(w) * u64::from(h);
        let total: usize = self
            .arena
            .dag()
            .iter()
            .map(|n| n.kind().default_cost())
            .sum();
        let none = &self.candidates[..0];
        if area == 0 || self.candidates.is_empty() {
            return (none, total);
        }
        let price = read_price();
        let mut best = 0;
        let mut count = 0;
        let mut cuts = Vec::new();
        for c in &self.candidates {
            let [cols, rows] = c.grid([w, h]);
            if c.cost <= price || u64::from(cols) * u64::from(rows) > EXACT_INDICES {
                break;
            }
            cuts.push(c.id);
            let rest = reachable(&self.arena, self.root, &cuts);
            let remaining: usize = rest.iter().map(|n| n.kind().default_cost()).sum();
            let saving = total.saturating_sub(remaining + price * cuts.len());
            if saving > best {
                count = cuts.len();
                best = saving;
            }
        }
        (&self.candidates[..count], total - best)
    }

    /// Propose a second program for a repeated binding. Only the shape and
    /// dependency sets affect extraction. The guarded value enters later,
    /// when the winning planes are materialized. The caller must compare
    /// that parameter to its original default by bits before each use.
    ///
    /// # Errors
    /// Propagates an admission failure from the runtime e-graph.
    pub fn temporal(
        &self,
        extent: [u32; 2],
        params: &[pixelflow_ir::Uniform],
    ) -> Result<Option<(BindingGuard, Kernel)>, pixelflow_search::runtime::OptimizationError> {
        Ok(self
            .temporal_field(extent, params)?
            .map(|(guard, k)| (guard, Plan::discover(&k).pixel_program(extent))))
    }

    /// Choose a specialization but leave its cached dependencies unpopulated.
    /// The caller must check the returned guard before using the field.
    ///
    /// # Errors
    /// Propagates an admission failure from the runtime e-graph.
    pub fn temporal_field(
        &self,
        extent: [u32; 2],
        params: &[pixelflow_ir::Uniform],
    ) -> Result<Option<(BindingGuard, Kernel)>, pixelflow_search::runtime::OptimizationError> {
        use pixelflow_search::runtime::temporal;
        // A bounded search, with one extra program and no compilation at bind.
        const KEY_BUDGET: usize = 3;
        // With only one frame input, repeats are whole frames. Let the
        // producer skip the submission instead of baking the entire image.
        if params.len() < 2
            || extent.contains(&0)
            || self
                .arena
                .dag()
                .iter()
                .any(|n| matches!(n.kind(), OpKind::Dwrt | OpKind::Reduce | OpKind::RawGather))
        {
            return Ok(None);
        }
        let (body, root) = temporal::extract(&self.arena, self.root, extent)?;
        // Compare to the same extracted algebra without fixing any bindings.
        // A cheaper reassociation alone cannot justify a second atlas.
        let extracted = carry(Kernel::from_parts(body, root), self.field);
        let ordinary = Plan::discover(&extracted);
        let mut best = ordinary.selection(extent).1;
        let (body, root) = (&ordinary.arena, ordinary.root);
        let mut winner = None;
        for key in temporal::keys(body).into_iter().take(KEY_BUDGET) {
            let mut slots = params
                .iter()
                .enumerate()
                .filter(|(_, u)| u.identity() == key);
            let Some((position, param)) = slots.next() else {
                continue;
            };
            if slots.next().is_some() {
                continue;
            }
            // The value it rests at is the one worth a program of its own.
            // An argument declared with none has told us of no such value.
            let Some(resting) = param.default_value() else {
                continue;
            };
            let mut arena = ExprArena::new();
            for &decl in self.arena.uniforms() {
                if decl.id != key {
                    arena.declare_uniform(decl);
                }
            }
            let value = arena.push_const(resting);
            let replacements: Vec<_> = body
                .dag()
                .iter()
                .filter_map(|n| match *n {
                    ExprData::Uniform(slot) if body.uniform_decl(slot).id == key => {
                        Some((body.id_of(n), value))
                    }
                    _ => None,
                })
                .collect();
            let result = arena.splice_replacing(body, root, &replacements);
            let specialized = carry(Kernel::from_parts(arena, result), self.field);
            let plan = Plan::discover(&specialized);
            let (cuts, residual) = plan.selection(extent);
            if residual >= best || cuts.is_empty() {
                continue;
            }
            best = residual;
            let guard = BindingGuard {
                slot: position,
                sample: resting.to_bits(),
            };
            winner = Some((guard, specialized));
        }
        Ok(winner)
    }

    /// Fully populate selected planes for export or single-shot execution.
    #[must_use]
    pub fn pixel_program(&self, extent: [u32; 2]) -> Kernel {
        let (field, plan) = self.deferred_pixels(extent);
        plan.prepare().capture(&field)
    }

    fn fragment(&self, candidate: &Candidate) -> Kernel {
        let mut fragment = ExprArena::new();
        let root = fragment.splice_term(self.arena.term(candidate.id));
        assert!(
            !fragment
                .term(root)
                .node()
                .descendants()
                .any(|n| matches!(*n, ExprData::Uniform(_))),
            "a cached field reads a uniform"
        );
        carry(Kernel::from_parts(fragment, root), self.field)
    }

    /// Tag exact pixel-center intermediates for first use. Each selected
    /// field is independently demandable under its own frame predicate.
    #[must_use]
    pub fn deferred_pixels(&self, extent: [u32; 2]) -> (Kernel, Decisions) {
        let mut decisions = Decisions::default();
        let chosen = self.selected(extent);
        if chosen.is_empty() {
            return (self.field.clone(), decisions);
        }
        let mut out = ExprArena::new();
        for &decl in self.arena.uniforms() {
            out.declare_uniform(decl);
        }
        let mut replacements = Vec::new();
        for candidate in chosen {
            let grid = candidate.grid(extent);
            let param = super::manifold::DiscreteParam::new(grid);
            let body = self.fragment(candidate);
            decisions.planes.push(body.term().key());
            decisions.recipes.push((param, body, grid));
            let [x, y] = candidate
                .spatial
                .project_coordinates([Kernel::x(), Kernel::y()], Kernel::constant(0.));
            let read = param.nearest().at(x, y).linked();
            replacements.push((candidate.id, out.splice_term(read.term())));
        }
        self.keep_applications(&mut out, &mut replacements);
        let root = out.splice_replacing(&self.arena, self.root, &replacements);
        (carry(Kernel::from_parts(out, root), self.field), decisions)
    }
    // Discovery sees through applications. Restore the original call wherever
    // doing so cannot reintroduce a subtree replaced by a plane read.
    fn keep_applications(&self, out: &mut ExprArena, cuts: &mut Vec<(ExprId, ExprId)>) {
        if !self.field.root().names_a_kernel() {
            return;
        }
        let mut source = ExprArena::new();
        source.splice_term(self.field.term());
        let mut crossing = self.arena.dag().side_table(false);
        for &(id, _) in cuts.iter() {
            crossing[self.arena.at(id)] = true;
        }
        for n in self.arena.dag().iter() {
            let crosses = n.children().any(|c| crossing[c]);
            crossing[n] |= crosses;
        }
        // By id, because `index` is this arena grown: a node its splices add
        // has no entry, and an expansion that lands on one is not a call to
        // restore.
        let mut crosses: BTreeMap<ExprId, bool> = self
            .arena
            .dag()
            .iter()
            .map(|n| (self.arena.id_of(n), crossing[n]))
            .collect();
        let mut index = self.arena.clone();
        let mut expanded = source.clone();
        for n in source.dag().iter() {
            if !matches!(*n, ExprData::Apply(_) | ExprData::Ref(_)) {
                continue;
            }
            let id = source.id_of(n);
            let r = pixelflow_ir::passes::expand_refs(&mut expanded, id);
            let key = index.splice_term(expanded.term(r));
            // Expansion can discard an unused argument entirely.
            if crosses.get(&key) == Some(&false) {
                cuts.push((key, out.splice_term(source.term(id))));
                crosses.insert(key, true);
            }
        }
    }
}

/// The kernel that fills a plane of `grid` samples spanning `span` units of
/// `callee`'s own coordinates: the callee read at sample `(i, j)` of the
/// plane, which is `callee` itself when the plane's density is one sample per
/// unit.
///
/// One statement of the producer, read by the planner and by whatever
/// compiles a producer ahead of time, so linked code and the code the cache
/// asks for are the code of one kernel. Compiled at
/// [`producer_shapes`](super::manifold::producer_shapes)`(grid)`.
#[must_use]
pub fn producer(callee: &Kernel, grid: [u32; 2], span: [f32; 2]) -> Kernel {
    let axis = |i: usize| {
        let c = [Kernel::x(), Kernel::y()][i].clone();
        // The reciprocal of the plane's density, spelled as the planner
        // always has, so the constant is the same bits it compiled before.
        let factor = 1. / (grid[i] as f32 / span[i]);
        if factor == 1. {
            c
        } else {
            c.mul(&Kernel::constant(factor))
        }
    };
    callee.linked().at(axis(0), axis(1)).linked()
}

fn carry(mut result: Kernel, source: &Kernel) -> Kernel {
    let linked = result.linked();
    for (id, data) in source.buffer_data() {
        if linked.buffers().iter().any(|b| b.id == id) {
            result = result.with_buffer_data(id, data.clone());
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Lattice, PlaneRegion, Uniform};

    fn expensive(input: Kernel) -> Kernel {
        (0..12).fold(input, |v, _| v.sin())
    }

    #[test]
    fn static_fields_reserve_only_their_spatial_factors() {
        let size = [960, 540];
        let t = Uniform::new(0.);
        let alpha = Kernel::constant(1.);
        let y = expensive(Kernel::y());
        let x = expensive(Kernel::x());
        for (field, n) in [
            (alpha.clone(), 0),
            (Kernel::y().mul(&Kernel::constant(0.01)), 0),
            (expensive(Kernel::y().add(&t.kernel())), 0),
            (y.clone(), 540),
            (x.clone(), 960),
            (y.add(&x), 1500),
            (expensive(Kernel::y().add(&Kernel::x())), 960 * 540),
        ] {
            let plan = Plan::discover(&field);
            let (_, choices) = plan.deferred_pixels(size);
            assert_eq!(choices.prepare().samples(), (0, n));
            assert_eq!(
                plan.pixel_program(size)
                    .buffer_data()
                    .map(|(_, v)| v.len())
                    .sum::<usize>(),
                n
            );
        }
        assert_eq!(Plan::discover(&y).selected([8192; 2]).len(), 1);
    }

    #[test]
    fn projected_reads_preserve_mixed_axes_tails_and_frame_inputs() {
        let t = Uniform::new(0.);
        let x = Kernel::x();
        let y = Kernel::y();
        let a = expensive(x.clone());
        let b = expensive(y.clone());
        let c = expensive(x.mul(&Kernel::constant(0.01)));
        let d = expensive(x.mul(&y));
        let f = a
            .mul(&t.kernel())
            .add(&b.mul(&t.kernel()))
            .add(&c.mul(&t.kernel()))
            .add(&d);
        let size = [37, 43];
        let plan = Plan::discover(&f);
        let (open, choices) = plan.deferred_pixels(size);
        let cache = choices.prepare();
        let expected = 37 * 2 + 43 + 37 * 43;
        assert_eq!(cache.samples(), (0, expected));
        let eager = plan.pixel_program(size);
        let lattice = Lattice::new(size);
        let programs = [
            lattice.compile(&f),
            lattice.compile(&eager),
            lattice.compile(&open).with_cache(&cache),
        ];
        for value in [0., 1.25, -2.] {
            let [reference, baked, deferred] = programs.each_ref().map(|program| {
                let mut block = program.block();
                block.set(t, value).unwrap();
                let mut out = vec![0.; 37 * 43];
                program.with_uniforms(&block).collapse_rows(
                    PlaneRegion::rows(37, 0, 43),
                    &mut out,
                    37,
                );
                out
            });
            for (a, (b, c)) in reference.into_iter().zip(baked.into_iter().zip(deferred)) {
                assert!(
                    (a - b).abs() < 1e-5 && (a - c).abs() < 1e-5,
                    "{a} vs {b} and {c}"
                );
            }
            assert_eq!(cache.samples(), (expected, expected));
        }
    }

    #[test]
    fn only_motion_in_a_used_argument_justifies_local_reconstruction() {
        let t = Uniform::new(0.);
        let size = [64, 32];
        let samples = |f: Kernel| {
            let contract = Reconstruction {
                grid: size,
                frames: 120.try_into().unwrap(),
            };
            let (_, choices) = Plan::repeated(&f, size, &[t], contract).unwrap();
            choices.prepare().samples()
        };
        let x = Kernel::x();
        let y = Kernel::y();
        let u = x.add(&t.kernel());
        let v = y.add(&t.kernel());
        let row = expensive(x.clone());
        let column = expensive(y.clone());
        assert_eq!(samples(row.at(&u, &y)), (0, 64));
        assert_eq!(samples(column.at(&x, &v)), (0, 32));
        assert_eq!(samples(row.at(&x, &v)), (0, 0));
        assert_eq!(samples(column.at(&u, &y)), (0, 0));
    }

    #[test]
    fn moving_line_needs_only_its_used_axis_bounded() {
        let t = Uniform::new(0.);
        let y = Kernel::y().add(&t.kernel());
        let art = expensive(Kernel::y());
        let mask = y
            .sub(&Kernel::constant(16.))
            .abs()
            .lt(&Kernel::constant(16.));
        let moving = art.at(Kernel::x(), &y);
        let field = mask.select(&moving, 0.);
        let frames = 120.try_into().unwrap();
        let size = [64, 32];
        let (open, decisions) = Plan::repeated(&field, size, &[t], Automatic { frames }).unwrap();
        let cache = decisions.prepare();
        assert_eq!(cache.samples(), (0, 32));
        assert_eq!(
            Plan::repeated(&moving, size, &[t], Automatic { frames })
                .unwrap()
                .1
                .planes
                .len(),
            0
        );
        let lattice = Lattice::new(size);
        let programs = [
            lattice.compile(&field),
            lattice.compile(&open).with_cache(&cache),
        ];
        for v in [0., 4., -2.] {
            let [a, b] = programs.each_ref().map(|p| {
                let mut args = p.block();
                args.set(t, v).unwrap();
                let mut out = vec![0.; 64 * 32];
                p.with_uniforms(&args)
                    .collapse_rows(PlaneRegion::rows(64, 0, 32), &mut out, 64);
                out
            });
            assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5));
        }
    }

    #[test]
    fn inference_requires_bounded_demand_and_known_spacing() {
        let motion = Uniform::new(1.);
        let [x, y] = [Kernel::x(), Kernel::y()];
        let art = expensive(x.mul(&y));
        let u = x.add(&motion.kernel());
        let crop = |p: &Kernel| p.sub(&Kernel::constant(8.)).abs().lt(&Kernel::constant(8.));
        let guarded = |p: &Kernel| crop(p).and(&crop(&y)).select(art.at(p, &y), 0.);
        let count = |field: &Kernel| {
            Plan::repeated(
                field,
                [32; 2],
                &[motion],
                Automatic {
                    frames: 120.try_into().unwrap(),
                },
            )
            .unwrap()
            .1
            .planes
            .len()
        };
        assert_eq!(count(&guarded(&u)), 1);
        let cheap = crop(&u).and(&crop(&y)).select(x.add(&y).at(&u, &y), 0.);
        assert_eq!(count(&cheap), 0);
        let rare = (0..7).fold(guarded(&u), |v, i| {
            motion
                .kernel()
                .lt(&Kernel::constant(i as f32))
                .select(v, 0.)
        });
        assert_eq!(count(&rare), 0);
        let smaller = u.mul(&Kernel::constant(2.));
        assert_eq!(count(&guarded(&u).add(&guarded(&smaller))), 2);
        assert_eq!(count(&guarded(&u).add(&art.at(&u, &y))), 0);
        assert_eq!(count(&guarded(&u.mul(&motion.kernel()))), 0);
        assert_eq!(count(&guarded(&u.add(&y))), 0);
        assert_eq!(count(&guarded(&u).add(&motion.kernel()).at(&y, &x)), 1);

        // Sibling symbolic derivatives (`DX`/`DY`) lower before extraction and
        // must not disable caching of unrelated bounded applications.
        let with_sibling_dwrt = guarded(&u).add(&x.sin().dx());
        assert_eq!(count(&with_sibling_dwrt), 1);

        // A derivative wrapping an application cannot replace that application
        // with a discrete table lookup, so it falls back cleanly.
        assert_eq!(count(&guarded(&u).dx()), 0);
    }

    #[test]
    fn local_reuse_depends_on_which_arguments_move() {
        let angle = Uniform::new(0.);
        let ink = Uniform::new(0.125);
        let x = Kernel::x().add(&angle.kernel());
        let y = Kernel::y();
        let p = Kernel::x().mul(&y);
        let art = Kernel::sum_over(3, |i| expensive(p.add(i).mul(&ink.kernel())));
        let moving = art.at(&x, &y);
        let count = |k: &Kernel, frames: u32, varying: &[Uniform]| {
            Plan::repeated(
                k,
                [32, 32],
                varying,
                Reconstruction {
                    grid: [32, 32],
                    frames: frames.try_into().unwrap(),
                },
            )
            .unwrap()
            .1
            .planes
            .len()
        };
        let nested = moving.mul(&Kernel::x()).cos();
        assert_eq!(count(&nested, 120, &[angle]), 1);
        let twice = nested.add(&art.at(&y, &x));
        assert_eq!(
            count(&twice, 120, &[angle]),
            1,
            "one plane despite two warps"
        );
        let in_callee = nested.add(&angle.kernel()).at(Kernel::y(), Kernel::x());
        assert_eq!(
            count(&in_callee, 120, &[angle]),
            1,
            "inside a changing parent"
        );
        let mask = Kernel::any_over(3, |i| expensive(p.add(i)).gt(&p)).at(&x, &y);
        assert_eq!(count(&mask, 120, &[angle]), 0);
        assert_eq!(count(&moving, 120, &[angle, ink]), 0);
        assert_eq!(count(&moving, 1, &[angle]), 0);
        assert_eq!(count(&p.at(&x, &y), 120, &[angle]), 0);
        let table = crate::DiscreteManifold::new(vec![0.; 16], 4, 4)
            .bilinear()
            .kernel();
        assert_eq!(
            count(&table.at(&x, &y), 120, &[angle]),
            0,
            "already filtered"
        );
        let open = super::super::manifold::DiscreteParam::new([4, 4]).nearest();
        assert_eq!(count(&expensive(open).at(&x, &y), 120, &[angle]), 0);
        assert_eq!(count(&art.dx().at(&x, &y), 120, &[angle]), 0);
    }

    #[test]
    fn temporal_keys_follow_dependencies_not_coordinate_syntax() {
        for default in [0., 3.25, -4.] {
            let scale = Uniform::new(default);
            let time = Uniform::new(0.);
            let xy = Kernel::x().mul(&Kernel::y()).mul(&scale.kernel());
            let field = expensive(xy.clone())
                .add(&time.kernel())
                .add(&scale.kernel());
            let extent = [17, 3];
            let plan = Plan::discover(&field);
            assert!(plan.selected(extent).is_empty());
            assert_eq!(
                plan.temporal(extent, &[time, scale])
                    .unwrap()
                    .expect("repeated scale")
                    .0
                    .slot(),
                1
            );
            assert!(plan.temporal(extent, &[scale, scale]).unwrap().is_none());
            assert!(plan.temporal(extent, &[time]).unwrap().is_none());
            let alone = expensive(xy.clone());
            assert!(
                Plan::discover(&alone)
                    .temporal(extent, &[scale])
                    .unwrap()
                    .is_none()
            );
            assert!(
                Plan::discover(&xy)
                    .temporal(extent, &[scale])
                    .unwrap()
                    .is_none()
            );
        }
    }

    #[test]
    fn choices_depend_on_work_grid_and_actual_arguments() {
        let input = Kernel::x().add(&Kernel::y());
        let small = [17, 3];
        assert!(Plan::discover(&input).selected(small).is_empty());
        let heavy = expensive(input);
        assert!(Plan::discover(&heavy).selected([8192, 8192]).is_empty());
        assert!(Plan::discover(&heavy.dx()).selected(small).is_empty());
        let clock = Uniform::new(0.).kernel();
        let warped = heavy.by_ref().at(&clock, Kernel::y());
        assert!(Plan::discover(&warped).selected(small).is_empty());
        let folded = Kernel::sum_over(3, |i| {
            expensive(i.add(&Kernel::x()).add(&Kernel::y())).add(&clock)
        });
        assert!(Plan::discover(&folded).selected(small).is_empty());
    }

    #[test]
    fn blending_does_not_cache_a_second_copy_of_the_background() {
        let b = expensive(Kernel::x().add(&Kernel::y()));
        let delta = Kernel::constant(1.).sub(&b);
        let field = b.add(&delta.mul(&Uniform::new(0.).kernel()));
        assert_eq!(Plan::discover(&field).selected([17, 3]).len(), 1);
    }

    #[test]
    fn baking_keeps_calls_outside_the_static_frontier() {
        let clock = Uniform::new(1.).kernel();
        let moving = Kernel::x().sin().at(&clock, Kernel::y());
        let ExprData::Apply(key) = moving.root().get() else {
            panic!("expected an application")
        };
        let sky = expensive(Kernel::x().add(&Kernel::y()));
        let scene = sky.add(&moving);
        let plan = Plan::discover(&scene);
        assert_eq!(plan.selected([17, 3]).len(), 1);
        let frame = plan.pixel_program([17, 3]);
        assert!(
            frame
                .root()
                .descendants()
                .any(|n| matches!(n.get(), ExprData::Apply(k) if k == key))
        );
    }

    #[test]
    fn blending_does_not_cache_a_second_plane_for_a_cheap_difference() {
        let sky = expensive(Kernel::x().add(&Kernel::y()));
        let coverage = Uniform::new(0.5).kernel();
        let difference = Kernel::constant(1.).sub(&sky);
        let blend = sky.add(&difference.mul(&coverage));
        let plan = Plan::discover(&blend);
        let [plane] = plan.selected([17, 3]) else {
            panic!("only the shared background should be cached");
        };
        assert_eq!(plane.op, OpKind::Sin);
    }

    #[test]
    fn sampling_preserves_centers_tail_and_changing_inputs() {
        let u = Uniform::new(0.);
        let a = expensive(Kernel::x().add(&Kernel::y()));
        let b = expensive(Kernel::x().sub(&Kernel::y()));
        let field = a.mul(&u.kernel()).add(&b);
        let extent = [17, 3];
        let plan = Plan::discover(&field);
        assert_eq!(plan.selected(extent).len(), 2);
        let cached = plan.pixel_program(extent);
        assert_eq!(cached.linked().buffers().len(), 2);
        let lattice = Lattice::new(extent);
        let render = |k: &Kernel, t: f32| {
            let program = lattice.compile(k);
            let mut block = program.block();
            block.set(u, t).expect("live uniform");
            let mut out = [0.; 51];
            program
                .with_uniforms(&block)
                .collapse_rows(PlaneRegion::rows(17, 0, 3), &mut out, 17);
            out
        };
        for t in [-1., 2.] {
            for (a, b) in render(&field, t).into_iter().zip(render(&cached, t)) {
                assert!((a - b).abs() < 1e-5, "{a} vs {b}");
            }
        }
    }

    /// A cached plane is spliced out of the whole field, so it declares the
    /// field's table and uniform though it reads neither; the plane still
    /// binds only what it reads, and the frame renders as the field does.
    #[test]
    fn a_plane_declaring_what_it_does_not_read_bakes_what_it_reads() {
        const EXTENT: [u32; 2] = [17, 3];
        let u = Uniform::new(0.5);
        let ramp: Vec<f32> = (0..51u8).map(|i| f32::from(i) * 0.25).collect();
        let table = crate::DiscreteManifold::new(ramp, 17, 3).kernel();
        let field = expensive(Kernel::x().add(&Kernel::y())).add(&table.mul(&u.kernel()));
        let plan = Plan::discover(&field);
        assert_eq!(plan.selected(EXTENT).len(), 1, "the sky is cached");
        let cached = plan.pixel_program(EXTENT);
        let lattice = Lattice::new(EXTENT);
        let render = |k: &Kernel, t: f32| {
            let program = lattice.compile(k);
            let mut block = program.block();
            block.set(u, t).expect("live uniform");
            let mut out = [0.; 51];
            program
                .with_uniforms(&block)
                .collapse_rows(PlaneRegion::rows(17, 0, 3), &mut out, 17);
            out
        };
        for t in [-1., 2.] {
            for (a, b) in render(&field, t).into_iter().zip(render(&cached, t)) {
                assert!((a - b).abs() < 1e-5, "{a} vs {b}");
            }
        }
    }
}
