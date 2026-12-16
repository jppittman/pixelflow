//! Discover reusable expressions on the final grid and on local sampling grids.
use alloc::{vec, vec::Vec};
use pixelflow_ir::{ExprArena, ExprData, ExprId, ExprNode, Kernel, OpKind};

/// Spatial factors that survive projection of a static producer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Spatial {
    X,
    Y,
    XY,
}

impl Spatial {
    fn of(v: pixelflow_ir::Variance) -> Option<Self> {
        if v.depends_on_binder() {
            return None;
        }
        match (v.depends_on_x(), v.depends_on_y()) {
            (true, true) => Some(Self::XY),
            (true, false) => Some(Self::X),
            (false, true) => Some(Self::Y),
            (false, false) => None,
        }
    }

    fn project<T>(self, [x, y]: [T; 2], unused: T) -> [T; 2] {
        match self {
            Self::X => [x, unused],
            Self::Y => [unused, y],
            Self::XY => [x, y],
        }
    }
}

/// A static spatial expression read by the frame program.
#[derive(Debug)]
pub struct Candidate {
    /// Node in the linked arena.
    id: ExprId,
    spatial: Spatial,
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
        self.spatial.project(extent, 1)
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
    let mut values = vec![false; a.len()];
    for (id, node) in a.nodes() {
        values[id.0 as usize] = match node {
            ExprNode::Ternary(OpKind::If, _, l, r) => values[l.0 as usize] && values[r.0 as usize],
            ExprNode::Const(pixelflow_ir::Lit::Mask(_)) => false,
            ExprNode::Reduce { fold, .. } => !fold.combine_op().is_bitwise_domain(),
            _ => !a.kind(id).is_bitwise_domain(),
        };
    }
    values[r.0 as usize]
}

/// Shared expression graph after coordinate substitution.
pub struct Plan<'a> {
    field: &'a Kernel,
    arena: ExprArena,
    root: ExprId,
    candidates: Vec<Candidate>,
}

fn reachable(arena: &ExprArena, root: ExprId, cuts: &[ExprId]) -> Vec<ExprId> {
    let mut seen = vec![false; arena.len()];
    for id in cuts {
        seen[id.0 as usize] = true;
    }
    let mut work = vec![root];
    let mut result = Vec::new();
    while let Some(id) = work.pop() {
        if core::mem::replace(&mut seen[id.0 as usize], true) {
            continue;
        }
        result.push(id);
        work.extend(arena.children(id));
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
    /// Link the selected producers and reserve their destinations without
    /// sampling. One cache can serve several specialized frame programs.
    #[must_use]
    pub fn prepare(&self) -> super::manifold::PlaneCache {
        super::manifold::PlaneCache::new(&self.recipes)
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
        use pixelflow_ir::KernelStore;
        use pixelflow_search::runtime::tiles::{Bake, repeated};
        assert!(!extent.contains(&0), "empty drawable");
        if varying.is_empty() || !field.root().names_a_kernel() {
            return Ok((field.clone(), Decisions::default()));
        }
        if field
            .root()
            .descendants()
            .any(|n| matches!(*n, ExprData::Apply(_)) && n.free_index().is_some())
            || field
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
        let chosen = repeated(field.term(), extent, |key, a, args| {
            let (grid, span, frames) = match sampling {
                Sampling::Fixed(r) => (r.grid, r.grid.map(|n| n as f32), r.frames.get()),
                Sampling::Inferred(r) => {
                    let d = domains.get(&(key, args.map(|p| a.term(p).key())))?;
                    // Prior for a distinct frame-wide predicate, until measured
                    // pose frequencies are available. Shared readers retain
                    // only guards required by every path to this application.
                    let frames = r.frames.get() >> d.uniform_guards.min(31);
                    (d.grid, d.span, frames)
                }
            };
            let [w, h] = grid.map(|n| n as usize);
            assert!(w > 0 && h > 0, "empty sampling domain");
            if frames <= 1 {
                return None;
            }
            let local = KernelStore::resolve(key)
                .expect("unresolved application")
                .linked();
            if varying.iter().any(|u| local.uniforms().contains(&u.decl()))
                || local
                    .buffers()
                    .iter()
                    .any(|b| !field.buffer_data().any(|(id, _)| id == b.id))
                || !args.iter().any(|&arg| {
                    a.at(arg).descendants().any(|n| match *n {
                        ExprData::Uniform(id) => {
                            varying.iter().any(|u| u.decl() == *a.uniform_decl(id))
                        }
                        _ => false,
                    })
                })
            {
                return None;
            }
            let mut body = ExprArena::new();
            let r = body.splice_term(local.term());
            let v = pixelflow_ir::variance::table(body.dag())[body.at(r)];
            let spatial = Spatial::of(v)?;
            let grid = spatial.project(grid, 1);
            let span = spatial.project(span, 1.);
            if !continuous(&body, r)
                || body
                    .nodes()
                    .any(|(_, n)| matches!(n, ExprNode::Param(_) | ExprNode::Placeholder(_)))
            {
                return None;
            }
            let cost: usize = body
                .nodes()
                .map(|(id, _)| body.kind(id).default_cost())
                .sum();
            // The extractor prices opaque calls across the drawable. Normalize
            // one setup charge over the pixels that can actually use this grid.
            let area = u128::from(extent[0]) * u128::from(extent[1]);
            let samples = u128::from(grid[0]) * u128::from(grid[1]);
            let demanded = match sampling {
                Sampling::Fixed(_) => area,
                Sampling::Inferred(_) => area.min(w as u128 * h as u128),
            };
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
                .or_insert_with(|| {
                    let body = local
                        .at(scaled(0, 1. / scale(0)), scaled(1, 1. / scale(1)))
                        .linked();
                    (DiscreteParam::new(grid), body, grid)
                });
            let half = Kernel::constant(0.5);
            let [x, y] = spatial.project(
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
        if arena.nodes().any(|(id, _)| arena.kind(id) == OpKind::Dwrt) {
            return Self {
                field,
                arena,
                root,
                candidates: Vec::new(),
            };
        }
        let spatial = pixelflow_ir::variance::table(arena.dag());
        let mut dynamic = vec![false; arena.len()];
        let mut readers = vec![0; arena.len()];
        let mut boundary = vec![false; arena.len()];
        boundary[root.0 as usize] = true;
        for (id, node) in arena.nodes() {
            let varying = match node {
                ExprNode::Uniform(_) | ExprNode::Param(_) | ExprNode::Placeholder(_) => true,
                ExprNode::Buffer(b) => !field
                    .buffer_data()
                    .any(|(key, _)| key == arena.buffer_decl(b).id),
                _ => arena.children(id).any(|c| dynamic[c.0 as usize]),
            };
            dynamic[id.0 as usize] = varying;
            for c in arena.children(id) {
                readers[c.0 as usize] += 1;
                // A static expression can also cross a spatial boundary:
                // f(x) + g(y) needs only the two independent factors.
                // A conversion to an integer ends a continuous field even
                // when the entire consumer is static.
                boundary[c.0 as usize] |= varying
                    || matches!(node, ExprNode::Unary(OpKind::TruncToInt, _))
                    || spatial[arena.at(c)] != spatial[arena.at(id)];
            }
        }
        let mut candidates = Vec::new();
        let mut frontier = Vec::new();
        for (id, _) in arena.nodes() {
            let i = id.0 as usize;
            if dynamic[i] || !boundary[i] {
                continue;
            }
            let Some(axes) = Spatial::of(spatial[arena.at(id)]) else {
                continue;
            };
            let op = arena.kind(id);
            if op.is_bitwise_domain() {
                continue;
            }
            // A blend can read both b and (a - b). Once b qualifies on its
            // own, the difference saves only the subtraction. Walk in DAG
            // order so a shared input is offered before its consumers.
            let cost = reachable(&arena, id, &frontier)
                .into_iter()
                .map(|n| arena.kind(n).default_cost())
                .sum();
            if cost > read_price() {
                frontier.push(id);
            }
            candidates.push(Candidate {
                id,
                spatial: axes,
                op,
                cost,
                readers: readers[i],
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
            .nodes()
            .map(|(id, _)| self.arena.kind(id).default_cost())
            .sum();
        let none = &self.candidates[..0];
        if area == 0 || self.candidates.is_empty() {
            return (none, total);
        }
        let price = read_price();
        let mut best = 0;
        let mut count = 0;
        let mut cuts = Vec::new();
        let mut reserved = 0;
        for c in &self.candidates {
            let [cols, rows] = c.grid([w, h]);
            reserved += u64::from(cols) * u64::from(rows);
            if c.cost <= price || reserved > EXACT_INDICES {
                break;
            }
            cuts.push(c.id);
            let rest = reachable(&self.arena, self.root, &cuts);
            let remaining: usize = rest
                .iter()
                .map(|&id| self.arena.kind(id).default_cost())
                .sum();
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
            || self.arena.nodes().any(|(id, _)| {
                matches!(
                    self.arena.kind(id),
                    OpKind::Dwrt | OpKind::Reduce | OpKind::RawGather
                )
            })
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
            let mut arena = ExprArena::new();
            for &decl in self.arena.uniforms() {
                if decl.id != key {
                    arena.declare_uniform(decl);
                }
            }
            let value = arena.push_const(param.default_value());
            let replacements: Vec<_> = body
                .nodes()
                .filter_map(|(id, node)| match node {
                    ExprNode::Uniform(slot) if body.uniform_decl(slot).id == key => {
                        Some((id, value))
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
                sample: param.default_value().to_bits(),
            };
            winner = Some((guard, specialized));
        }
        Ok(winner)
    }

    /// Cache the chosen values in a float atlas per spatial projection. Only valid
    /// for the final pixel-center traversal at this extent.
    #[must_use]
    pub fn pixel_program(&self, extent: [u32; 2]) -> Kernel {
        let chosen = self.selected(extent);
        if chosen.is_empty() {
            return self.field.clone();
        }
        let mut atlases = alloc::collections::BTreeMap::new();
        let field = self.replace_planes(chosen, |_, candidate| {
            let axes = candidate.spatial;
            let grid = candidate.grid(extent);
            let (table, offset) = atlases.entry(axes).or_insert_with(|| {
                let group: Vec<_> = chosen.iter().filter(|c| c.spatial == axes).collect();
                (self.bake_atlas(&group, grid), 0u32)
            });
            let [x, y] = axes.project([Kernel::x(), Kernel::y()], Kernel::constant(0.));
            let read = table.at(x, y.add(&Kernel::constant(*offset as f32)));
            *offset += grid[1];
            read
        });
        atlases
            .values()
            .fold(field, |field, (table, _)| carry(field, table))
    }

    fn bake_atlas(&self, chosen: &[&Candidate], extent: [u32; 2]) -> Kernel {
        let lattice = super::Lattice::new(extent);
        let [w, h] = extent.map(|n| n as usize);
        extern crate std;
        let size = w.checked_mul(h).expect("plane size overflow");
        let mut planes = vec![0.; size.checked_mul(chosen.len()).expect("atlas size overflow")];
        let bake = |candidates: &[&Candidate], output: &mut [f32]| {
            for (candidate, plane) in candidates.iter().zip(output.chunks_exact_mut(size)) {
                let field = self.fragment(candidate);
                plane.copy_from_slice(lattice.bake_pixels(&field).buffer());
            }
        };
        if chosen.len() == 1 {
            bake(chosen, &mut planes);
        } else {
            let workers = std::thread::available_parallelism()
                .expect("bake worker count")
                .get();
            let batch = chosen.len().div_ceil(workers);
            std::thread::scope(|scope| {
                let mut jobs = chosen.chunks(batch).zip(planes.chunks_mut(batch * size));
                let (first, output) = jobs.next().expect("nonempty atlas");
                for (group, dest) in jobs {
                    let bake = &bake;
                    scope.spawn(move || bake(group, dest));
                }
                bake(first, output);
            });
        }
        super::DiscreteManifold::new(planes, w, h * chosen.len()).kernel()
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
        let field = self.replace_planes(self.selected(extent), |_, candidate| {
            let grid = candidate.grid(extent);
            let param = super::manifold::DiscreteParam::new(grid);
            let body = self.fragment(candidate);
            decisions.planes.push(body.term().key());
            decisions.recipes.push((param, body, grid));
            let [x, y] = candidate
                .spatial
                .project([Kernel::x(), Kernel::y()], Kernel::constant(0.));
            param.nearest().at(x, y).linked()
        });
        (field, decisions)
    }

    fn replace_planes(
        &self,
        chosen: &[Candidate],
        mut sample: impl FnMut(usize, &Candidate) -> Kernel,
    ) -> Kernel {
        if chosen.is_empty() {
            return self.field.clone();
        }
        let mut out = ExprArena::new();
        for &decl in self.arena.uniforms() {
            out.declare_uniform(decl);
        }
        let mut replacements = Vec::new();
        for (i, c) in chosen.iter().enumerate() {
            replacements.push((c.id, out.splice_term(sample(i, c).term())));
        }
        self.keep_applications(&mut out, &mut replacements);
        let root = out.splice_replacing(&self.arena, self.root, &replacements);
        carry(Kernel::from_parts(out, root), self.field)
    }
    // Discovery sees through applications. Restore the original call wherever
    // doing so cannot reintroduce a subtree replaced by a plane read.
    fn keep_applications(&self, out: &mut ExprArena, cuts: &mut Vec<(ExprId, ExprId)>) {
        if !self.field.root().names_a_kernel() {
            return;
        }
        let mut source = ExprArena::new();
        source.splice_term(self.field.term());
        let mut crosses = vec![false; self.arena.len()];
        for &(id, _) in cuts.iter() {
            crosses[id.0 as usize] = true;
        }
        for (id, _) in self.arena.nodes() {
            crosses[id.0 as usize] |= self.arena.children(id).any(|c| crosses[c.0 as usize]);
        }
        let mut index = self.arena.clone();
        let mut expanded = source.clone();
        for (id, n) in source.nodes() {
            if !matches!(n, ExprNode::Apply(..) | ExprNode::Ref(_)) {
                continue;
            }
            let r = pixelflow_ir::passes::expand_refs(&mut expanded, id);
            let key = index.splice_term(expanded.term(r));
            // Expansion can discard an unused argument entirely.
            if crosses.get(key.0 as usize) == Some(&false) {
                cuts.push((key, out.splice_term(source.term(id))));
                crosses[key.0 as usize] = true;
            }
        }
    }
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
        let ExprData::Apply(key) = *moving.root() else {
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
                .any(|n| matches!(*n, ExprData::Apply(k) if k == key))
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
        assert_eq!(cached.linked().buffers().len(), 1);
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
