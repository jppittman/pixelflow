//! Discover static subexpressions on the final pixel grid.
use alloc::{vec, vec::Vec};
use pixelflow_ir::{
    ExprArena, ExprData, ExprId, ExprNode, Kernel, OpKind, variance::compute_arena_variance,
};

// Allow for addressing, cache misses and guards in addition to the gather.
const PLANE_COST: usize = 10 * OpKind::Gather.default_cost();

/// A static two-dimensional expression read by the frame program.
#[derive(Debug)]
pub struct Candidate {
    /// Node in the linked arena.
    id: ExprId,
    /// Outermost operation.
    pub op: OpKind,
    /// Distinct operator cost up to independently profitable static inputs.
    pub cost: usize,
    /// Incoming operand edges in the shared graph.
    pub readers: usize,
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

mod domain;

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

/// Application decisions surviving extraction.
#[derive(Default)]
pub struct Decisions {
    /// Distinct sites considered, including nested applications.
    pub calls: usize,
    /// Exact sites linked after extraction.
    pub retained: usize,
    /// Sites using a sampled implementation.
    pub sampled: usize,
    /// Distinct local planes allocated.
    pub planes: Vec<pixelflow_ir::KernelKey>,
}

impl<'a> Plan<'a> {
    /// Extract before coordinate substitution erases application boundaries.
    /// The caller grants the sampling contract and names every changing input.
    /// Other uniforms are fixed at their defaults. Only selected planes bake.
    /// Returns the residual field and the names that acquired storage.
    ///
    /// # Errors
    /// Propagates a refusal to admit the scheduling graph.
    pub fn repeated(
        field: &Kernel,
        extent: [u32; 2],
        varying: &[pixelflow_ir::Uniform],
        sampling: impl Into<Sampling>,
    ) -> Result<(Kernel, Decisions), pixelflow_search::runtime::OptimizationError> {
        use super::manifold::{Manifold, PlaneRegion};
        use alloc::collections::BTreeMap;
        use pixelflow_ir::KernelStore;
        use pixelflow_ir::arena::BufferIdentity;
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
            if !v.depends_on_x()
                || !v.depends_on_y()
                || v.depends_on_binder()
                || !continuous(&body, r)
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
            let samples = (w * h) as u128;
            let demanded = match sampling {
                Sampling::Fixed(_) => area,
                Sampling::Inferred(_) => area.min(samples),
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
                    (BufferIdentity::mint(), body, grid)
                });
            let half = Kernel::constant(0.5);
            let read = super::BilinearSampler::kernel_for(*param, grid[0], grid[1])
                .at(
                    scaled(0, scale(0)).sub(&half),
                    scaled(1, scale(1)).sub(&half),
                )
                .linked();
            Some(Bake { read, setup })
        })?;
        let mut decisions = Decisions {
            calls: chosen.calls,
            retained: chosen.held,
            sampled: chosen.sampled.len(),
            planes: vec![],
        };
        let mut result = carry(
            Kernel::from_parts(chosen.plan.arena, chosen.plan.root),
            field,
        );
        for ((key, _, _), (param, body, grid)) in planes {
            if !result.buffers().iter().any(|d| param == d.id) {
                continue;
            }
            let [w, h] = grid.map(|n| n as usize);
            let mut samples = vec![0.; w * h];
            let body = carry(body, field);
            Manifold::compile(&body, grid).bind(&[]).collapse_rows(
                PlaneRegion::rows(w, 0, h),
                &mut samples,
                w,
            );
            result = result.with_buffer_data(param, samples.into());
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
        let spatial = compute_arena_variance(&arena);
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
                boundary[c.0 as usize] |= varying;
            }
        }
        let mut candidates = Vec::new();
        let mut inputs = Vec::new();
        for (id, _) in arena.nodes() {
            let i = id.0 as usize;
            let v = spatial[i];
            if dynamic[i]
                || !boundary[i]
                || v.depends_on_binder()
                || !v.depends_on_x()
                || !v.depends_on_y()
            {
                continue;
            }
            let op = arena.kind(id);
            if op.is_bitwise_domain() {
                continue;
            }
            // In topological order a shared input can already be a useful
            // plane. A cheap transform of it cannot save that work again.
            let cost = reachable(&arena, id, &inputs)
                .into_iter()
                .map(|n| arena.kind(n).default_cost())
                .sum();
            if cost > PLANE_COST {
                inputs.push(id);
            }
            candidates.push(Candidate {
                id,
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
    pub fn selected(&self, [w, h]: [u32; 2]) -> &[Candidate] {
        const EXACT_INDICES: u64 = 1 << 24;
        let area = u64::from(w) * u64::from(h);
        let none = &self.candidates[..0];
        if area == 0 || self.candidates.is_empty() {
            return none;
        }
        let mut best = 0;
        let mut count = 0;
        let mut cuts = Vec::new();
        let total: usize = self
            .arena
            .nodes()
            .map(|(id, _)| self.arena.kind(id).default_cost())
            .sum();
        for c in &self.candidates {
            if c.cost <= PLANE_COST || cuts.len() as u64 >= EXACT_INDICES / area {
                break;
            }
            cuts.push(c.id);
            let rest = reachable(&self.arena, self.root, &cuts);
            let remaining: usize = rest
                .iter()
                .map(|&id| self.arena.kind(id).default_cost())
                .sum();
            let saving = total.saturating_sub(remaining + PLANE_COST * cuts.len());
            if saving > best {
                count = cuts.len();
                best = saving;
            }
        }
        &self.candidates[..count]
    }

    /// Cache the chosen values once in a shared float atlas. Only valid
    /// for the final pixel-center traversal at this extent.
    #[must_use]
    pub fn pixel_program(&self, extent: [u32; 2]) -> Kernel {
        let chosen = self.selected(extent);
        if chosen.is_empty() {
            return self.field.clone();
        }
        let lattice = super::Lattice::new(extent);
        let [w, h] = extent.map(|n| n as usize);
        let mut planes = Vec::with_capacity(w * h * chosen.len());
        for candidate in chosen {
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
            let field = carry(Kernel::from_parts(fragment, root), self.field);
            planes.extend_from_slice(lattice.bake_pixels(&field).buffer());
        }
        let table = super::DiscreteManifold::new(planes, w, h * chosen.len()).kernel();
        let mut out = ExprArena::new();
        for &decl in self.arena.uniforms() {
            out.declare_uniform(decl);
        }
        let mut replacements = Vec::new();
        for (i, c) in chosen.iter().enumerate() {
            let sample = table.at(
                Kernel::x(),
                Kernel::y().add(&Kernel::constant((i * h) as f32)),
            );
            replacements.push((c.id, out.splice_term(sample.term())));
        }
        self.keep_applications(&mut out, &mut replacements);
        let root = out.splice_replacing(&self.arena, self.root, &replacements);
        carry(carry(Kernel::from_parts(out, root), self.field), &table)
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
        let open =
            crate::DiscreteManifold::kernel_for(pixelflow_ir::arena::BufferIdentity::mint(), 4, 4);
        assert_eq!(count(&expensive(open).at(&x, &y), 120, &[angle]), 0);
        assert_eq!(count(&art.dx().at(&x, &y), 120, &[angle]), 0);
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
            program.bind(&[]).with_uniforms(&block).collapse_rows(
                PlaneRegion::rows(17, 0, 3),
                &mut out,
                17,
            );
            out
        };
        for t in [-1., 2.] {
            for (a, b) in render(&field, t).into_iter().zip(render(&cached, t)) {
                assert!((a - b).abs() < 1e-5, "{a} vs {b}");
            }
        }
    }
}
