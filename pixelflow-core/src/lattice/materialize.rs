//! Discover reusable expressions on the final grid and on local sampling grids.
use super::manifold::Reuse;
use crate::{Kernel, Uniform};
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::sync::Arc;
use alloc::{vec, vec::Vec};
pub use pixelflow_codegen::{configured_frame_model, platform_frame_model};
pub use pixelflow_search::egraph::decision::SearchModel;

pub use pixelflow_ir::operations::OperationMatrix;
use pixelflow_ir::{ExprArena, ExprData, ExprId, KernelKey, KernelRef, Node, OpKind, Variance};
pub use pixelflow_search::runtime::tiles::{
    BindingGuard, Candidate, Estimate, Order, Quote,
    cache_cost::{COLUMNS, CacheModel, DecisionMatrix, Inputs, Scores, Weights},
};
use pixelflow_search::runtime::tiles::{FrameInput, FramePrices, Frontier};
pub use pixelflow_search::runtime::tiles::{Frequencies, operation_matrix};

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

mod body;
pub(super) mod domain;
mod indices;
pub use indices::{TableLayout, Tables};
pub use pixelflow_search::runtime::tiles::Domains;
pub(super) mod window;

/// Permission to filter bounded continuous applications at drawable density.
#[derive(Clone, Copy, Debug)]
pub struct Automatic {
    /// Expected frames between changes to the captured artwork.
    pub frames: core::num::NonZeroU32,
}

/// Reconstruction policy at a scene boundary.
#[derive(Clone, Copy)]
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
// A conditional inherits the types of its two results, not its predicate. A
// body that holds a word is a function of bit patterns and not of the plane,
// whatever real it makes of them. The words are found where they begin, which
// is one of three places: every other op that yields a word takes one. How a
// word leaves is no guide, because `Bits::into_kernel` hands it on as a real
// with no conversion to see.
fn continuous(a: &ExprArena, r: ExprId) -> bool {
    let begins_a_word = |n: Node<'_, ExprData>| {
        matches!(
            n.get(),
            ExprData::Op(OpKind::Bits | OpKind::TruncToInt)
                | ExprData::Const(pixelflow_ir::Lit::Int(_))
        )
    };
    if a.dag().iter().any(begins_a_word) {
        return false;
    }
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

/// The kernels whose result reaches the bits of a word somewhere in `field`,
/// or in a kernel it calls: an interpolated real has other bits, so no such
/// call is resampled.
///
/// A value reaches a word if a `Bits` is above it, if it is an argument of a
/// callee that reads words, or if it is in the body of a callee whose own
/// result does. That is more than the values whose bits are certainly read,
/// and errs toward exact evaluation.
fn read_as_words(field: &Kernel) -> BTreeSet<KernelKey> {
    let mut read = BTreeSet::new();
    let mut holds = BTreeMap::new();
    let mut seen = BTreeSet::new();
    let mut pending = vec![(field.clone(), false)];
    while let Some((kernel, result_is_word)) = pending.pop() {
        let mut word = kernel.dag().side_table(result_is_word);
        // Parents first: what is above a node is settled before the node.
        for n in kernel.dag().iter().rev() {
            let mut above_word = word[n] || matches!(n.get(), ExprData::Op(OpKind::Bits));
            if let ExprData::Apply(callee) | ExprData::Ref(callee) = n.get() {
                if word[n] {
                    read.insert(callee.key());
                }
                if seen.insert((callee.key(), word[n])) {
                    pending.push((callee.kernel().clone(), word[n]));
                }
                above_word |= holds_a_word_read(callee, &mut holds);
            }
            if above_word {
                for &kid in &*n.kids() {
                    word[kid] = true;
                }
            }
        }
    }
    read
}

/// Whether `callee`, or a kernel it calls, reads a real as a word. `known` is
/// the answer for each kernel already asked about.
fn holds_a_word_read(callee: &KernelRef, known: &mut BTreeMap<KernelKey, bool>) -> bool {
    if let Some(&answer) = known.get(&callee.key()) {
        return answer;
    }
    let answer = callee.kernel().dag().iter().any(|n| match n.get() {
        ExprData::Op(OpKind::Bits) => true,
        ExprData::Apply(inner) | ExprData::Ref(inner) => holds_a_word_read(inner, known),
        _ => false,
    });
    known.insert(callee.key(), answer);
    answer
}

/// Spatial and temporal domain, binding contract and costs for one frame.
#[derive(Clone, Copy)]
pub struct Frame<'a> {
    /// Output extent.
    pub extent: [u32; 2],
    /// Uniforms that can change between calls.
    pub varying: &'a [Uniform],
    /// Authorized reconstruction, if any.
    pub sampling: Option<Sampling>,
    /// Expected uses of a prepared frame.
    pub frames: core::num::NonZeroU32,
    /// Physical domains available to this backend.
    pub domains: Domains,
    /// Prices and search policy shared by all candidates.
    pub model: &'a SearchModel,
}

enum Placement {
    Filtered,
    Frame,
    Guarded,
}

/// The selected frame and any cheaper guarded specialization.
pub type FrameSelection = (
    (Kernel, Decisions),
    Option<(BindingGuard, Kernel, Decisions)>,
);
type PlacementResult = (Kernel, Decisions, u128, Vec<(BindingGuard, Kernel)>);

/// Static sampling choices for a field on the pixel-center lattice.
pub struct Plan<'a>(Frontier<'a>);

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
    indices: Vec<(pixelflow_ir::arena::BufferDecl, Kernel)>,
    baked: Vec<pixelflow_search::runtime::tiles::BakedCells>,
    updates:
        BTreeMap<pixelflow_ir::arena::BufferIdentity, pixelflow_search::runtime::tiles::CellUpdate>,
    persistent:
        BTreeMap<pixelflow_ir::arena::BufferIdentity, pixelflow_search::runtime::tiles::Persistent>,
    // Only local reconstruction recipes extend the edge of the domain.
    filtered_recipes: usize,
    model: Arc<SearchModel>,
    /// Distinct selected planes, in recipe order.
    pub planes: Vec<pixelflow_ir::KernelKey>,
}

impl Decisions {
    /// Transfer the selected producers into a build-local scene image.
    #[must_use]
    pub fn into_recipes(self) -> Vec<(super::manifold::DiscreteParam, Kernel, [u32; 2])> {
        assert!(
            self.indices.is_empty(),
            "use the frame binder for indexed plans"
        );
        self.recipes
    }

    /// Reserve fresh destinations with no samples published. Explicit
    /// preparation keeps independent instances cold even for the same plan.
    #[must_use]
    pub fn prepare(&self) -> super::manifold::PlaneCache {
        self.prepare_with(None)
    }

    /// Prepare a scene, sharing compatible immutable storage that is still
    /// live on this compilation thread. Slots remain local to this program.
    /// Actual sampling is always demand driven.
    #[must_use]
    pub fn prepare_shared(&self) -> super::manifold::PlaneCache {
        self.prepare_with(Some(Reuse::Platform(&self.model)))
    }

    /// Compile spatial producers with the policy that priced this plan.
    /// Reuse is local to the plan so another trial cannot supply its code
    /// or start this trial with populated planes.
    #[must_use]
    pub fn prepare_shared_with_search(&self) -> super::manifold::PlaneCache {
        self.prepare_with(Some(Reuse::Scheduled(&self.model)))
    }

    fn prepare_with(&self, model: Option<Reuse<'_>>) -> super::manifold::PlaneCache {
        use super::manifold::{PlaneCache, Source};
        let (exact, filtered) = self
            .recipes
            .split_at(self.recipes.len() - self.filtered_recipes);
        let rows = PlaneCache::planned(exact, Source::Rows, model);
        if filtered.is_empty() {
            return rows;
        }
        let bounded = PlaneCache::planned(filtered, Source::Bounded, model);
        if exact.is_empty() {
            bounded
        } else {
            bounded.sharing(&rows)
        }
    }

    /// The arguments the selected planes read when they bake, which the
    /// residual field need not.
    pub fn uniforms(&self) -> impl Iterator<Item = &pixelflow_ir::arena::UniformDecl> {
        self.recipes
            .iter()
            .map(|(_, body, _)| body)
            .chain(self.indices.iter().map(|(_, body)| body))
            .flat_map(|body| &body.link_signature().expanded.uniforms)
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
        varying: &[Uniform],
        sampling: impl Into<Sampling>,
    ) -> Result<(Kernel, Decisions), pixelflow_search::runtime::OptimizationError> {
        Self::repeated_with_search(field, extent, varying, sampling, SearchModel::production())
    }

    /// Price the same legal local reconstructions with caller-supplied weights.
    /// The sampling contract, bindings and guards are independent of price.
    ///
    /// # Errors
    /// Propagates a refusal to admit the scheduling graph.
    pub fn repeated_with_model(
        field: &Kernel,
        extent: [u32; 2],
        varying: &[Uniform],
        sampling: impl Into<Sampling>,
        model: CacheModel,
    ) -> Result<(Kernel, Decisions), pixelflow_search::runtime::OptimizationError> {
        Self::repeated_with_search(
            field,
            extent,
            varying,
            sampling,
            &SearchModel {
                calls: model,
                ..SearchModel::default()
            },
        )
    }

    /// Price expression search, producer work and reuse under the same policy.
    /// Sampling permission still comes from the caller.
    ///
    /// # Errors
    /// Propagates optimization refusals and derivative lowering errors.
    pub fn repeated_with_search(
        field: &Kernel,
        extent: [u32; 2],
        varying: &[Uniform],
        sampling: impl Into<Sampling>,
        model: &SearchModel,
    ) -> Result<(Kernel, Decisions), pixelflow_search::runtime::OptimizationError> {
        let sampling = sampling.into();
        let frames = match sampling {
            Sampling::Fixed(r) => r.frames,
            Sampling::Inferred(r) => r.frames,
        };
        let (result, decisions, _, _) = Self::placement(
            field,
            crate::lattice::materialize::Frame {
                extent,
                varying,
                sampling: Some(sampling),
                frames,
                model,
                domains: Domains::Spatial,
            },
            Placement::Filtered,
        )?;
        Ok((result, decisions))
    }

    /// Extract on the storage domains supported by this binding contract.
    /// An index-capable client must attach the tables to each frame.
    ///
    /// # Errors
    /// Propagates admission and derivative lowering errors.
    pub fn frame(
        field: &Kernel,
        frame: Frame<'_>,
    ) -> Result<FrameSelection, pixelflow_search::runtime::OptimizationError> {
        let (kernel, decisions, mut best, guards) =
            Self::placement(field, frame, Placement::Frame)?;
        let mut selected = None;
        for (guard, body) in guards {
            let (residual, choices, price, _) = Self::placement(&body, frame, Placement::Guarded)?;
            // A binding can collapse the entire costly expression. Such a
            // residual competes at its extracted price even with zero tables.
            if price < best {
                let mut choices = choices;
                choices.model = Arc::clone(&decisions.model);
                selected = Some((guard, residual, choices));
                best = price;
            }
        }
        // Defer evaluation until both the general and guarded competitions
        // have finished. Discarded variants must not compile producers.
        Ok((
            decisions.bake(kernel),
            selected.map(|(guard, k, d)| {
                let (k, d) = d.bake(k);
                (guard, k, d)
            }),
        ))
    }

    fn placement(
        field: &Kernel,
        Frame {
            extent,
            varying,
            sampling: contract,
            frames,
            model,
            domains: storage,
        }: Frame<'_>,
        mode: Placement,
    ) -> Result<PlacementResult, pixelflow_search::runtime::OptimizationError> {
        let exact = !matches!(mode, Placement::Filtered);
        let guards = matches!(mode, Placement::Frame);
        use super::manifold::DiscreteParam;
        use pixelflow_search::runtime::tiles::{
            Bake, FrameRead, LinkedCall, LinkedFrame, tabulation_cost_with_search,
        };
        assert!(!extent.contains(&0), "empty drawable");
        // Physical offers and their guards must refer to one certified
        // implementation. Never add a precision choice to an exact class.
        let resolved;
        let field = if field.term().has_precision() {
            resolved = if exact && matches!(storage, Domains::WithIndices | Domains::Paged(_)) {
                pixelflow_search::runtime::resolve_frame_precision(
                    field,
                    FramePrices {
                        extent,
                        frames,
                        model,
                    },
                )?
            } else {
                pixelflow_search::runtime::resolve_precision(field, extent, model)?
            };
            &resolved
        } else {
            field
        };
        // Lower open `Dwrt` nodes (outside `Apply` boundaries) before planning
        // caches so sibling symbolic derivatives (`DX`/`DY`, `aa`, `curl`) do
        // not disable `include_svg!` / `Kernel::by_ref` caching for the scene.
        let eligible = |linked: &Kernel| {
            !linked
                .root()
                .descendants()
                .any(|n| matches!(*n, ExprData::Op(OpKind::Dwrt | OpKind::RawGather)))
        };
        let lowered_owner;
        let (field, supported) = if field
            .root()
            .descendants()
            .any(|n| matches!(*n, ExprData::Op(OpKind::Dwrt)))
        {
            let mut arena = ExprArena::new();
            let r = arena.splice_term(field.term());
            let r = pixelflow_ir::passes::link_derivative_operands(&mut arena, r);
            let new_root = pixelflow_ir::passes::lower_dwrt(&mut arena, r)
                .map_err(pixelflow_search::runtime::OptimizationError::Derivative)?;
            let (owner, supported) =
                Kernel::from_parts(arena, new_root).inspect_reachable_from(field, eligible);
            lowered_owner = owner;
            (&lowered_owner, supported)
        } else {
            (field, true)
        };

        let mut planes = BTreeMap::new();
        let mut facts = BTreeMap::new();
        let allowed =
            contract.is_some() && supported && !varying.is_empty() && field.root().names_a_kernel();
        let prices = FramePrices {
            extent,
            frames,
            model,
        };
        let mut collect = |a: &ExprArena, root: ExprId, sites: &[LinkedCall]| {
            let sampling = contract.expect("sampling permission");
            if a.at(root)
                .descendants()
                .any(|n| matches!(n.get(), ExprData::Op(OpKind::Dwrt | OpKind::RawGather)))
            {
                return vec![];
            }
            let domains = match sampling {
                Sampling::Inferred(_) => domain::infer(a, root, sites),
                Sampling::Fixed(_) => BTreeMap::new(),
            };
            let words = read_as_words(field);
            let displaced = if matches!(sampling, Sampling::Inferred(_)) {
                LinkedFrame {
                    arena: a,
                    root,
                    calls: sites,
                }
                .displaced(extent, body::factor)
            } else {
                Vec::new()
            };
            let mut offer = |site: &LinkedCall, signed: Option<[[i64; 2]; 2]>| {
                let (callee, args) = (&site.callee, site.args);
                let key = callee.key();
                if words.contains(&key) {
                    return None;
                }
                // Tabulation legality belongs to a definition. The projection and
                // the footprint below are evaluated separately for each site.
                let (local, v) = facts
                    .entry(key)
                    .or_insert_with(|| {
                        let linked = callee.kernel().linked();
                        // A projection of a record keeps the record ABI, including
                        // uniforms used only by other fields. A producer owns just
                        // the inputs reachable from its root.
                        let mut source = ExprArena::new();
                        let r = source.splice_term(linked.term());
                        let mut body = ExprArena::new();
                        let r = body.splice(&source, r);
                        if !continuous(&body, r) {
                            return None;
                        }
                        let local =
                            Kernel::from_parts(body, r).with_reachable_buffers_from(&linked);
                        let v = callee.variance();
                        if !matches!(v, Variance::X | Variance::Y | Variance::COORDS)
                            || local.uniforms().iter().any(|decl| {
                                decl.default.is_none()
                                    || varying.iter().any(|u| u.identity() == decl.id)
                            })
                            || local
                                .buffers()
                                .iter()
                                .any(|b| !field.buffer_data().any(|(id, _)| id == b.id))
                            || local.root().descendants().any(|n| {
                                matches!(*n, ExprData::Param(_) | ExprData::Placeholder(_))
                            })
                        {
                            return None;
                        }
                        Some((local, v))
                    })
                    .as_ref()?;
                let v = *v;
                let used = v.project_coordinates(args.map(Some), None);
                let moves = used.into_iter().flatten().any(|arg| {
                    a.at(arg).descendants().any(|n| match *n {
                        ExprData::Uniform(id) => {
                            varying.iter().any(|u| u.decl() == *a.uniform_decl(id))
                        }
                        _ => false,
                    })
                });
                if !moves {
                    return None;
                }
                let [w, h] = extent;
                let area = u128::from(w) * u128::from(h);
                let origin = signed.map_or([0., 0.], |bounds| bounds.map(|[lo, _]| lo as f32));
                let (grid, span, horizon, guards, demanded) = match sampling {
                    Sampling::Fixed(r) => {
                        assert!(!r.grid.contains(&0), "empty sampling domain");
                        let grid = v.project_coordinates(r.grid, 1);
                        (grid, grid.map(|n| n as f32), r.frames, 0, area)
                    }
                    Sampling::Inferred(policy) => {
                        let d = match signed {
                            Some(rect) => {
                                let grid = rect.map(|[lo, hi]| {
                                    u32::try_from(hi - lo + 1).expect("invalid signed grid")
                                });
                                if grid.iter().any(|n| *n > 16384) {
                                    return None;
                                }
                                domain::Domain {
                                    grid,
                                    span: grid.map(|n| n as f32),
                                    uniform_guards: 0,
                                }
                            }
                            None => domains
                                .get(&(key, args.map(|p| a.term(p).key())))?
                                .domain(v)?,
                        };
                        (
                            d.grid,
                            d.span,
                            policy.frames,
                            d.uniform_guards,
                            if signed.is_some() && v != Variance::COORDS {
                                // A single row still supplies every pixel through the moving map.
                                area
                            } else {
                                area.min(u128::from(d.grid[0]) * u128::from(d.grid[1]))
                            },
                        )
                    }
                };
                let placement = model.focused("placement", local.term());
                let frames = placement
                    .plane_horizon(horizon, guards, grid, demanded)?
                    .get();
                let scale = |i: usize| grid[i] as f32 / span[i];
                let scaled = |i: usize, factor: f32| {
                    let c = [Kernel::x(), Kernel::y()][i].clone();
                    if factor == 1. {
                        c
                    } else {
                        c.mul(&Kernel::constant(factor))
                    }
                };
                let (param, _, cost) = planes
                    .entry((key, grid, span.map(f32::to_bits), origin.map(f32::to_bits)))
                    .or_insert_with(|| {
                        let body = if signed.is_some() {
                            let shifted = local.at(
                                Kernel::x().add(&Kernel::constant(origin[0])),
                                Kernel::y().add(&Kernel::constant(origin[1])),
                            );
                            producer(&shifted, grid, span)
                        } else {
                            producer(local, grid, span)
                        };
                        let stores = u128::from(grid[0]) * u128::from(grid[1]);
                        let work = tabulation_cost_with_search(&body, grid, &placement);
                        let cost = placement.materialization_cost(Inputs::plane(work, stores));
                        (DiscreteParam::new(grid), body, cost)
                    });
                // Normalize the shared setup charge over the pixels that can
                // actually demand this grid. Never wrap an oversized price.
                let setup = cost
                    .checked_mul(area)
                    .expect("tabulation price exceeds u128")
                    .div_ceil(u128::from(frames) * demanded);
                let half = |i: usize| Kernel::constant(0.5 + origin[i]);
                let [x, y] = v.project_coordinates(
                    [
                        scaled(0, scale(0)).sub(&half(0)),
                        scaled(1, scale(1)).sub(&half(1)),
                    ],
                    Kernel::constant(0.),
                );
                let read = if signed.is_some() && v != Variance::COORDS {
                    // A degenerate axis has no second neighbor or interpolation.
                    let mut a = ExprArena::new();
                    let buf = a.declare_buffer(param.declaration());
                    let q = if v == Variance::X {
                        a.splice_term(x.term())
                    } else {
                        a.splice_term(y.term())
                    };
                    let i = a.push_unary(OpKind::Floor, q);
                    let one = a.push_const(1.);
                    let zero = a.push_const(0.);
                    let j = a.push_binary(OpKind::Add, i, one);
                    let frac = a.push_binary(OpKind::Sub, q, i);
                    let mut read = |i| {
                        if v == Variance::X {
                            a.push_gather(buf, i, zero)
                        } else {
                            a.push_gather(buf, zero, i)
                        }
                    };
                    let l = read(i);
                    let r = read(j);
                    let delta = a.push_binary(OpKind::Sub, r, l);
                    let correction = a.push_binary(OpKind::Mul, delta, frac);
                    let r = a.push_binary(OpKind::Add, l, correction);
                    Kernel::from_parts(a, r)
                } else {
                    param.bilinear().at(x, y).linked()
                };
                let agreement = signed.and_then(|bounds| body::agreement(local, bounds));
                Some((param.declaration(), read, setup, agreement))
            };
            let mut seen = BTreeSet::new();
            let mut out = Vec::new();
            for (site, signed) in sites
                .iter()
                .map(|s| (s, None))
                .chain(displaced.iter().map(|(s, b)| (s, Some(*b))))
            {
                if seen.contains(&site.result) {
                    continue;
                }
                if let Some((table, read, setup, agreement)) = offer(site, signed) {
                    let warp = |field: Kernel| {
                        let mut local = ExprArena::new();
                        let args = site.args.map(|p| local.splice(a, p));
                        let r = local.splice_term(field.term());
                        let r = local.warp(r, args);
                        let (local, r) = local.compact(r);
                        Kernel::from_parts(local, r)
                    };
                    let sample = warp(read);
                    let read = match agreement {
                        Some(mask) => FrameRead::guarded(
                            table,
                            Bake {
                                read: sample,
                                setup,
                            },
                            warp(mask),
                        ),
                        None => FrameRead::plane(table, sample, setup),
                    };
                    let Some(read) = read else { continue };
                    seen.insert(site.result);
                    out.push((site.result, read));
                }
            }
            out
        };
        let mut decisions = Decisions {
            model: Arc::new(model.clone()),
            ..Default::default()
        };
        let placement = Frontier::frame(
            FrameInput {
                field,
                params: match (guards, storage) {
                    (false, _) => &[],
                    (true, Domains::Paged(ids)) => {
                        let (args, camera) = varying.split_at(varying.len() - ids.len());
                        assert!(
                            camera.iter().map(|u| u.identity()).eq(ids),
                            "wrong schedule ABI"
                        );
                        args
                    }
                    (true, _) => varying,
                },
                collect: if allowed { Some(&mut collect) } else { None },
                exact_enabled: exact,
                domains: storage,
                varies: &|decl| {
                    !exact || contract.is_none() || varying.iter().any(|u| u.identity() == decl.id)
                },
            },
            prices,
            |body, grid| {
                let param = DiscreteParam::new(grid);
                decisions.planes.push(body.term().key());
                decisions.recipes.push((param, body, grid));
                param.nearest()
            },
        )?;
        decisions.indices = placement.indices;
        decisions.baked = placement.baked;
        decisions.updates = placement.updates;
        decisions.persistent = placement.persistent;
        decisions.calls = placement.calls;
        decisions.sampled = placement.filtered;
        decisions.retained = placement
            .residual
            .root()
            .descendants()
            .filter(|n| matches!(n.get(), ExprData::Ref(_) | ExprData::Apply(_)))
            .count();
        let result = placement.residual;
        // A selected read can be under a surviving named call. Its plane
        // belongs to the expanded ABI even when absent from the outer arena.
        let bound = &result.link_signature().expanded.buffers;
        for ((key, grid, _, _), (param, body, _)) in planes {
            if !bound.iter().any(|d| param.matches(d)) {
                continue;
            }
            decisions
                .recipes
                .push((param, body.with_reachable_buffers_from(field), grid));
            decisions.planes.push(key);
            decisions.filtered_recipes += 1;
        }
        Ok((result, decisions, placement.rank, placement.guards))
    }

    /// Static frontier, highest expected savings first.
    #[must_use]
    pub fn candidates(&self) -> &[Candidate] {
        self.0.candidates()
    }

    /// Analyze the linked graph, counting shared work once.
    #[must_use]
    pub fn discover(field: &'a Kernel) -> Self {
        Self(Frontier::discover(field))
    }

    /// Analyze the linked graph under an explicit policy and reuse horizon.
    #[must_use]
    pub fn for_frames(field: &'a Kernel, frames: core::num::NonZeroU32, model: CacheModel) -> Self {
        Self(Frontier::for_frames(field, frames, model))
    }

    /// Keep expression and cache prices together across guarded variants.
    #[must_use]
    pub fn with_search(
        field: &'a Kernel,
        frames: core::num::NonZeroU32,
        model: &SearchModel,
    ) -> Self {
        Self(Frontier::with_search(field, frames, model))
    }

    /// Measurements used to decide whether to restore unaffected names.
    #[must_use]
    pub fn boundary_inputs(&self) -> Option<Inputs> {
        self.0.boundary_inputs()
    }

    /// Total work of the best implementation. Compare this across
    /// equivalent expressions, including the combine and any shared work.
    #[must_use]
    pub fn estimate(&self, extent: [u32; 2]) -> Estimate {
        self.0.estimate(extent)
    }

    /// Prefix costs used by selection, in candidate order.
    #[must_use]
    pub fn quotes(&self, extent: [u32; 2]) -> Vec<Quote> {
        self.0.quotes(extent)
    }

    /// The static fields jointly worth caching at this extent.
    #[must_use]
    pub fn selected(&self, extent: [u32; 2]) -> &[Candidate] {
        self.0.selected(extent)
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
        params: &[Uniform],
    ) -> Result<Option<(BindingGuard, Kernel)>, pixelflow_search::runtime::OptimizationError> {
        Ok(self.temporal_field(extent, params)?.map(|(guard, k)| {
            (
                guard,
                Plan::with_search(&k, self.0.frames(), self.0.search()).pixel_program(extent),
            )
        }))
    }

    /// Choose a specialization but leave its cached dependencies unpopulated.
    /// The caller must check the returned guard before using the field.
    ///
    /// # Errors
    /// Propagates an admission failure from the runtime e-graph.
    pub fn temporal_field(
        &self,
        extent: [u32; 2],
        params: &[Uniform],
    ) -> Result<Option<(BindingGuard, Kernel)>, pixelflow_search::runtime::OptimizationError> {
        self.0.temporal_field(extent, params)
    }

    /// Fully populate selected planes for export or single-shot execution.
    #[must_use]
    pub fn pixel_program(&self, extent: [u32; 2]) -> Kernel {
        let (field, plan) = self.deferred_pixels(extent);
        plan.prepare().capture(&field)
    }

    /// Tag exact pixel-center intermediates for first use. Each selected
    /// field is independently demandable under its own frame predicate.
    #[must_use]
    pub fn deferred_pixels(&self, extent: [u32; 2]) -> (Kernel, Decisions) {
        self.deferred(extent, |_| true)
    }

    /// Prepare the residual for a repeated scene whose only changing inputs
    /// are `varying`. Substitute the other defaults in the same traversal as
    /// the selected plane reads. This leaves the plane choices unchanged.
    #[must_use]
    pub fn deferred_frame(&self, extent: [u32; 2], varying: &[Uniform]) -> (Kernel, Decisions) {
        self.deferred(extent, |decl| {
            varying.iter().any(|u| u.identity() == decl.id)
        })
    }

    fn deferred(
        &self,
        extent: [u32; 2],
        varies: impl Fn(&pixelflow_ir::arena::UniformDecl) -> bool,
    ) -> (Kernel, Decisions) {
        let mut decisions = Decisions {
            model: Arc::clone(self.0.search()),
            ..Decisions::default()
        };
        let residual = self.0.residual(extent, varies, |body, grid| {
            let param = super::manifold::DiscreteParam::new(grid);
            decisions.planes.push(body.term().key());
            decisions.recipes.push((param, body, grid));
            param.nearest()
        });
        (residual, decisions)
    }
}

/// The kernel that fills a plane of `grid` samples spanning `span` units of
/// `callee`'s own coordinates: the callee read at sample `(i, j)` of the
/// plane. The default scalar arguments carry its two sample spacings.
/// At one sample per unit both spacings are one.
///
/// One statement of the producer, read by the planner and by whatever
/// compiles a producer ahead of time, so linked code and the code the cache
/// asks for are the code of one kernel. Compiled at
/// [`producer_shapes`](super::manifold::producer_shapes)`(grid)`.
#[must_use]
pub fn producer(callee: &Kernel, grid: [u32; 2], span: [f32; 2]) -> Kernel {
    let axis = |i: usize| {
        let c = [Kernel::x(), Kernel::y()][i].clone();
        // Keep the planner's rounding order. Two independent scalar
        // slots let one compiled producer serve arbitrary densities.
        // Their defaults belong to this plane for its entire lifetime.
        let factor = 1. / (grid[i] as f32 / span[i]);
        // A full producer tile may extend past either edge. Repeat
        // the last valid center there so even a gather is in-domain.
        let last = Uniform::new(grid[i] as f32 - 0.5);
        c.min(&last.kernel()).mul(&Uniform::new(factor).kernel())
    };
    callee.linked().at(axis(0), axis(1)).linked()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Lattice, PlaneRegion};
    use pixelflow_ir::{ExprData, OpKind};

    #[test]
    fn unequal_plane_spacings_share_one_program_and_keep_independent_defaults() {
        let body = Kernel::x().add(&Kernel::y().mul(&Kernel::constant(8.)));
        let grid = [21, 18];
        let identity = producer(&body, grid, [21., 18.]);
        let scaled = producer(&body, grid, [42., 9.]);
        let a =
            pixelflow_codegen::jit_cache::compile(&identity, pixelflow_ir::LatticeShape::new(grid))
                .expect("unit spacing");
        let b =
            pixelflow_codegen::jit_cache::compile(&scaled, pixelflow_ir::LatticeShape::new(grid))
                .expect("two spacings");
        assert!(alloc::sync::Arc::ptr_eq(&a.kernel, &b.kernel));
        let first = crate::Manifold::compile(&identity, grid);
        let second = crate::Manifold::compile(&scaled, grid);
        assert_eq!(first.eval_at(3.5, 2.5), 23.5);
        assert_eq!(second.eval_at(3.5, 2.5), 17.);
        assert_eq!(first.eval_at(3.5, 2.5), 23.5);
    }

    fn expensive(input: Kernel) -> Kernel {
        (0..12).fold(input, |v, _| v.sin())
    }

    #[test]
    fn an_ordered_local_query_can_select_just_one_smooth_axis() {
        let t = Uniform::new(0.);
        let size = [32, 24];
        let x = Kernel::x();
        let y = Kernel::y();
        let u = x.sub(&Kernel::constant(16.)).add(&t.kernel().sin());
        let v = y
            .sub(&Kernel::constant(12.))
            .add(&u.mul(&Kernel::constant(0.2)).add(&t.kernel()).cos());
        let profile = expensive(x.mul(&Kernel::constant(0.01)));
        let label = expensive(y.mul(&Kernel::constant(0.01))).floor();
        let body = profile.add(&label);
        let field = body.at(&u, &v);
        let policy = |accept| {
            let model = SearchModel::default().with_fixed_focus(move |scope, probe| {
                if scope != "filtered" {
                    return Vec::new();
                }
                // The two candidates are the mixed addition and the smooth
                // branch. The floor's real inputs are ineligible even though
                // those inputs have the same depth and opcode as the profile.
                assert!(probe(&[0]).is_some());
                if probe(&[1]).is_none() {
                    assert!(probe(&[0; 12]).is_some());
                    // The first input of Mul is the moving argument, whose
                    // two ordered children survived application linking.
                    let mut input = [0; 14];
                    let first = probe(&input).expect("left operand");
                    input[13] = 1;
                    let second = probe(&input).expect("right operand");
                    assert_ne!(first, second, "lost the axis input ports");
                    return alloc::vec![(
                        ("calls.materialize", "read"),
                        if accept { 1 } else { 1_000_000 }
                    )];
                }
                alloc::vec![(("calls.materialize", "setup"), 1_000_000)]
            });
            let sampling = Automatic {
                frames: 120.try_into().unwrap(),
            };
            Plan::repeated_with_search(&field, size, &[t], sampling, &model).unwrap()
        };
        let (lowered, chosen) = policy(true);
        assert_eq!(chosen.filtered_recipes, 1);
        assert_eq!(chosen.sampled, 1);
        assert_eq!(chosen.recipes[0].2[1], 1);
        assert_eq!(policy(false).1.sampled, 0);
        let linked = lowered.linked();
        for label in linked
            .root()
            .descendants()
            .filter(|n| n.kind() == OpKind::Floor)
        {
            assert!(
                !label.descendants().any(|c| c.kind() == OpKind::Gather),
                "filtered result fed a label"
            );
        }
        assert_eq!(
            linked
                .root()
                .descendants()
                .filter(|n| n.kind() == OpKind::Gather)
                .count(),
            2
        );
        let cache = chosen.prepare();
        let lattice = Lattice::new(size);
        let programs = [
            lattice.compile(&field),
            lattice.compile(&lowered).with_cache(&cache),
        ];
        for value in [-3.25, 0., 2.1] {
            let [direct, sampled] = programs.each_ref().map(|p| {
                let mut block = p.block();
                block.set(t, value).unwrap();
                let mut out = vec![0.; 32 * 24];
                p.with_uniforms(&block)
                    .collapse_rows(PlaneRegion::rows(32, 0, 24), &mut out, 32);
                out
            });
            for (a, b) in direct.iter().zip(sampled) {
                assert!((a - b).abs() < 0.001, "profile and live floor {a} vs {b}");
            }
        }
    }

    #[test]
    fn a_guarded_body_is_an_actual_priced_option() {
        let t = Uniform::new(0.);
        let x = Kernel::x();
        let y = Kernel::y();
        let stripe = x.mul(&Kernel::constant(0.25)).floor();
        let local = expensive(stripe.add(&y.mul(&Kernel::constant(0.002))));
        let u = x.sub(&Kernel::constant(16.)).add(&t.kernel().sin());
        let v = y.sub(&Kernel::constant(12.)).add(&t.kernel().cos());
        let field = local.at(u, v);
        let size = [32, 24];
        let policy = |price| {
            let mut model = SearchModel::default();
            model.calls.materialize.read = price;
            model.calls.materialize.setup = price;
            let s = Automatic {
                frames: 120.try_into().unwrap(),
            };
            Plan::repeated_with_search(&field, size, &[t], s, &model).unwrap()
        };
        let (result, plan) = policy(0);
        assert_eq!(plan.filtered_recipes, 1);
        assert_eq!(plan.recipes[0].2.iter().filter(|&&n| n > 1).count(), 2);
        assert_eq!(policy(1_000_000).1.filtered_recipes, 0);
        let lattice = Lattice::new(size);
        let direct = lattice.compile(&field);
        let cached = lattice.compile(&result).with_cache(&plan.prepare());
        for phase in [0.2, 0.8, 2.5, 0.2] {
            let [a, b] = [&direct, &cached].map(|program| {
                let mut block = program.block();
                block.set(t, phase).unwrap();
                let mut data = vec![0.; 32 * 24];
                program.with_uniforms(&block).collapse_rows(
                    PlaneRegion::rows(32, 0, 24),
                    &mut data,
                    32,
                );
                data
            });
            for (lhs, rhs) in a.iter().zip(b) {
                assert!((lhs - rhs).abs() < 0.001, "seam {lhs} vs {rhs}");
            }
        }
    }

    #[test]
    fn signed_warps_share_one_body_plane_and_obey_the_read_price() {
        let t = Uniform::new(0.);
        let frames = 120.try_into().unwrap();
        let size = [32, 24];
        let [x, y] = [Kernel::x(), Kernel::y()];
        let u = x.sub(&Kernel::constant(16.)).add(&t.kernel().sin());
        let v = y
            .sub(&Kernel::constant(12.))
            .add(&u.mul(&Kernel::constant(0.2)).add(&t.kernel()).cos());
        let body = expensive(x.add(&y).mul(&Kernel::constant(0.01)));
        let field = body.at(&u, &v).add(&body.at(u.neg(), &v));
        let choose = |model: &SearchModel| {
            Plan::repeated_with_search(&field, size, &[t], Automatic { frames }, model).unwrap()
        };
        let mut model = SearchModel::default();
        let (lowered, chosen) = choose(&model);
        assert_eq!(chosen.sampled, 2);
        assert_eq!(chosen.filtered_recipes, 1);
        let cache = chosen.prepare();
        let lattice = Lattice::new(size);
        let programs = [
            lattice.compile(&field),
            lattice.compile(&lowered).with_cache(&cache),
        ];
        for value in [-3.25, 0., 2.1] {
            let [direct, sampled] = programs.each_ref().map(|p| {
                let mut block = p.block();
                block.set(t, value).unwrap();
                let mut out = vec![0.; 32 * 24];
                p.with_uniforms(&block)
                    .collapse_rows(PlaneRegion::rows(32, 0, 24), &mut out, 32);
                out
            });
            for (a, b) in direct.iter().zip(sampled) {
                assert!((a - b).abs() < 0.001, "signed reconstruction {a} vs {b}");
            }
        }
        model.calls.materialize.read = 1_000_000;
        assert_eq!(choose(&model).1.sampled, 0);
    }

    #[test]
    fn specialize_keeps_the_changing_instance_even_when_defaults_match() {
        let a = Uniform::new(2.);
        let b = Uniform::new(2.);
        let original = a.kernel().sub(&b.kernel());
        let (fixed, _) = Plan::discover(&original).deferred_frame([1, 1], &[a]);
        assert_eq!(fixed.uniforms(), &[a.decl()]);
        let m = crate::Manifold::compile(&fixed, [1, 1]);
        let mut args = m.block();
        args.set(a, 5.).expect("bind varying input");
        assert_eq!(m.with_uniforms(&args).eval_at(0., 0.), 3.);
    }

    #[test]
    fn known_guard_discards_the_table_while_preserving_the_frame_signature() {
        let fixed = Uniform::new(0.);
        let time = Uniform::new(1.);
        let table = super::super::manifold::DiscreteParam::new([2, 3]);
        let input = table.nearest().add(&time.kernel());
        let field = fixed
            .kernel()
            .lt(&Kernel::constant(0.))
            .select(input, Kernel::x());
        let (scene, _) = Plan::discover(&field).deferred_frame([2, 3], &[time]);
        assert!(scene.buffers().is_empty());
        assert_eq!(scene.uniforms(), &[time.decl()]);
        assert!(matches!(*scene.root(), ExprData::Var(0)));
        let program = crate::Manifold::compile(&scene, [2, 3]);
        let mut args = program.block();
        args.set_declared([8.])
            .expect("preserve the scene arguments");
        assert_eq!(program.with_uniforms(&args).eval_at(2., 0.), 2.);
    }

    #[test]
    fn specializing_a_reference_keeps_unaffected_calls_and_live_frame_inputs() {
        let a = Uniform::new(3.);
        let b = Uniform::new(4.);
        let fixed = b.kernel().add(&Kernel::x()).by_ref();
        let live = a.kernel().add(&Kernel::y()).by_ref();
        let field = fixed.mul(&live);
        let plan = Plan::discover(&field);
        let (ordinary, _) = plan.deferred_pixels([5, 3]);
        assert_eq!(ordinary.linked().uniforms().len(), 2);
        let (frame, _) = plan.deferred_frame([5, 3], &[a]);
        assert_eq!(
            frame
                .root()
                .descendants()
                .filter(|n| matches!(n.get(), ExprData::Ref(_) | ExprData::Apply(_)))
                .count(),
            2,
            "specialization must preserve the updated call and its independent sibling"
        );
        assert_eq!(frame.linked().uniforms(), &[a.decl()]);
        let program = crate::Manifold::compile(&frame, [5, 3]);
        let mut args = program.block();
        args.set(a, 6.).expect("bind live input from a reference");
        assert_eq!(program.with_uniforms(&args).eval_at(1., 2.), 40.);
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
    fn frame_selects_exact_and_filtered_storage_from_one_model() {
        let time = Uniform::new(0.);
        let x = Kernel::x();
        let y = Kernel::y();
        let grid = [64, 32];
        let frames = 120.try_into().unwrap();
        let moving = expensive(x.clone()).at(x.add(&time.kernel()), &y);
        let field = moving.add(&expensive(y)).by_ref();
        let choose = |model: &SearchModel, contract| {
            let ((kernel, decisions), guard) = Plan::frame(
                &field,
                crate::lattice::materialize::Frame {
                    extent: grid,
                    varying: &[time],
                    sampling: contract,
                    frames,
                    model,
                    domains: Domains::Spatial,
                },
            )
            .unwrap();
            assert!(guard.is_none());
            assert_eq!(
                kernel.link_signature().expanded.buffers.len(),
                decisions.planes.len()
            );
            (decisions.sampled, decisions.prepare().samples())
        };
        let model = SearchModel::default();
        let contract = Some(Sampling::Fixed(Reconstruction { grid, frames }));
        assert_eq!(choose(&model, contract), (1, (0, 96)));
        assert_eq!(choose(&model, None), (0, (0, 32)));
        let mut costly = model.clone();
        costly.calls.materialize.read = 1_000_000;
        assert_eq!(choose(&costly, contract), (0, (0, 32)));
        costly.calls.materialize.y_reads = 1_000_000;
        assert_eq!(choose(&costly, contract), (0, (0, 0)));
        costly.calls.materialize.read = 1;
        assert_eq!(choose(&costly, contract), (1, (0, 64)));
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
        let bounded = |body: &Kernel, p: &Kernel| crop(p).and(&crop(&y)).select(body.at(p, &y), 0.);
        let guarded = |p: &Kernel| bounded(&art, p);
        let priced = |field: &Kernel, model: &SearchModel| {
            Plan::repeated_with_search(
                field,
                [32; 2],
                &[motion],
                Automatic {
                    frames: 120.try_into().unwrap(),
                },
                model,
            )
            .expect("bounded application search")
            .1
            .planes
            .len()
        };
        let count = |field: &Kernel| priced(field, SearchModel::production());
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

        // The derivative needs the first eleven sines. Replacing the
        // primal saves just the last one, less than a bilinear read.
        let primal = guarded(&u);
        let derivative = primal.dx();
        let mixed = primal.add(&derivative);
        assert_eq!(count(&derivative), 0);
        assert_eq!(count(&mixed), 0);

        // Only the primal remains eligible. Change the read price alone
        // and keep charging for producing the plane.
        let free_read = SearchModel::production()
            .reweighted([(("calls.materialize", "read"), 0)])
            .expect("registered plane read coefficient");
        assert_eq!(priced(&mixed, &free_read), 1);
        assert_eq!(priced(&derivative, &free_read), 0);

        // Two independent final sines make a plane pay at stock prices.
        let primal = bounded(&art.add(&x.add(&y).sin()), &u);
        assert_eq!(count(&primal.dx()), 0);
        assert_eq!(count(&primal.add(&primal.dx())), 1);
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
    fn one_model_reaches_temporal_search_guards_and_producer_work() {
        use core::num::NonZeroU32;
        use pixelflow_search::egraph::decision::Site;
        let scale = Uniform::new(-0.);
        let time = Uniform::new(0.);
        let xy = Kernel::x().mul(&Kernel::y());
        let field = expensive(xy.mul(&scale.kernel())).add(&time.kernel());
        let extent = [19, 7];
        let observations = Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = observations.clone();
        let mut m = SearchModel::default().observe(move |obs| {
            assert_eq!(
                obs.score,
                obs.inputs
                    .iter()
                    .zip(obs.weights)
                    .map(|(n, w)| n * u128::from(*w))
                    .sum::<u128>()
            );
            log.lock().unwrap().push(obs.site);
        });
        let get = |model: &SearchModel| {
            Plan::with_search(&field, NonZeroU32::new(120).unwrap(), model)
                .temporal(extent, &[time, scale])
                .unwrap()
        };
        let (guard, _) = get(&m).expect("profitable guarded program");
        assert!(guard.matches(&[8., -0.]));
        assert!(!guard.matches(&[8., 0.]));
        {
            let seen = observations.lock().unwrap();
            assert!(seen.iter().any(|s| matches!(s, Site::Temporal(_))));
            assert!(seen.contains(&Site::Binding(scale.identity())));
            assert!(seen.contains(&Site::BindingBudget));
            assert!(seen.iter().any(|s| matches!(s, Site::Cut(_, _))));
            assert!(seen.contains(&Site::Call("materialize")));
        }
        m.temporal.budget.requests = 0;
        assert!(get(&m).is_none());
        m.temporal.budget.bindings = 1;
        assert!(get(&m).is_some());
        m.costs.set_cost(OpKind::Sin, 0);
        assert!(get(&m).is_none());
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
    #[test]
    fn explicit_preparation_is_cold_while_scenes_can_reuse_live_results() {
        let extent = [16, 16];
        let k = expensive(Kernel::x().add(&Kernel::y()));
        let (open, decisions) = Plan::discover(&k).deferred_pixels(extent);
        let cache = decisions.prepare_shared();
        assert_eq!(cache.resident(), 0);
        let program = crate::Manifold::compile(&open, extent).with_cache(&cache);
        let result = program.eval_at(1.5, 1.5);
        assert!(result.is_finite());
        assert_eq!(cache.resident(), 1);
        assert_eq!(decisions.prepare_shared().resident(), 1);
        assert_eq!(decisions.prepare().resident(), 0);
    }

    #[test]
    fn comparing_projected_arguments_does_not_reopen_the_definition() {
        use core::num::NonZeroU32;
        let x = Kernel::x();
        let y = Kernel::y();
        let body = x.sin().mul(&y.cos()).by_ref();
        let count = |arg: &Kernel| {
            let k = body
                .at(&x, &y)
                .add(&body.at(arg, y.add(&Kernel::constant(1.))));
            let plan = Plan::for_frames(&k, NonZeroU32::MIN, DecisionMatrix::default());
            let inputs = plan.boundary_inputs().expect("two applications");
            assert_eq!(inputs.calls, 2);
            inputs.shared_factors
        };
        assert_eq!(count(&x), 2, "both sites use the same X factor");
        assert_eq!(count(&x.sin()), 0, "the argument differs");
        assert_eq!(count(&x.add(&y)), 0, "the second call is mixed");
        let mut prices = DecisionMatrix::default();
        let observations = Inputs {
            programs: 1,
            linked_nodes: 16,
            shared_factors: 2,
            ..Inputs::default()
        };
        assert!(prices.restores(observations));
        prices.restore.shared_factors = 2048;
        assert!(!prices.restores(observations));
    }

    #[test]
    fn prices_the_last_reader_and_each_shared_producer_separately() {
        use core::num::NonZeroU32;
        use pixelflow_search::runtime::tiles::tabulation_cost;
        let size = [32, 16];
        let xy = Kernel::x().mul(&Kernel::y()).sin();
        let left = xy.sin().sin();
        let right = xy.cos().cos();
        let field = left.mul(&Uniform::new(1.).kernel()).add(&right);
        let frames = NonZeroU32::new(32).unwrap();
        let plan = Plan::for_frames(&field, frames, CacheModel::default());
        let measurements = plan.quotes(size);
        let cells = u128::from(size[0]) * u128::from(size[1]);
        let work = |k: &Kernel| tabulation_cost(k, size) - cells;
        let first = measurements.iter().find(|q| q.count == 1).expect("prefix");
        let both = measurements
            .iter()
            .find(|q| q.count == 2)
            .expect("two cuts");
        // One consumer of the common input remains until both cuts are taken.
        assert_eq!(first.inputs.duplicated, work(&xy));
        assert_eq!(first.inputs.removed, first.inputs.producer * 32);
        let needed = work(&left) + work(&right);
        assert_eq!(both.inputs.duplicated, work(&xy));
        assert_eq!(both.inputs.producer, needed - work(&xy));
        assert_eq!(both.inputs.removed, (needed - work(&xy)) * 32);
        assert_eq!(
            both.inputs.residual + both.inputs.removed,
            work(&field) * 32
        );
        assert_eq!(both.inputs.xy_reads, 2 * 32 * cells);
        assert_eq!(first.scores.direct, both.scores.direct);
    }

    #[test]
    fn a_costly_mixed_parent_does_not_hide_a_cheap_strip() {
        use core::num::NonZeroU32;
        let size = [96, 64];
        let x = expensive(Kernel::x());
        let y = expensive(Kernel::y());
        let mixed = expensive(expensive(x.add(&y)));
        let scene = mixed.add(&Uniform::new(0.).kernel());
        let model = CacheModel::default();
        let choose = |frames, m| Plan::for_frames(&scene, frames, m).estimate(size);
        let once = choose(NonZeroU32::MIN, model);
        assert_eq!(once.count, 1);
        assert_eq!(once.inputs.stores, 96);
        assert_eq!(once.inputs.x_reads, 96 * 64);
        assert_eq!(once.inputs.y_reads, 0);
        let mut avoid_x = model;
        avoid_x.materialize.x_reads = u32::MAX;
        assert_eq!(choose(NonZeroU32::MIN, avoid_x).count, 0);
        let mut avoid_storage = model;
        avoid_storage.materialize.bytes = u32::MAX;
        assert_eq!(choose(NonZeroU32::MIN, avoid_storage).count, 0);
        let repeated = Plan::for_frames(&scene, NonZeroU32::new(60).unwrap(), model);
        // The outer plane subsumes both strips. Neither may be allocated.
        let best = repeated.estimate(size);
        assert_eq!(best.count, 1);
        assert_eq!(best.inputs.stores, 96 * 64);
        assert_eq!(best.inputs.x_reads + best.inputs.y_reads, 0);
        let (_, decisions) = repeated.deferred_pixels(size);
        assert_eq!(decisions.recipes.len(), best.count);
        assert_eq!(decisions.recipes[0].2, size);
        assert_eq!(best.inputs.bytes, 4 * 96 * 64);
    }

    #[test]
    fn weights_choose_the_residual_boundary_and_leave_its_value_alone() {
        use core::num::NonZeroU32;
        let field = Kernel::x().add(&Kernel::y()).by_ref();
        let model = CacheModel::default();
        let plan = Plan::for_frames(&field, NonZeroU32::MIN, model);
        let inputs = plan.boundary_inputs().expect("named field");
        assert!(model.restores(inputs));
        let named = plan.pixel_program([19, 3]);
        assert!(named.root().names_a_kernel());
        let mut linked = model;
        linked.linked.programs = 0;
        assert!(!linked.restores(inputs));
        let expanded = Plan::for_frames(&field, NonZeroU32::MIN, linked).pixel_program([19, 3]);
        assert!(!expanded.root().names_a_kernel());
        assert_eq!(named.linked().term().key(), expanded.term().key());
    }

    #[test]
    fn repeated_search_reprices_the_physical_producer_and_preserves_the_sampling_contract() {
        use pixelflow_search::egraph::decision::Site;
        let shift = Uniform::new(1.);
        let y = Kernel::y();
        let art = expensive(Kernel::x().mul(&y));
        let field = art.at(Kernel::x().add(&shift.kernel()), &y);
        let grid = [32, 32];
        let sample = Reconstruction {
            grid,
            frames: 120.try_into().unwrap(),
        };
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = seen.clone();
        let mut model = SearchModel::default().observe(move |obs| {
            if obs.site == Site::Call("materialize") {
                let col = |name| obs.columns.iter().position(|&c| c == name).unwrap();
                if obs.inputs[col("producer")] > 0 {
                    log.lock()
                        .unwrap()
                        .push((obs.inputs[col("stores")], obs.score));
                }
            }
        });
        let plan = |m: &SearchModel| {
            Plan::repeated_with_search(&field, grid, &[shift], sample, m)
                .expect("authorized sampling")
                .1
                .planes
                .len()
        };
        assert_eq!(plan(&model), 1);
        model.calls.materialize.producer = 1_000_000;
        assert_eq!(plan(&model), 0);
        {
            let prices = seen.lock().unwrap();
            assert_eq!(prices.len(), 2);
            assert_eq!((prices[0].0, prices[1].0), (1024, 1024));
            assert!(prices[1].1 > prices[0].1);
        }
        // Even a free producer cannot create a moving argument.
        model.calls.materialize = Default::default();
        let fixed = art.at(Kernel::x(), y);
        let (_, decisions) = Plan::repeated_with_search(&fixed, grid, &[shift], sample, &model)
            .expect("stationary call");
        assert!(decisions.planes.is_empty());
    }

    #[test]
    fn a_filtered_read_competes_with_direct_evaluation_on_the_same_weights() {
        let angle = Uniform::new(0.);
        let x = Kernel::x().add(&angle.kernel());
        let y = Kernel::y();
        let art = expensive(Kernel::x().mul(&y));
        let field = art.at(&x, &y);
        let sample = Reconstruction {
            grid: [32, 32],
            frames: 120.try_into().unwrap(),
        };
        let evaluate = |m| {
            Plan::repeated_with_model(&field, [32, 32], &[angle], sample, m)
                .expect("sampling")
                .1
                .planes
                .len()
        };
        let mut prices = CacheModel::default();
        assert_eq!(evaluate(prices), 1);
        prices.materialize.read = 1_000_000;
        assert_eq!(evaluate(prices), 0);
    }

    /// A table of words read as words is never resampled: a bilinear read
    /// of two words is a third word neither table entry held. Nor is any
    /// value the caller reads as a word, though its callee computes a real:
    /// an interpolated real has other bits. Each case is an application
    /// whose arguments move with the varying input, which is exactly what
    /// is offered for local reconstruction when only reals are read.
    #[test]
    fn a_word_is_never_resampled() {
        let angle = Uniform::new(0.);
        let x = Kernel::x().add(&angle.kernel());
        let y = Kernel::y();
        let reals = super::super::manifold::DiscreteParam::new([4, 4]);
        let words = crate::WordParam::new([4, 4]);
        let sample = Reconstruction {
            grid: [32, 32],
            frames: 120.try_into().unwrap(),
        };
        let planes = |field: Kernel| {
            Plan::repeated(&field, [32, 32], &[angle], sample)
                .expect("plan")
                .1
                .planes
                .len()
        };
        let art = expensive(reals.nearest());
        let reals_only = reals.capture(art.at(&x, &y), vec![0.5; 16].into());
        assert_eq!(planes(reals_only), 1, "a table of reals is offered");

        let counted = expensive(words.at(&Kernel::x(), &Kernel::y()).popcount().to_real());
        let counted = words.capture(counted.at(&x, &y), &[0x7f80_0001; 16]);
        assert_eq!(planes(counted), 0, "a body reading a table as words");

        let as_bits = art.at(&x, &y).bits().popcount().to_real();
        let as_bits = reals.capture(as_bits, vec![0.5; 16].into());
        assert_eq!(planes(as_bits), 0, "a caller reading a real as a word");

        // The real reaches the word through a conditional, and through an
        // argument of a callee that reads it as one.
        let chosen = Kernel::x()
            .lt(&Kernel::constant(9.0))
            .select(art.at(&x, &y), Kernel::constant(0.0));
        let chosen = chosen.bits().popcount().to_real();
        let chosen = reals.capture(chosen, vec![0.5; 16].into());
        assert_eq!(planes(chosen), 0, "a conditional's arm read as a word");

        let counts = expensive(Kernel::x().bits().popcount().to_real());
        let argument = counts.at(art.at(&x, &y), Kernel::constant(0.0));
        let argument = reals.capture(argument, vec![0.5; 16].into());
        assert_eq!(planes(argument), 0, "an argument read as a word");

        // A byte table's result, whose root is a real again. It leaves by
        // `into_kernel`, which spells no conversion to catch.
        let looked = words.lookup(&Kernel::constant(0.0), &Kernel::x().trunc_to_int());
        let looked = expensive(looked.into_kernel()).at(&x, &y);
        let looked = words.capture(looked, &[0x0302_0100; 16]);
        assert_eq!(planes(looked), 0, "a body reading a byte table");

        // Nor does a word any other op makes, of a table's word or of a
        // truncated real, nor one chosen from constants.
        let truncated = Kernel::x().trunc_to_int();
        let word = words.at(&Kernel::x(), &Kernel::y());
        let cost = word.clone().cost();
        let one = crate::Cost::constant(1);
        let signed = word.clone().int();
        let three = crate::Int::constant(3);
        let seven = crate::Bits::constant(7);
        let left = Kernel::x().lt(&Kernel::constant(9.0));
        let chosen = crate::Bits::select(&left, &seven, &crate::Bits::constant(1));
        let matrix = crate::BitMatrix::constant([1, 3, 7, 15, 31, 63, 127, 255]);
        for (name, word) in [
            ("a saturating sum", cost.add(&one).bits()),
            ("the lesser cost", cost.min(&one).bits()),
            (
                "a fold of costs",
                crate::Cost::sum_over(0..40, |_| cost.clone()).bits(),
            ),
            (
                "a fold to the least cost",
                crate::Cost::min_over(0..40, |_| cost.clone()).bits(),
            ),
            ("an exclusive or of columns", matrix.xor_of_ands(&word)),
            ("an or of columns", matrix.or_of_ands(&word)),
            ("an exclusive or", word.xor(&seven)),
            ("a wrapping sum", signed.add(&three).bits()),
            ("a wrapping difference", signed.sub(&three).bits()),
            ("a wrapping product", signed.mul(&three).bits()),
            ("the lesser integer", signed.min(&three).bits()),
            ("the greater integer", signed.max(&three).bits()),
            ("an arithmetic shift", signed.sar(1).bits()),
            ("a left shift", word.shl(1)),
            ("a right shift", word.shr(1)),
            ("a bit count", word.popcount().bits()),
            (
                "a fold of integers",
                crate::Int::sum_over(0..40, |_| signed.clone()).bits(),
            ),
            (
                "a fold to the parity",
                crate::Bits::xor_over(0..40, |_| word.clone()),
            ),
            ("an unconverted truncation", truncated.clone()),
            ("a masked truncation", truncated.and(&seven)),
            ("a table's word", word.clone()),
            ("a choice of two constants", chosen),
        ] {
            let read = expensive(word.into_kernel()).at(&x, &y);
            let read = words.capture(read, &[0x0302_0100; 16]);
            assert_eq!(planes(read), 0, "a real of {name}");
        }

        // No table and no `Bits`: the word is truncated from the coordinate
        // and leaves as a real, by value or by its bits.
        let parity = Kernel::x()
            .trunc_to_int()
            .xor(&Kernel::y().trunc_to_int())
            .and(&crate::Bits::constant(1))
            .int()
            .to_real();
        let smooth = expensive(Kernel::x());
        assert_eq!(
            planes(smooth.at(&x, &y)),
            1,
            "a real of the plane is offered"
        );
        let parity = parity.add(&smooth.mul(&Kernel::constant(0.0)));
        assert_eq!(planes(parity.at(&x, &y)), 0, "a word converted to a real");
    }
}
