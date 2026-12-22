//! Pull demand back through guarded applications before saturation erases
//! their lexical context. Unknown geometry leaves the exact alternatives.
use super::*;
use alloc::collections::BTreeMap;
use pixelflow_ir::{KernelKey, SideTable};

type Bounds = BTreeMap<ExprId, f32>;
type Site = (KernelKey, [KernelKey; 2]);

#[derive(Clone, Copy)]
pub(super) struct Domain {
    pub grid: [u32; 2],
    pub span: [f32; 2],
    pub uniform_guards: usize,
}

fn literal(n: Node<'_, ExprData>) -> Option<f32> {
    let ExprData::Const(v) = *n else {
        return None;
    };
    v.real()
}

// Recognize the open interval (0, 2r). Never infer a crop from one
// consumer if another can demand the same expression outside that crop.
fn restrict(a: &ExprArena, n: Node<'_, ExprData>, demand: &mut Demand) {
    match (n.get(), &*n.kids()) {
        (ExprData::Op(OpKind::BitAnd), &[l, r]) => {
            restrict(a, l, demand);
            restrict(a, r, demand);
        }
        (ExprData::Op(OpKind::Lt), &[lhs, radius]) => {
            if let (ExprData::Op(OpKind::Abs), &[d]) = (lhs.get(), &*lhs.kids())
                && let Some(r) = literal(radius)
                && r > 0.
                && r.is_finite()
            {
                demand.bands.insert(a.id_of(d), r);
                if let (ExprData::Op(OpKind::Sub), &[x, center]) = (d.get(), &*d.kids())
                    && literal(center) == Some(r)
                {
                    demand.bounds.insert(a.id_of(x), 2. * r);
                }
            }
        }
        _ => {}
    }
}

#[derive(Clone, Copy)]
enum Axis {
    Flat,
    Linear(u8, f32),
    Product(u8, f32, OpKind, ExprId),
    Rotated(u8, f32, ExprId, bool),
    Unknown,
}

impl Axis {
    fn scale(self, k: f32) -> Self {
        match self {
            Self::Linear(i, d) => Self::Linear(i, d * k),
            Self::Rotated(i, d, a, s) => Self::Rotated(i, d * k, a, s),
            _ => Self::Unknown,
        }
    }
}

// Constant translations and uniform rotations preserve spacing. The
// products must be the two orthogonal components of the same rotation.
fn axes(a: &ExprArena) -> SideTable<Axis> {
    use Axis::*;
    use OpKind::{Add, Cos, Div, Mul, Sin, Sub};
    let variance = pixelflow_ir::variance::table(a.dag());
    let mut axes = a.dag().side_table(Unknown);
    for node in a.dag().iter() {
        let v = variance[node];
        let get = |n: Node<'_, ExprData>| axes[n];
        let axis = if v.depends_on_binder() {
            Unknown
        } else if !v.depends_on_x() && !v.depends_on_y() {
            Flat
        } else {
            match (node.get(), &*node.kids()) {
                (ExprData::Var(i @ 0..=1), _) => Linear(*i, 1.),
                (ExprData::Op(op @ (Add | Sub)), &[l, r]) => match (get(l), get(r)) {
                    (x, Flat) => x,
                    (Flat, x) if *op == Add => x,
                    (Product(i, d, Cos, u), Product(j, e, Sin, v))
                        if i != j && d == e && u == v =>
                    {
                        Rotated(i, d, u, *op == Sub)
                    }
                    _ => Unknown,
                },
                (ExprData::Op(Div), &[l, r]) => {
                    literal(r).map_or(Unknown, |n| get(l).scale(1. / n))
                }
                (ExprData::Op(Mul), &[l, r]) => {
                    let (x, k) = if matches!(get(l), Flat) {
                        (get(r), l)
                    } else {
                        (get(l), r)
                    };
                    match (x, k.get(), &*k.kids()) {
                        (Linear(i, d), ExprData::Op(op @ (Cos | Sin)), &[u])
                            if matches!(get(u), Flat) =>
                        {
                            Product(i, d, *op, a.id_of(u))
                        }
                        _ => literal(k).map_or(Unknown, |n| x.scale(n)),
                    }
                }
                _ => Unknown,
            }
        };
        axes[node] = axis;
    }
    axes
}

/// Evidence at a call site, before the callee projects its arguments.
/// A missing bound matters only if that formal coordinate is used.
pub(super) struct Footprint {
    arguments: [Axis; 2],
    bounds: [Option<f32>; 2],
    uniform_guards: usize,
}

impl Footprint {
    pub(super) fn domain(&self, deps: Variance) -> Option<Domain> {
        use Axis::*;
        let [Some(w), Some(h)] = deps.project_coordinates(self.bounds, Some(1.)) else {
            return None;
        };
        let span = [w, h];
        let pitch = match deps.project_coordinates(self.arguments, Flat) {
            [Linear(_, d), Flat] if deps == Variance::X => [d, 1.],
            [Flat, Linear(_, d)] if deps == Variance::Y => [1., d],
            [Linear(i, d), Linear(j, e)] if i != j => [d, e],
            [Rotated(i, d, u, s), Rotated(j, e, v, t)] if i != j && u == v && s != t => [d, e],
            _ => return None,
        };
        const MAX_SIDE: f32 = 16384.;
        const MAX_SAMPLES: u32 = 1 << 24;
        let mut grid = [0; 2];
        for i in 0..2 {
            let n = (span[i] / pitch[i].abs()).ceil();
            if !(1.0..=MAX_SIDE).contains(&n) {
                return None;
            }
            grid[i] = n as u32;
        }
        (grid[0] * grid[1] <= MAX_SAMPLES).then_some(Domain {
            grid,
            span,
            uniform_guards: self.uniform_guards,
        })
    }
}

#[derive(Clone, Default)]
struct Demand {
    bounds: Bounds,
    bands: Bounds,
    guards: BTreeMap<ExprId, bool>,
}

pub(super) fn infer(field: &Kernel) -> BTreeMap<Site, Footprint> {
    let mut a = ExprArena::new();
    use pixelflow_ir::passes::{expand_refs, open_calls};
    let mut root = a.splice_term(field.term());
    // Analyze the same nested sites that application extraction exposes.
    // Anchor the proof on the expanded result, so an identical unguarded
    // reader hidden in a different caller also weakens its bounds.
    let mut calls = Vec::new();
    while a.at(root).names_a_kernel() {
        root = open_calls(&mut a, root, |callee, args, out| {
            calls.push((callee.key(), args, out));
        });
    }
    let mut sites = BTreeMap::<ExprId, Vec<_>>::new();
    for (key, args, out) in calls {
        let out = expand_refs(&mut a, out);
        let args = args.map(|p| expand_refs(&mut a, p));
        sites.entry(out).or_default().push((key, args));
    }
    let axes = axes(&a);
    let mut result = BTreeMap::new();
    visit(&a, root, &axes, |id, required| {
        let bounds = &required.bounds;
        if let Some(calls) = sites.get(&id) {
            for &(key, [x, y]) in calls {
                let args = [x, y];
                let bounds = args.map(|p| bounds.get(&p).copied());
                if bounds.iter().any(Option::is_some) {
                    result.insert(
                        (key, args.map(|p| a.term(p).key())),
                        Footprint {
                            arguments: args.map(|p| axes[a.at(p)]),
                            bounds,
                            uniform_guards: required.guards.len(),
                        },
                    );
                }
            }
        }
    });
    result
}

fn visit(
    a: &ExprArena,
    root: ExprId,
    axes: &SideTable<Axis>,
    mut inspect: impl FnMut(ExprId, &Demand),
) {
    let mut demand = a.dag().side_table(None::<Demand>);
    demand[a.at(root)] = Some(Demand::default());
    for node in a.dag().iter().rev() {
        let Some(required) = demand[node].take() else {
            continue;
        };
        inspect(a.id_of(node), &required);
        let guard = match (node.get(), &*node.kids()) {
            (ExprData::Op(OpKind::If), &[guard, _, _]) => Some(guard),
            _ => None,
        };
        for (i, child) in node.children().enumerate() {
            let mut incoming = required.clone();
            if i != 0
                && let Some(guard) = guard
            {
                if i == 1 {
                    restrict(a, guard, &mut incoming);
                }
                if matches!(axes[guard], Axis::Flat) && !matches!(*guard, ExprData::Const(_)) {
                    incoming.guards.insert(a.id_of(guard), i == 1);
                }
            }
            let slot = &mut demand[child];
            if let Some(previous) = slot {
                previous
                    .bands
                    .retain(|k, v| incoming.bands.get(k) == Some(v));
                previous
                    .bounds
                    .retain(|k, v| incoming.bounds.get(k) == Some(v));
                previous
                    .guards
                    .retain(|k, v| incoming.guards.get(k) == Some(v));
            } else {
                *slot = Some(incoming);
            }
        }
    }
}

/// A sufficient reason to skip a producer. Only direct comparisons have
/// identical arithmetic on the host and in the compiled frame.
pub(crate) struct Gate {
    slot: usize,
    limit: f32,
    arm: bool,
}
impl Gate {
    pub(crate) fn admits(&self, values: &[f32]) -> bool {
        (values[self.slot] < self.limit) == self.arm
    }
}

pub(crate) struct Reader {
    pub gates: Vec<Gate>,
    pub window: super::window::Window,
}

pub(crate) fn readers(
    kernel: &Kernel,
    uniforms: &[pixelflow_ir::arena::UniformDecl],
    inputs: &[pixelflow_ir::arena::BufferIdentity],
) -> BTreeMap<pixelflow_ir::arena::BufferIdentity, Reader> {
    let mut a = ExprArena::new();
    let root = a.splice_term(kernel.linked().term());
    let mut result = BTreeMap::new();
    visit(&a, root, &axes(&a), |id, d| {
        let ExprData::Buffer(b) = *a.at(id) else {
            return;
        };
        let key = a.buffer_decl(b).id;
        if !inputs.contains(&key) {
            return;
        }
        let gates = d
            .guards
            .iter()
            .filter_map(|(&guard, &arm)| {
                let guard = a.at(guard);
                let (ExprData::Op(OpKind::Lt), &[l, r]) = (guard.get(), &*guard.kids()) else {
                    return None;
                };
                let ExprData::Uniform(u) = *l else {
                    return None;
                };
                let slot = uniforms.iter().position(|v| v.id == a.uniform_decl(u).id)?;
                Some(Gate {
                    slot,
                    limit: literal(r)?,
                    arm,
                })
            })
            .collect();
        let reads = a.dag().iter().filter_map(|n| match (n.get(), &*n.kids()) {
            (ExprData::Op(OpKind::Gather), &[buf, x, y]) if a.id_of(buf) == id => {
                Some([a.id_of(x), a.id_of(y)])
            }
            _ => None,
        });
        let window = super::window::Window::new(&a, reads, &d.bands, uniforms);
        result.insert(key, Reader { gates, window });
    });
    result
}
