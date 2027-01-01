//! Schedule a thread group before selecting its shader instructions.
pub(super) use super::emit::shader::{Sort, Syntax, clamped_2d_index, literal};
use super::pass::Pass;
use super::schedule::{Native, Rows};
use crate::ir::{LatticeShape, passes::LoweringTarget};

/// Addresses and output placement belong to one invocation.
pub(crate) trait Bindings {
    type Syntax: Syntax;
    fn search_model() -> &'static crate::search::egraph::decision::SearchModel;
    fn uniform(&self, slot: usize) -> String;
    /// The 32-bit word at `index`, clamped into the table. Tables are words on
    /// every dialect: a load typed `f32` may canonicalize a NaN payload, and a
    /// packed word can be one. A reader that wants a real reinterprets it.
    fn gather(&self, slot: usize, index: String) -> String;
    /// The 32-bit word at 2D coordinates `(x, y)`, clamped independently per
    /// axis into the table's `[width, height]` extent.
    fn gather_2d(&self, slot: usize, x: String, y: String) -> String;
    /// Emit one store at `[col, row]` for a shader ISA kernel.
    fn store(&self, at: [&str; 2], value: &str) -> String;
    /// Contiguous wide load for `load_sweep` on a thread-per-lane ISA.
    fn load_sweep(&self, slot: usize, counter: &str) -> String {
        self.gather(
            slot,
            format!("{}({counter} + lane)", Self::Syntax::CAST_FLOAT),
        )
    }
}

/// Per-threadgroup ISA configuration for [`emit`].
pub(crate) struct WideSpec {
    pub shape: LatticeShape,
    pub lanes: core::num::NonZeroU32,
    pub tg_base: u64,
    pub want: Sort,
    pub product: bool,
}

/// Compile a shader ISA kernel through [`Select`](super::selection::Select) with `spec.lanes` threads
/// per vector and `spec.shape` as the per-threadgroup lattice.
///
/// The caller contramaps `(X, Y)` onto the linear lane index `Var(0) ∈ 0..lanes`
/// (and optional row index `Var(1) ∈ 0..rows`) before calling this. `tg_x` and
/// `tg_y` sit at `tg_base` and `tg_base + 1` in the uniform block.
pub(crate) fn emit<D: Syntax, R: Bindings<Syntax = D>>(
    term: crate::ir::Term<'_>,
    spec: WideSpec,
    bindings: R,
) -> Result<String, Box<dyn std::error::Error>> {
    let native = Native::from(D::NATIVE).with_lowering(LoweringTarget::GPU);
    let model = R::search_model();
    let rows = Rows {
        target: crate::search::runtime::RowTarget {
            lanes: spec.lanes,
            product: spec.product,
            calls: None,
        },
        model,
        projections: None,
    };
    let ready = if spec.product {
        let mut search =
            crate::search::runtime::RowSearch::new(term, spec.shape).with_search(model);
        let slots = crate::codegen::backend::Slots {
            buffers: &term.env().buffers,
            uniforms: &term.env().uniforms,
        };
        let choice = rows.select(&mut search, None, slots)?;
        let (arena, root) = &*choice.program.term;
        rows.prepare(
            native,
            crate::codegen::schedule::rows::RowBody {
                term: arena.term(*root),
                product: choice.program.product,
            },
            spec.shape,
        )?
    } else {
        rows.prepare(native, term.into(), spec.shape)?
    };
    assert!(
        ready.definitions.is_empty(),
        "unexpected shader batch definitions"
    );
    Ok(super::emit::shader::emission(model, bindings, spec).run(ready.schedule)?)
}
