//! Canonical argument layout shared by native and browser kernels.
extern crate std;
use crate::ir::{
    Bindings, Inadmissible, Kernel, ScheduleParam,
    arena::{BindingStage, Parameter, UniformDecl, UniformIdentity},
};
use alloc::{sync::Arc, vec::Vec};
use std::collections::HashMap;

/// The values of a compiled kernel's arguments, laid out as its code reads
/// them: one `f32` per scalar input the kernel declares, at the offset the
/// link step assigned.
///
/// A block is an *argument of the collapse*, not state on the program: it is
/// built from a [`Manifold`](crate::Manifold) with every argument at its default
/// ([`Manifold::block`](crate::Manifold::block)), written through the handles the scene kept
/// ([`UniformBlock::set`]), and handed to
/// [`Manifold::with_uniforms`](crate::Manifold::with_uniforms) — stripes on separate threads all read
/// one block immutably, and nothing is ambient. Setting a value touches no
/// arena, runs no saturation, and compiles nothing.
///
/// The values are shared with every bound manifold that took them, so
/// handing a block to a frame is a refcount and never an allocation.
/// [`UniformBlock::set`] writes in place while the block is the sole
/// holder, and copies the values first when a frame still holds the
/// previous ones — so a consumer that drops last frame's bound manifold
/// before setting next frame's values allocates nothing per frame.
#[derive(Clone, Debug)]
pub struct UniformBlock {
    pub(super) values: Bindings,
    /// The link this block is laid out against, shared with the manifold
    /// that made it; a bound manifold checks it is the very same table.
    pub(super) link: Arc<Link>,
}

/// A compiled kernel's arguments in the offset order its block is read in,
/// with each identity's offset indexed once, here, at compile time.
///
/// The index is what makes [`UniformBlock::set`] a lookup: a search over the
/// link per `set` made filling a block of `n` arguments `O(n²)`, and a
/// glyph's block is thousands (ten per piece, and the font decides the
/// piece count). Shared between the manifold, its blocks and its bound
/// manifolds, so "the same link" is pointer equality.
#[derive(Debug)]
pub(super) struct Link {
    inputs: Option<(
        Arc<crate::ir::kernel::ArgumentLayout>,
        Vec<crate::DiscreteParam>,
    )>,
    pub(super) decls: Vec<UniformDecl>,
    offsets: HashMap<UniformIdentity, usize>,
    /// Each argument the kernel *declared*, in declaration order
    /// (`Kernel::uniforms`), and its offset in the block, or `None` for one
    /// the compiled code never reads. The permutation
    /// [`UniformBlock::set_declared`] applies, computed once, here, so that
    /// rebinding a program per call is a walk rather than a lookup per
    /// value.
    declared: Vec<(UniformIdentity, Option<usize>)>,
}

impl Link {
    /// The link of `decls`, the compiled code's arguments in block order,
    /// for a kernel that declared `declared`.
    pub(super) fn new(decls: Vec<UniformDecl>, declared: &[UniformDecl]) -> Self {
        let offsets: HashMap<UniformIdentity, usize> = decls
            .iter()
            .enumerate()
            .map(|(offset, decl)| (decl.id, offset))
            .collect();
        // The link step numbers each instance once, so an identity that
        // appears twice is a corrupt link: refuse it rather than let one
        // handle silently write the other's offset.
        assert_eq!(
            offsets.len(),
            decls.len(),
            "Manifold: a link names an argument at two offsets"
        );
        let declared = declared
            .iter()
            .map(|decl| (decl.id, offsets.get(&decl.id).copied()))
            .collect();
        Self {
            inputs: None,
            decls,
            offsets,
            declared,
        }
    }

    pub(super) fn offset(&self, id: UniformIdentity) -> Result<usize, UnknownUniform> {
        self.offsets.get(&id).copied().ok_or(UnknownUniform(id))
    }
}

/// Values for a compiled kernel's arguments, by position, that are not one
/// per argument it declares.
///
/// An error rather than a truncation or a padding with defaults, because the
/// pixels would be plausible: values meant for one program, bound
/// positionally to another, shift every argument after the first
/// difference. It is a check of the count only, all that
/// [`UniformBlock::set_declared`] can make of bare numbers: values of another
/// program that declares as many bind without a word. An entry's `Args`
/// checks which parameters they are as well ([`WrongArguments`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArityMismatch {
    /// How many arguments the kernel declares (`Kernel::uniforms`).
    pub declared: usize,
    /// How many values were supplied.
    pub supplied: usize,
}

impl core::fmt::Display for ArityMismatch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} values supplied for a compiled kernel that declares {} arguments",
            self.supplied, self.declared
        )
    }
}

impl core::error::Error for ArityMismatch {}

/// Values a program cannot take: meant for another, or no number at all.
///
/// An error rather than a write, because the pixels would be plausible:
/// another kernel's radius read as this one's brightness.
#[derive(Clone, Copy, Debug)]
pub enum WrongArguments {
    /// The program declares another number of arguments.
    Arity(ArityMismatch),
    /// As many, but this one is not the parameter it was supplied as.
    Parameter {
        /// What the program declares there.
        declared: UniformIdentity,
        /// What was supplied for it.
        supplied: &'static Parameter,
    },
    /// The program has no such argument.
    Unknown(UnknownUniform),
    /// A frame writer attempted to modify a schedule-stage parameter, or vice
    /// versa (`docs/language/2026-12-23-schedule-parameters.md`).
    Stage(UniformIdentity),
    /// One of them is not a value its parameter takes.
    Inadmissible(Inadmissible),
}

impl From<UnknownUniform> for WrongArguments {
    fn from(unknown: UnknownUniform) -> Self {
        Self::Unknown(unknown)
    }
}

impl From<Inadmissible> for WrongArguments {
    fn from(refused: Inadmissible) -> Self {
        Self::Inadmissible(refused)
    }
}

impl core::fmt::Display for WrongArguments {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Arity(mismatch) => mismatch.fmt(f),
            Self::Parameter { declared, supplied } => write!(
                f,
                "{supplied} supplied to a compiled kernel that declares {declared} there"
            ),
            Self::Unknown(unknown) => unknown.fmt(f),
            Self::Stage(id) => write!(
                f,
                "{id} is bound at {:?} stage and cannot be written from another stage",
                id.stage()
            ),
            Self::Inadmissible(refused) => refused.fmt(f),
        }
    }
}

impl core::error::Error for WrongArguments {}

/// An `f32` that is not one of a `kernel!` block's number types.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutOfRange {
    /// The value.
    pub value: f32,
    /// The type it is not.
    pub number: &'static str,
    /// What that type is.
    pub which: &'static str,
}

impl core::fmt::Display for OutOfRange {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let Self {
            value,
            number,
            which,
        } = self;
        write!(f, "{value} is not a `{number}`, which is {which}")
    }
}

impl core::error::Error for OutOfRange {}

/// A handle that is not one of the program's arguments.
///
/// An error rather than a silent no-op, because the pixels would be
/// plausible: a cursor that never moves looks like a cursor that has not
/// moved yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnknownUniform(pub UniformIdentity);

impl core::fmt::Display for UnknownUniform {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} is not an argument of this compiled kernel", self.0)
    }
}

impl core::error::Error for UnknownUniform {}

impl UniformBlock {
    /// Bind defaults in canonical slot order for a separately linked program.
    #[must_use]
    pub fn for_kernel(kernel: &Kernel) -> Self {
        let mut link = Link::new(
            kernel.link_signature().expanded.uniforms.clone(),
            kernel.uniforms(),
        );
        link.inputs = kernel
            .argument_layout()
            .map(|layout| (layout, kernel.discrete_inputs()));
        Self {
            values: Bindings::new(&link.decls),
            link: Arc::new(link),
        }
    }

    /// Project one complete instance into this linked program. Schedule
    /// arguments are supplied solely by the lattice extent.
    #[doc(hidden)]
    pub fn snapshot(
        &mut self,
        extent: [u32; 2],
        values: &[f32],
        tables: &[Arc<Vec<f32>>],
    ) -> Vec<crate::DiscreteArgument> {
        let (layout, params) = self
            .link
            .inputs
            .as_ref()
            .expect("missing linked argument layout");
        assert_eq!(values.len(), layout.arity, "scalar argument count");
        assert_eq!(tables.len(), layout.table_count, "discrete argument count");
        assert_eq!(
            self.link.decls.len(),
            layout.scalars.len(),
            "linked scalar layout"
        );
        use crate::ir::kernel::ScalarSource;
        for (slot, (&source, decl)) in layout.scalars.iter().zip(&self.link.decls).enumerate() {
            let id = decl.id;
            let value = match source {
                ScalarSource::Field(i) => values[i],
                ScalarSource::Axis(i) => {
                    assert_eq!(
                        id.stage(),
                        BindingStage::Schedule,
                        "extent must be a schedule argument"
                    );
                    extent[i] as f32
                }
                ScalarSource::Capture(bits) => f32::from_bits(bits),
            };
            id.admit(value).expect("invalid snapshot value");
            self.values.set(slot, value).expect("invalid argument");
        }
        assert_eq!(params.len(), layout.tables.len(), "linked discrete layout");
        params
            .iter()
            .zip(&layout.tables)
            .map(|(p, &i)| p.snapshot(tables[i].clone()))
            .collect()
    }

    /// Bind `v` to the frame-stage argument `u` names.
    ///
    /// # Errors
    ///
    /// [`WrongArguments`] when `u` is not one of this program's arguments —
    /// a composition mistake, never ignored — when it is a schedule-stage
    /// parameter (frame writers have no access to schedule slots), or when it
    /// does not take `v`: NaN, infinite, or not one its parameter's type has.
    pub fn set(&mut self, input: impl Into<UniformIdentity>, v: f32) -> Result<(), WrongArguments> {
        let u = input.into();
        if u.stage() == BindingStage::Schedule {
            return Err(WrongArguments::Stage(u));
        }
        let i = self.link.offset(u)?;
        self.values.set(i, v)?;
        Ok(())
    }

    /// Bind `count` to the schedule-stage parameter `param` names.
    ///
    /// # Errors
    ///
    /// [`WrongArguments`] when `param` is not one of this program's schedule
    /// parameters, or when `count` exceeds `Fold::EXACT_BOUND` (`2²⁴`).
    pub fn set_schedule(&mut self, param: ScheduleParam, count: u32) -> Result<(), WrongArguments> {
        let i = self.link.offset(param.identity())?;
        self.values.set(i, count as f32)?;
        Ok(())
    }

    /// The count currently bound to the schedule parameter `param` names, or
    /// `None` while it has none.
    ///
    /// # Errors
    ///
    /// [`UnknownUniform`] when `param` is not one of this program's parameters.
    pub fn get_schedule(&self, param: ScheduleParam) -> Result<Option<u32>, UnknownUniform> {
        self.link
            .offset(param.identity())
            .map(|i| self.values.get(i).map(|v| v as u32))
    }

    /// Bind every argument the compiled kernel declared from `values`, in
    /// its declaration order (`Kernel::uniforms`) — which is a `kernel!`
    /// entry's parameters in order, a record's fields in field order, and
    /// what its `Args` record writes
    /// (docs/language/2026-09-25-the-language-is-kernel.md §1.4).
    ///
    /// A program is compiled once and rebound per call this way, with no
    /// handles: the declaration order was matched to the block's once, when
    /// the manifold compiled, so this is a walk over `values` with no lookup.
    /// An argument the compiled code never reads takes its value and drops
    /// it, so a parameter a body leaves unread still holds its position; an
    /// argument the code reads that the kernel did not declare itself (a
    /// referenced kernel's) is not among `values`, and keeps what the block
    /// holds. Written in place while this block is the sole holder of its
    /// values, as [`UniformBlock::set`] is, so a block reused call after
    /// call allocates nothing.
    ///
    /// # Errors
    ///
    /// [`WrongArguments`] when `values` does not hold one value per declared
    /// argument, or holds one its argument does not take: the block then holds the
    /// values before it. An iterator that knows its length — an array's, a slice's,
    /// a chain of them — is refused before anything is written; one that
    /// does not is found out as it is walked, and the block then holds the
    /// values up to that point.
    pub fn set_declared(
        &mut self,
        values: impl IntoIterator<Item = f32>,
    ) -> Result<(), WrongArguments> {
        let declared = &self.link.declared;
        let mut values = values.into_iter();
        let mismatch = |supplied| {
            WrongArguments::Arity(ArityMismatch {
                declared: declared.len(),
                supplied,
            })
        };
        match values.size_hint() {
            (known, Some(upper)) if known == upper && known != declared.len() => {
                return Err(mismatch(known));
            }
            _ => {}
        }
        let block = &mut self.values;
        for (supplied, (argument, offset)) in declared.iter().enumerate() {
            let value = values.next().ok_or_else(|| mismatch(supplied))?;
            match *offset {
                Some(offset) => block.set(offset, value)?,
                // Taken and dropped, but still this argument's.
                None => argument.admit(value).map(drop)?,
            }
        }
        match values.count() {
            0 => Ok(()),
            beyond => Err(mismatch(declared.len() + beyond)),
        }
    }

    /// Bind an entry's whole parameter list: what its `Args` record writes.
    ///
    /// [`UniformBlock::set_declared`], once every argument the kernel declared
    /// is known to be an instance of the parameter in its place. A kernel the
    /// entry's was composed into declares those same arguments, so it is
    /// bound as well.
    ///
    /// # Errors
    ///
    /// [`WrongArguments`] when the kernel declares any others, or one does not
    /// take its value. Nothing is written.
    pub fn set_parameters<const N: usize>(
        &mut self,
        parameters: &'static [Parameter; N],
        values: [f32; N],
    ) -> Result<(), WrongArguments> {
        let declared = &self.link.declared;
        if declared.len() != N {
            return Err(WrongArguments::Arity(ArityMismatch {
                declared: declared.len(),
                supplied: N,
            }));
        }
        for ((parameter, &(declared, _)), value) in parameters.iter().zip(declared).zip(values) {
            if !declared.is(parameter) {
                return Err(WrongArguments::Parameter {
                    declared,
                    supplied: parameter,
                });
            }
            declared.admit(value)?;
        }
        self.set_declared(values)
    }

    /// The value currently bound to the argument `u` names, or `None` while
    /// it has none.
    ///
    /// # Errors
    ///
    /// [`UnknownUniform`] when `u` is not one of this program's arguments.
    pub fn get(&self, u: impl Into<UniformIdentity>) -> Result<Option<f32>, UnknownUniform> {
        self.link.offset(u.into()).map(|i| self.values.get(i))
    }

    /// The values in link order — what the kernel reads.
    ///
    /// # Errors
    ///
    /// [`OpenArguments`](crate::ir::OpenArguments) while any has no value.
    pub fn values(&self) -> Result<&[f32], crate::ir::OpenArguments> {
        self.values.values()
    }
}
