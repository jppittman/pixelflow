//! Canonical argument layout shared by native and browser kernels.
extern crate std;
use alloc::{sync::Arc, vec::Vec};
use pixelflow_ir::{
    Bindings, Kernel, Uniform,
    arena::{Parameter, UniformDecl, UniformIdentity},
};
use std::collections::HashMap;

/// The values of a compiled kernel's arguments, laid out as its code reads
/// them: one `f32` per [`Uniform`] the kernel declares, at the offset the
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
    pub(super) values: Arc<Bindings>,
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

/// An entry's `Args` written for a program that is not that entry's.
///
/// An error rather than a write by position, because the pixels would be
/// plausible: another kernel's radius read as this one's brightness.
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
}

impl core::fmt::Display for WrongArguments {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Arity(mismatch) => mismatch.fmt(f),
            Self::Parameter { declared, supplied } => write!(
                f,
                "{supplied} supplied to a compiled kernel that declares {declared} there"
            ),
        }
    }
}

impl core::error::Error for WrongArguments {}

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
        let link = Link::new(
            kernel.link_signature().expanded.uniforms.clone(),
            kernel.uniforms(),
        );
        Self {
            values: Arc::new(Bindings::new(&link.decls)),
            link: Arc::new(link),
        }
    }

    fn offset(&self, u: Uniform) -> Result<usize, UnknownUniform> {
        self.link.offset(u.identity())
    }

    /// Bind `v` to the argument `u` names.
    ///
    /// # Errors
    ///
    /// [`UnknownUniform`] when `u` is not one of this program's arguments —
    /// a composition mistake, never ignored.
    pub fn set(&mut self, u: Uniform, v: f32) -> Result<(), UnknownUniform> {
        let i = self.offset(u)?;
        Arc::make_mut(&mut self.values).set(i, v);
        Ok(())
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
    /// [`ArityMismatch`] when `values` does not hold one value per declared
    /// argument. An iterator that knows its length — an array's, a slice's,
    /// a chain of them — is refused before anything is written; one that
    /// does not is found out as it is walked, and the block then holds the
    /// values up to that point.
    pub fn set_declared(
        &mut self,
        values: impl IntoIterator<Item = f32>,
    ) -> Result<(), ArityMismatch> {
        let declared = &self.link.declared;
        let mut values = values.into_iter();
        let mismatch = |supplied| ArityMismatch {
            declared: declared.len(),
            supplied,
        };
        match values.size_hint() {
            (known, Some(upper)) if known == upper && known != declared.len() => {
                return Err(mismatch(known));
            }
            _ => {}
        }
        let block = Arc::make_mut(&mut self.values);
        for (supplied, (_, offset)) in declared.iter().enumerate() {
            let value = values.next().ok_or_else(|| mismatch(supplied))?;
            if let Some(offset) = *offset {
                block.set(offset, value);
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
    /// [`WrongArguments`] when the kernel declares any others. Nothing is
    /// written.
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
        for (parameter, &(declared, _)) in parameters.iter().zip(declared) {
            if !declared.is(parameter) {
                return Err(WrongArguments::Parameter {
                    declared,
                    supplied: parameter,
                });
            }
        }
        self.set_declared(values).map_err(WrongArguments::Arity)
    }

    /// The value currently bound to the argument `u` names, or `None` while
    /// it has none.
    ///
    /// # Errors
    ///
    /// [`UnknownUniform`] when `u` is not one of this program's arguments.
    pub fn get(&self, u: Uniform) -> Result<Option<f32>, UnknownUniform> {
        self.offset(u).map(|i| self.values.get(i))
    }

    /// The values in link order — what the kernel reads.
    ///
    /// # Errors
    ///
    /// [`OpenArguments`](pixelflow_ir::OpenArguments) while any has no value.
    pub fn values(&self) -> Result<&[f32], pixelflow_ir::OpenArguments> {
        self.values.values()
    }
}
