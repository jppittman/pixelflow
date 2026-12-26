//! Static linking: splicing IR bodies across `Ref` and `Apply` boundaries.
//!
//! In PixelFlow's denotational model, inlining is static linking: a named
//! kernel's wire IR body is spliced into the caller's DAG so downstream
//! rewrites, symbolic differentiation (`Dwrt`), and fusion can cross the
//! boundary.
//!
//! [`InliningLinker`] is the default [`StaticLinker`] implementation; it
//! unifies [`pixelflow_ir::passes::expand_refs`],
//! [`pixelflow_ir::passes::expand_applies`], [`pixelflow_ir::passes::link`],
//! and [`pixelflow_ir::passes::open_calls`] while rejecting attempts to inline
//! opaque references that carry no IR body.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

use pixelflow_ir::KernelRef;
use pixelflow_ir::arena::{ExprArena, ExprId};
use pixelflow_ir::expr::ExprData;
use pixelflow_ir::kernel::Kernel;
use pixelflow_ir::key::KernelKey;
use pixelflow_ir::passes;
use pixelflow_ir::term::Term;

use crate::linker::dynamic_link::LinkRegistry;
use crate::linker::v1alpha1::{ABI_VERSION, AbiVersion, Contract, LinkerError, PortableKey};
use crate::linker::wire::{WireIr, encode_term};

/// Portable static-link artifact descriptor: a versioned [`Contract`] paired
/// with its [`WireIr`] body and the direct [`PortableKey`]s it references.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaticArtifact {
    /// ABI version this artifact conforms to.
    pub abi_version: AbiVersion,
    /// Portable semantic contract of the artifact.
    pub contract: Contract,
    /// Canonical wire IR body for static inlining.
    pub body: WireIr,
    /// Direct callee [`PortableKey`] dependencies referenced by `body`.
    pub dependencies: Vec<PortableKey>,
}

impl StaticArtifact {
    /// Build a portable [`StaticArtifact`] from a live [`Kernel`].
    #[must_use]
    pub fn from_kernel(kernel: &Kernel) -> Self {
        Self::from_term(kernel.term())
    }

    /// Build a portable [`StaticArtifact`] from a [`Term`].
    #[must_use]
    pub fn from_term(term: Term<'_>) -> Self {
        let contract = Contract::from_term(term);
        let body = encode_term(term);
        let dependencies = collect_direct_dependencies(term);
        Self {
            abi_version: ABI_VERSION,
            contract,
            body,
            dependencies,
        }
    }
}

/// Collect direct callee [`PortableKey`]s referenced by `Ref` and `Apply` nodes in `term`.
fn collect_direct_dependencies(term: Term<'_>) -> Vec<PortableKey> {
    let dag = term.node().dag();
    let mut visited = dag.side_table(false);
    let mut stack = alloc::vec![term.node()];
    let mut deps = BTreeSet::new();
    while let Some(node) = stack.pop() {
        if visited[node] {
            continue;
        }
        visited[node] = true;
        if let ExprData::Ref(r) | ExprData::Apply(r) = node.get() {
            deps.insert(Contract::from_kernel(r.kernel()).portable_key);
        }
        stack.extend(node.children());
    }
    deps.into_iter().collect()
}

/// Which reference boundaries a [`StaticLinker::link`] pass expands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StaticLinkScope {
    /// Inline every reachable [`ExprData::Ref`] and [`ExprData::Apply`].
    All,
    /// Inline only [`ExprData::Apply`] nodes, leaving bare [`ExprData::Ref`]
    /// nodes as named units.
    AppliedOnly,
}

/// Static linker interface: expands `Ref` / `Apply` boundaries into one DAG.
pub trait StaticLinker {
    /// Expand references reachable from `root` according to `scope`.
    ///
    /// # Errors
    ///
    /// Returns [`LinkerError::OpaqueRefCannotInline`] if any reference selected
    /// for expansion is marked opaque (has no IR body).
    fn link(
        &self,
        arena: &mut ExprArena,
        root: ExprId,
        scope: StaticLinkScope,
    ) -> Result<ExprId, LinkerError>;

    /// Expand references whose keys appear in `bodies`, leaving others as `Ref`.
    ///
    /// # Errors
    ///
    /// Returns [`LinkerError`] if linking fails.
    fn link_with_bodies(
        &self,
        arena: &mut ExprArena,
        root: ExprId,
        bodies: &BTreeMap<KernelKey, (ExprArena, ExprId)>,
    ) -> Result<ExprId, LinkerError>;

    /// Expose one layer of named calls in caller coordinates, invoking `site`
    /// for each expanded `Apply`.
    ///
    /// # Errors
    ///
    /// Returns [`LinkerError::OpaqueRefCannotInline`] if any reachable `Ref` or
    /// `Apply` is marked opaque.
    fn open_calls(
        &self,
        arena: &mut ExprArena,
        root: ExprId,
        site: &mut dyn FnMut(&KernelRef, [ExprId; 2], ExprId),
    ) -> Result<ExprId, LinkerError>;
}

/// Default [`StaticLinker`] backed by [`pixelflow_ir::passes`].
///
/// Optionally carries a map of opaque `KernelKey -> PortableKey` entries (for
/// example, sourced from a [`LinkRegistry`]) that must never be inlined.
#[derive(Clone, Debug, Default)]
pub struct InliningLinker {
    opaque: BTreeMap<KernelKey, PortableKey>,
}

impl InliningLinker {
    /// Create a default inlining linker with no opaque exclusions.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            opaque: BTreeMap::new(),
        }
    }

    /// Create an inlining linker that refuses to inline any reference whose
    /// [`KernelKey`] appears in `opaque`.
    #[must_use]
    pub fn refusing_opaque(opaque: BTreeMap<KernelKey, PortableKey>) -> Self {
        Self { opaque }
    }

    /// Snapshot opaque units from `registry` so any reference to an opaque unit
    /// is refused cleanly with [`LinkerError::OpaqueRefCannotInline`].
    #[must_use]
    pub fn for_registry(registry: &LinkRegistry) -> Self {
        Self {
            opaque: registry.opaque_kernel_keys(),
        }
    }

    fn verify_inlineable(
        &self,
        arena: &ExprArena,
        root: ExprId,
        scope: StaticLinkScope,
    ) -> Result<(), LinkerError> {
        if self.opaque.is_empty() {
            return Ok(());
        }
        let mut visited = arena.dag().side_table(false);
        let mut stack = alloc::vec![arena.at(root)];
        while let Some(node) = stack.pop() {
            if visited[node] {
                continue;
            }
            visited[node] = true;
            match (node.get(), scope) {
                (ExprData::Ref(r), StaticLinkScope::All) | (ExprData::Apply(r), _) => {
                    self.verify_referent_recursive(r)?;
                }
                _ => {}
            }
            stack.extend(node.children());
        }
        Ok(())
    }

    fn verify_direct_inlineable(&self, arena: &ExprArena, root: ExprId) -> Result<(), LinkerError> {
        if self.opaque.is_empty() {
            return Ok(());
        }
        let mut visited = arena.dag().side_table(false);
        let mut stack = alloc::vec![arena.at(root)];
        while let Some(node) = stack.pop() {
            if visited[node] {
                continue;
            }
            visited[node] = true;
            if let ExprData::Ref(r) | ExprData::Apply(r) = node.get()
                && let Some(&key) = self.opaque.get(&r.key())
            {
                return Err(LinkerError::OpaqueRefCannotInline { key });
            }
            stack.extend(node.children());
        }
        Ok(())
    }

    fn verify_referent_recursive(&self, referent: &KernelRef) -> Result<(), LinkerError> {
        if let Some(&key) = self.opaque.get(&referent.key()) {
            return Err(LinkerError::OpaqueRefCannotInline { key });
        }
        let body = referent.kernel();
        let dag = body.dag();
        let mut visited = dag.side_table(false);
        let mut stack = alloc::vec![body.root()];
        while let Some(node) = stack.pop() {
            if visited[node] {
                continue;
            }
            visited[node] = true;
            if let ExprData::Ref(nested) | ExprData::Apply(nested) = node.get() {
                self.verify_referent_recursive(nested)?;
            }
            stack.extend(node.children());
        }
        Ok(())
    }
}

impl StaticLinker for InliningLinker {
    fn link(
        &self,
        arena: &mut ExprArena,
        root: ExprId,
        scope: StaticLinkScope,
    ) -> Result<ExprId, LinkerError> {
        self.verify_inlineable(arena, root, scope)?;
        let linked = match scope {
            StaticLinkScope::All => passes::expand_refs(arena, root),
            StaticLinkScope::AppliedOnly => passes::expand_applies(arena, root),
        };
        Ok(linked)
    }

    fn link_with_bodies(
        &self,
        arena: &mut ExprArena,
        root: ExprId,
        bodies: &BTreeMap<KernelKey, (ExprArena, ExprId)>,
    ) -> Result<ExprId, LinkerError> {
        Ok(passes::link(arena, root, bodies))
    }

    fn open_calls(
        &self,
        arena: &mut ExprArena,
        root: ExprId,
        site: &mut dyn FnMut(&KernelRef, [ExprId; 2], ExprId),
    ) -> Result<ExprId, LinkerError> {
        self.verify_direct_inlineable(arena, root)?;
        Ok(passes::open_calls(arena, root, |r, args, expanded| {
            site(r, args, expanded);
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::KernelStore;

    #[test]
    fn inlining_linker_expands_body_backed_refs() {
        let leaf = Kernel::x().add(&Kernel::constant(5.0)).by_ref();
        let composite = leaf.mul(&Kernel::y());
        let mut arena = ExprArena::new();
        let root = arena.splice_term(composite.term());
        assert!(arena.names_a_kernel());

        let linked = InliningLinker::new()
            .link(&mut arena, root, StaticLinkScope::All)
            .expect("body-backed Ref inlines cleanly");
        assert!(!arena.at(linked).names_a_kernel());
    }

    #[test]
    fn inlining_linker_refuses_opaque_ref_instead_of_inlining() {
        let stub = Kernel::x().add(&Kernel::constant(99.0));
        let stub_ref = KernelStore::intern(&stub);
        let key = PortableKey::from_bits(0xFACE_0001_0000_0001);
        let mut opaque = BTreeMap::new();
        opaque.insert(stub_ref.key(), key);
        let linker = InliningLinker::refusing_opaque(opaque);

        // Bare Ref(opaque) fails under StaticLinkScope::All, succeeds under AppliedOnly.
        let mut arena = ExprArena::new();
        let r = arena.push_ref(stub_ref.clone());
        let err = linker
            .link(&mut arena, r, StaticLinkScope::All)
            .unwrap_err();
        assert_eq!(err, LinkerError::OpaqueRefCannotInline { key });

        let kept = linker
            .link(&mut arena, r, StaticLinkScope::AppliedOnly)
            .expect("AppliedOnly leaves bare opaque Ref untouched");
        assert_eq!(kept, r);

        // Apply(opaque, y, x) fails even under AppliedOnly.
        let x = arena.push_var(0);
        let y = arena.push_var(1);
        let app = arena.push_apply(stub_ref, y, x);
        let err = linker
            .link(&mut arena, app, StaticLinkScope::AppliedOnly)
            .unwrap_err();
        assert_eq!(err, LinkerError::OpaqueRefCannotInline { key });
    }

    #[test]
    fn static_artifact_captures_contract_wire_and_direct_dependencies() {
        let leaf = Kernel::x().mul(&Kernel::constant(3.0));
        let leaf_contract = Contract::from_kernel(&leaf);
        let composite = leaf.by_ref().add(&Kernel::y());

        let artifact = StaticArtifact::from_kernel(&composite);
        assert_eq!(artifact.abi_version, ABI_VERSION);
        assert_eq!(
            artifact.dependencies,
            alloc::vec![leaf_contract.portable_key]
        );
        assert!(!artifact.body.canonical_nodes.is_empty());
    }
}
