//! Conditional demand in one binding scope of a selected DAG.
//! A region is a path of (mask, polarity) decisions. Equal paths denote the
//! same demand even at distinct selects. Their common prefix is a conservative
//! enclosure of the union, not a proof that either path is always taken.

mod tree;
use alloc::collections::BTreeMap;
use tree::Tree;

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Region(pub(crate) usize);

impl Region {
    pub(crate) const SCOPE: Self = Self(0);
}

pub(crate) struct Guards<M> {
    paths: Tree,
    children: BTreeMap<(Region, M), [Region; 2]>,
}

impl<M: Ord> Guards<M> {
    pub(crate) fn new() -> Self {
        Self {
            paths: Tree::rooted(),
            children: BTreeMap::new(),
        }
    }

    /// Demand of the true and false operands, respectively. The mask itself
    /// is read in the parent region.
    pub(crate) fn split(&mut self, parent: Region, mask: M) -> [Region; 2] {
        *self
            .children
            .entry((parent, mask))
            .or_insert_with(|| [(); 2].map(|()| Region(self.paths.grow(parent.0))))
    }

    pub(crate) fn enclosing(&self, a: Region, b: Region) -> Region {
        Region(self.paths.common_ancestor(a.0, b.0))
    }

    /// The arm visible at `owner` that encloses `reader`, if it lies below it.
    pub(crate) fn child_toward(&self, owner: Region, reader: Region) -> Option<Region> {
        self.paths.child_toward(owner.0, reader.0).map(Region)
    }

    pub(crate) fn len(&self) -> usize {
        self.paths.len()
    }
}
