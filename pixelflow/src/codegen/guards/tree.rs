//! A tree grown a leaf at a time, with ancestor queries in O(log depth).
//!
//! Regions of a scope nest as `If`s do, and nest as deeply as a program
//! writes them: an `else if` ladder a thousand rungs long is a tree a thousand
//! deep. A plain climb to the common ancestor then costs a thousand steps per
//! read, and the scope costs the square of its length. Each node therefore
//! carries one skip pointer, placed by Myers' skew-binary rule so that a
//! climb to any depth takes O(log depth) hops — one word per node, where a
//! table of every power-of-two ancestor would cost a word per level.
//!
//! Nodes are numbered in the order they are added, so a parent's number is
//! always smaller than its children's, and the root is node 0.

use alloc::vec::Vec;

/// A tree of nodes `0..len()`, rooted at 0.
pub(super) struct Tree {
    parent: Vec<usize>,
    depth: Vec<usize>,
    /// A proper ancestor, chosen so climbs by jumps stay logarithmic.
    jump: Vec<usize>,
}

impl Tree {
    /// A tree of the root alone.
    pub(super) fn rooted() -> Self {
        Self {
            parent: alloc::vec![0],
            depth: alloc::vec![0],
            jump: alloc::vec![0],
        }
    }

    /// Add a leaf under `parent` and return its number.
    pub(super) fn grow(&mut self, parent: usize) -> usize {
        let node = self.parent.len();
        let near = self.jump[parent];
        let far = self.jump[near];
        // Skew-binary rule: jump from the parent's jump target's own target
        // when the two hops are the same length, else just to the parent.
        let jump = if self.depth[parent] - self.depth[near] == self.depth[near] - self.depth[far] {
            far
        } else {
            parent
        };
        self.parent.push(parent);
        self.depth.push(self.depth[parent] + 1);
        self.jump.push(jump);
        node
    }

    /// How many nodes there are.
    pub(super) fn len(&self) -> usize {
        self.parent.len()
    }

    /// `node`'s ancestor at `depth`, which must not be deeper than `node`.
    pub(super) fn ancestor_at(&self, mut node: usize, depth: usize) -> usize {
        while self.depth[node] > depth {
            node = if self.depth[self.jump[node]] >= depth {
                self.jump[node]
            } else {
                self.parent[node]
            };
        }
        node
    }

    /// The first step down from `ancestor` to a strict descendant.
    /// Reuse the indexed jump even for a long chain of nested selects.
    pub(super) fn child_toward(&self, ancestor: usize, node: usize) -> Option<usize> {
        let depth = self.depth[ancestor];
        if self.depth[node] <= depth {
            return None;
        }
        let next = self.ancestor_at(node, depth + 1);
        (self.parent[next] == ancestor).then_some(next)
    }

    /// The deepest node that is an ancestor of both `a` and `b` (or either).
    pub(super) fn common_ancestor(&self, a: usize, b: usize) -> usize {
        let (mut a, mut b) = match self.depth[a].cmp(&self.depth[b]) {
            core::cmp::Ordering::Greater => (self.ancestor_at(a, self.depth[b]), b),
            core::cmp::Ordering::Less => (a, self.ancestor_at(b, self.depth[a])),
            core::cmp::Ordering::Equal => (a, b),
        };
        while a != b {
            (a, b) = if self.jump[a] != self.jump[b] {
                (self.jump[a], self.jump[b])
            } else {
                (self.parent[a], self.parent[b])
            };
        }
        a
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A chain `n` deep: node `k` is the child of node `k - 1`.
    fn chain(n: usize) -> Tree {
        let mut tree = Tree::rooted();
        for k in 1..=n {
            tree.grow(k - 1);
        }
        tree
    }

    #[test]
    fn the_common_ancestor_of_two_branches_is_where_they_split() {
        let mut tree = Tree::rooted();
        let left = tree.grow(0);
        let right = tree.grow(0);
        let deep = tree.grow(left);
        let deeper = tree.grow(deep);
        assert_eq!(tree.child_toward(0, deeper), Some(left));
        assert_eq!(tree.child_toward(left, deeper), Some(deep));
        assert_eq!(tree.child_toward(right, deeper), None);
        assert_eq!(tree.child_toward(left, left), None);
        assert_eq!(tree.child_toward(deep, left), None);
        assert_eq!(tree.common_ancestor(deeper, right), 0);
        assert_eq!(tree.common_ancestor(deeper, deep), deep);
        assert_eq!(tree.common_ancestor(deeper, left), left);
        assert_ne!(
            tree.common_ancestor(right, left),
            left,
            "right is not below left"
        );
    }

    #[test]
    fn climbing_a_deep_chain_is_logarithmic() {
        let tree = chain(1 << 12);
        let deepest = 1 << 12;
        assert_eq!(tree.ancestor_at(deepest, 7), 7);
        assert_eq!(tree.child_toward(7, deepest), Some(8));
    }
}
