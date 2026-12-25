//! Code linked into the binary at build time, made the compile of the
//! kernel it was emitted from (`crate::aot::link`).

use std::sync::Arc;

use pixelflow_ir::{Kernel, LatticeShape};

use super::{Plan, cache, plan};
use crate::emit::CompiledKernel;

/// Answer every request for `kernel` at `shape` with `code` (see
/// `crate::aot::link`).
///
/// # Panics
///
/// When `digest` is not the key's: the code is another kernel's.
pub(crate) fn install(
    kernel: &Kernel,
    shape: LatticeShape,
    digest: u64,
    code: impl FnOnce(usize) -> CompiledKernel,
) {
    let Plan { buffers, key, .. } = plan(kernel, shape);
    assert_eq!(
        key.digest(),
        digest,
        "linked code for a {:?} lattice was compiled from a different kernel or pricing checkpoint than the one \
         linking it; rebuild the crate that emitted it",
        shape.extent()
    );
    let code = Arc::new(code(buffers.len()));
    let mut cache = cache();
    if let Some(resident) = cache.entries.get(&key) {
        let mut rows = resident
            .entry
            .rows
            .0
            .lock()
            .expect("jit_cache: poisoned compilation slot");
        rows.get_or_insert_with(|| Arc::clone(&code));
    }
    cache.linked.insert(key, code);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::named_rows::test_checkpoints;
    use crate::jit_cache::{Cache, Linked, key_digest, rows};
    use std::num::NonZeroUsize;

    const SHAPE: LatticeShape = LatticeShape::new([32, 3]);

    fn applied() -> Kernel {
        Kernel::x().sub(&Kernel::y()).at(Kernel::y(), Kernel::x())
    }

    #[test]
    fn named_rows_reuse_identical_links_but_never_the_expansion() {
        let mut cache = Cache::new(NonZeroUsize::new(4).unwrap());
        let mut compile = |kernel: &Kernel| {
            let Plan {
                buffers,
                uniforms,
                key,
            } = plan(kernel, SHAPE);
            let (entry, evicted) = cache.lookup(key);
            assert!(evicted.is_none());
            rows(
                Linked {
                    kernel: entry,
                    buffers,
                    uniforms,
                },
                kernel,
                SHAPE,
            )
            .expect("compile the row entry")
            .kernel
        };
        for (first, second) in [
            (applied(), applied()),
            (Kernel::x().sin().by_ref(), Kernel::x().sin().by_ref()),
        ] {
            let flat = first.linked();
            let named = plan(&first, SHAPE).key;
            let plain = plan(&flat, SHAPE).key;
            assert_eq!(named.expanded, plain.expanded);
            assert!(named.as_written.is_some() && plain.as_written.is_none());
            assert_eq!(plain.row_checkpoint, None);
            assert_eq!(
                named.row_checkpoint.is_some(),
                option_env!("PF_PRICING") == Some("learned")
            );
            let artifact = crate::aot::compile(&first, SHAPE.extent()).expect("compile all tiers");
            assert_eq!(artifact.digest, key_digest(&second, SHAPE));
            assert_ne!(artifact.digest, key_digest(&flat, SHAPE));
            let code = compile(&first);
            assert!(Arc::ptr_eq(&code, &compile(&second)));
            assert!(!Arc::ptr_eq(&code, &compile(&flat)));
        }
        assert_eq!((cache.stats().hits, cache.stats().misses), (2, 4));
    }

    #[test]
    #[should_panic(expected = "different kernel or pricing checkpoint")]
    fn named_link_refuses_the_other_pricing_mode_before_loading_code() {
        let kernel = applied();
        let mut other = plan(&kernel, SHAPE).key;
        other.row_checkpoint = match other.row_checkpoint {
            Some(_) => None,
            None => Some(test_checkpoints().0),
        };
        install(&kernel, SHAPE, other.digest(), |_| {
            panic!("loaded stale code")
        });
    }

    #[test]
    #[should_panic(expected = "different kernel or pricing checkpoint")]
    fn named_link_refuses_a_different_checkpoint_before_loading_code() {
        let kernel = applied();
        let mut other = plan(&kernel, SHAPE).key;
        other.row_checkpoint = Some(test_checkpoints().1);
        install(&kernel, SHAPE, other.digest(), |_| {
            panic!("loaded stale code")
        });
    }
}
