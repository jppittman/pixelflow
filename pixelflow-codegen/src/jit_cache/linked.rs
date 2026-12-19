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
        "linked code for a {:?} lattice was compiled from a different kernel than the one \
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

