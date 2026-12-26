//! Global JIT compile cache: share identical kernels while resident.
//!
//! Skipping codegen entirely avoids recompiling a kernel that was already
//! compiled. The macro-emitted builders can hit this frequently: every
//! call of an N-param builder with the same arguments (window resizes), and
//! every structurally identical glyph kernel in a bake sweep, produces a
//! byte-identical schedule.
//!
//! The key is [`Term::canonical`](pixelflow_ir::Term::canonical)'s — a kernel's identity is not
//! codegen's private business, so it lives at the bottom of the dependency
//! graph where a `Ref` can name into it too
//! (docs/language/2026-09-09-composition-is-linking.md §2). This cache is one
//! consumer of it.
//!
//! Keys are the [`LatticeShape`] the kernel is compiled for — its extents,
//! so a lattice of a different size is a different kernel and a window
//! resize recompiles, by decision — plus the **canonical form of the
//! reachable subgraph**: a post-order walk from the root with structurally
//! equal subterms hash-consed, so neither construction garbage (dead nodes
//! left behind by `substitute_vars_with` / splicing rebuilds) nor the order a
//! builder pushed the live nodes in perturbs the key, and logically
//! identical kernels hit regardless of build history. Keys are compared by
//! full equality — a hash collision can cause a wasted probe, never wrong
//! code.
//!
//! ## The link step
//!
//! A kernel that reads a buffer or a uniform names it by *identity*, and
//! identities are minted per instance — so keyed by identity, two
//! compositions of the same shape would never share code. They share it
//! instead by **dense slot**: the same canonical traversal that produces the
//! key numbers each distinct buffer and uniform identity by first
//! occurrence, and that numbering is what the emitted code is compiled
//! against — the buffer's context entry, the uniform's offset in the block.
//! The traversal is a function of structure alone, so the same shape gets
//! the same numbering, and a thousand circles differing only in which
//! instances they read are one compile. What differs between them is the
//! [`Linked`] table handed back with the code: which identity each slot
//! binds, which the caller uses to build the context and the block.
//!
//! Buffer *extents* stay in the key. Two kernels over buffers of different
//! shapes are different code, since the shape is what the address arithmetic
//! was folded against.
//!
//! Each key has independent lazy slots for source rows, extracted rows and
//! pixel tiles. A scene can search a frame shape without emitting a row entry
//! for that shape.
//! The least recently used key is evicted at 256 resident keys by default.
//! Set PF_JIT_CAPACITY at build time to tune this limit. Set PF_JIT_REPORT_EVERY
//! to a positive lookup interval to print cache snapshots, or poll [stats].
//! Eviction releases only the cache reference. Live callers keep their code.

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::vec::Vec;

use crate::emit;
use crate::emit::CompiledKernel;
use crate::error::CompileError;
use pixelflow_ir::LatticeShape;
use pixelflow_ir::arena::{BufferDecl, UniformDecl};

/// Decoding build-local, already selected lattice programs.
pub mod archive;
mod images;
pub(crate) use images::Band;
pub use images::{FrameImages, Padding};

// Only callers of the same entry wait for compilation. A failed attempt
// returns its error and leaves the slot available for a retry.
struct Slot<T>(Mutex<Option<T>>);
impl<T: Clone> Slot<T> {
    fn get(&self, build: impl FnOnce() -> Result<T, CompileError>) -> Result<T, CompileError> {
        let mut slot = self.0.lock().expect("jit_cache: poisoned compilation slot");
        if let Some(value) = slot.as_ref() {
            return Ok(value.clone());
        }
        let value = build()?;
        *slot = Some(value.clone());
        Ok(value)
    }
}

struct CpuEntry {
    code_bytes: AtomicUsize,
    rows: Slot<Arc<CompiledKernel>>,
    extracted: Slot<Arc<CompiledKernel>>,
    pixels: Slot<Option<Arc<PixelTile>>>,
}

impl CpuEntry {
    fn record(&self, code: &CompiledKernel) {
        let bytes = code.as_bytes().len();
        self.code_bytes.fetch_add(bytes, Ordering::Relaxed);
    }
}

/// Key lookups include requests for any of the three lazy slots. A hit can
/// still require compiling a different slot for the same key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Maximum number of resident keys.
    pub capacity: usize,
    /// Keys currently indexed by the cache.
    pub resident: usize,
    /// Lookups that reused a resident key.
    pub hits: u64,
    /// Admissions, including re-admissions after eviction.
    pub misses: usize,
    /// Keys removed to make space for new keys.
    pub evictions: usize,
    /// Allocated canonical key buffers, excluding map and object overhead.
    pub key_bytes: usize,
    /// Emitted bytes in resident slots, excluding page padding, external
    /// handles to evicted code and any host-side copies.
    pub code_bytes: usize,
}

struct Resident {
    last_use: u64,
    entry: Arc<CpuEntry>,
}

struct Cache {
    entries: HashMap<CacheKey, Resident>,
    capacity: NonZeroUsize,
    clock: u64,
    misses: usize,
    report_every: Option<NonZeroUsize>,
}

impl Cache {
    fn new(capacity: NonZeroUsize) -> Self {
        Self {
            entries: HashMap::new(),
            capacity,
            clock: 0,
            misses: 0,
            report_every: None,
        }
    }

    fn stats(&self) -> CacheStats {
        let mut stats = CacheStats {
            capacity: self.capacity.get(),
            resident: self.entries.len(),
            hits: self.clock - self.misses as u64,
            misses: self.misses,
            evictions: self.misses - self.entries.len(),
            ..CacheStats::default()
        };
        for (key, resident) in &self.entries {
            stats.key_bytes +=
                key.expanded.capacity() + key.as_written.as_ref().map_or(0, Vec::capacity);
            stats.code_bytes += resident.entry.code_bytes.load(Ordering::Relaxed);
        }
        stats
    }

    fn lookup(&mut self, key: CacheKey) -> (Arc<CpuEntry>, Option<Resident>) {
        self.clock = self
            .clock
            .checked_add(1)
            .expect("JIT lookup counter exhausted");
        if let Some(hit) = self.entries.get_mut(&key) {
            hit.last_use = self.clock;
            return (Arc::clone(&hit.entry), None);
        }
        self.misses = self
            .misses
            .checked_add(1)
            .expect("JIT admission counter exhausted");
        // Scan only on a full-cache miss. Hits never allocate a recency node
        // or copy a potentially large canonical key into a second index.
        let evicted = (self.entries.len() == self.capacity.get()).then(|| {
            let oldest = self
                .entries
                .values()
                .map(|r| r.last_use)
                .min()
                .expect("full JIT cache must have a resident");
            self.entries
                .extract_if(|_, r| r.last_use == oldest)
                .next()
                .expect("missing least recently used JIT entry")
                .1
        });
        let linked = crate::linker::LinkRegistry::global().lookup_compiled(&key);
        let entry = Arc::new(CpuEntry {
            code_bytes: AtomicUsize::new(0),
            rows: Slot(Mutex::new(linked)),
            extracted: Slot(Mutex::new(None)),
            pixels: Slot(Mutex::new(None)),
        });
        let resident = Resident {
            last_use: self.clock,
            entry: Arc::clone(&entry),
        };
        assert!(
            self.entries.insert(key, resident).is_none(),
            "duplicate JIT admission"
        );
        (entry, evicted)
    }
}

static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();

fn cache() -> std::sync::MutexGuard<'static, Cache> {
    CACHE
        .get_or_init(|| {
            let capacity = option_env!("PF_JIT_CAPACITY")
                .unwrap_or("256")
                .parse()
                .expect("PF_JIT_CAPACITY must be a positive integer");
            let mut cache = Cache::new(capacity);
            cache.report_every = option_env!("PF_JIT_REPORT_EVERY").map(|s| {
                s.parse()
                    .expect("PF_JIT_REPORT_EVERY must be a positive integer")
            });
            Mutex::new(cache)
        })
        .lock()
        .expect("jit_cache: lock poisoned")
}

/// Snapshot of cache residency and cumulative activity. Byte totals sample
/// each entry independently while concurrent compilations may finish.
#[must_use]
pub fn stats() -> CacheStats {
    cache().stats()
}

/// If `key` is already resident in the process-wide compile cache with an empty
/// row slot, seed that slot with the linked `code` installed in
/// [`crate::linker::LinkRegistry::global`].
pub(crate) fn seed_resident_rows(key: &CacheKey, code: &Arc<CompiledKernel>) {
    if let Some(cache_lock) = CACHE.get() {
        let cache = cache_lock.lock().expect("jit_cache: lock poisoned");
        if let Some(resident) = cache.entries.get(key) {
            let mut rows = resident
                .entry
                .rows
                .0
                .lock()
                .expect("jit_cache: poisoned compilation slot");
            rows.get_or_insert_with(|| Arc::clone(code));
        }
    }
}

/// Inner CPU loop for complete aligned rectangles on the compiled pixel grid.
/// Buffer slots follow the row program. Tile indices precede caller uniforms.
pub struct PixelTile {
    /// Code compiled for exactly `extent`.
    pub code: CompiledKernel,
    /// Width and height written by one invocation.
    pub extent: [usize; 2],
    /// Index axes in the order expected by the private uniform prefix.
    pub axes: Vec<usize>,
}

/// Compiled code plus the link: which identity each slot the code was
/// compiled against binds.
///
/// The code is shared through the cache with every kernel of the same shape;
/// the link is this kernel's own. A caller builds the context from
/// `buffers` in slot order, and the block from `uniforms` in offset order —
/// the block pointer goes in the context entry after the last buffer, and
/// only when `uniforms` is non-empty.
pub struct Linked<T = Arc<CompiledKernel>> {
    /// The shared code.
    pub kernel: T,
    /// The buffer each context slot binds, in slot order.
    pub buffers: Vec<BufferDecl>,
    /// The uniform each block offset holds, in offset order.
    pub uniforms: Vec<UniformDecl>,
}

use pixelflow_ir::{ExprArena, ExprId, Kernel};

use pixelflow_search::egraph::decision::SearchModel;
use pixelflow_search::runtime::tiles::{PixelCost, TilePlan};

use crate::backend::Backend;
pub(crate) trait Schedule: PixelCost {
    // Both backends bind a private quotient prefix followed by the same
    // caller ABI as the frame. Only the target knows where indices live.
    fn schedule_with_search(
        &self,
        kernel: &Kernel,
        shape: LatticeShape,
        pricing: pixelflow_search::runtime::RowPricing<'_>,
    ) -> Result<Option<TilePlan>, CompileError>
    where
        Self: Sized,
    {
        let Some(mut plan) = pricing
            .pixel_tile(self, kernel.term(), shape.extent())
            .map_err(CompileError::Optimization)?
        else {
            return Ok(None);
        };
        let link = &kernel.link_signature().expanded;
        let mut slots = plan.arena.uniforms()[..plan.axes.len()].to_vec();
        slots.extend_from_slice(&link.uniforms);
        (plan.arena, plan.root) = plan.arena.relink(plan.root, &link.buffers, &slots);
        Ok(Some(plan))
    }
}
impl<T: PixelCost> Schedule for T {}
pub(crate) struct Cpu;
impl PixelCost for Cpu {
    fn frame_cost(&self, frame: &TilePlan) -> u128 {
        frame.cost
    }
    fn tile_cost(&self, tile: &TilePlan) -> Option<u128> {
        Some(tile.cost)
    }
}
impl Backend for Cpu {
    type Program = emit::CompileResult;
    type Error = CompileError;
    fn row_lanes(&self) -> core::num::NonZeroU32 {
        core::num::NonZeroU32::new((crate::jit_vector_bytes() / size_of::<u32>()) as u32)
            .expect("SIMD lanes")
    }
    fn search_model(&self) -> &'static pixelflow_search::egraph::decision::SearchModel {
        crate::platform_search_model()
    }
    fn emit(
        &self,
        arena: &ExprArena,
        root: ExprId,
        shape: LatticeShape,
    ) -> Result<Self::Program, CompileError> {
        crate::host_policy::compile(arena, root, shape)
    }
}

pub(crate) struct Plan {
    pub buffers: Vec<BufferDecl>,
    pub uniforms: Vec<UniformDecl>,
    pub(crate) key: CacheKey,
}

pub(crate) fn plan(kernel: &Kernel, shape: LatticeShape) -> Plan {
    let signature = kernel.link_signature();
    Plan {
        buffers: signature.expanded.buffers.clone(),
        uniforms: signature.expanded.uniforms.clone(),
        key: CacheKey {
            expanded: signature.expanded.key.clone(),
            shape,
            as_written: signature.composition.clone(),
            row_checkpoint: crate::host_policy::checkpoint(kernel),
        },
    }
}

/// Compile a [`Kernel`] to an executable [`CompiledKernel`]
/// for a lattice of the given `shape`, sharing previously compiled code for
/// canonically identical kernels at the same extents.
///
/// The returned `Arc` is the shared handle — two constructions of the same
/// kernel at the same shape yield pointer-equal manifolds while resident — and the link
/// beside it says what this construction's slots bind. A fold whose bound is a
/// value compiles inside its guard (`Kernel::over_values`), and every count it
/// is run with shares the one program.
///
/// # Errors
///
/// Whatever optimization or the lattice emitter reports.
///
/// # Panics
///
/// Panics if the arena — as handed in, or as saturation leaves it — names a
/// retired coordinate axis (`Var(2)`/`Var(3)`, the old Z and W), or if `shape`
/// has a zero extent, which has no sample to compute, or if a fold's bound is
/// a mask an emitter holds as one, which is refused by name (`BoundSort`) at
/// either end on every tier, since a mask names no count.
/// `Kernel::over_values` takes no such bound, but a kernel adopted with
/// `Kernel::from_parts` can carry one. The assertions live one layer down, in
/// the lattice emitter, because that is the boundary every route to machine code
/// passes through and this is only one of them.
pub fn compile(kernel: &pixelflow_ir::Kernel, shape: LatticeShape) -> Result<Linked, CompileError> {
    rows(lookup(kernel, shape), kernel, shape)
}

/// Select a legal contraction grouping for this target before the normal
/// optimized compile. The resulting expression and grid use the ordinary
/// cache key. Only the selected kernel enters runtime search.
///
/// # Errors
/// As for [compile].
///
/// # Panics
/// As for [pixelflow_search::contraction::Weights::select] and [compile].
pub fn compile_contraction<A: pixelflow_ir::contraction::Algebra>(
    product: &pixelflow_ir::Contraction<A>,
) -> Result<Linked, CompileError> {
    use pixelflow_search::contraction::Weights;
    let model = crate::platform_cost_model();
    let lanes = core::num::NonZeroU32::new((crate::jit_vector_bytes() / size_of::<u32>()) as u32)
        .expect("a SIMD vector holds a word");
    let selected = Weights::for_target(model).select(product, model, lanes);
    compile(&selected.kernel, product.shape())
}

// Sharing an image never shares the request's input identities.
fn explicit<T>(kernel: &Kernel, program: T) -> Linked<T> {
    let abi = &kernel.link_signature().expanded;
    Linked {
        kernel: program,
        buffers: abi.buffers.clone(),
        uniforms: abi.uniforms.clone(),
    }
}

/// Price compatible row code and fresh search with the frame policy.
///
/// # Errors
/// Returns the optimizer or target emission error.
pub fn compile_with_schedule(
    kernel: &Kernel,
    shape: LatticeShape,
    model: &SearchModel,
) -> Result<Linked, CompileError> {
    FrameImages::new(Some(model)).rows(kernel, shape)
}

pub use pixelflow_search::runtime::SamplingGrid as Grid;

/// Price a shared strip before splitting an already selected pixel field
/// into worker bands. The backend supplies the width for this target.
#[must_use]
pub fn placed_key(
    field: &Kernel,
    grid: Grid,
    model: &SearchModel,
) -> Option<pixelflow_search::representation::JointKey> {
    pixelflow_search::runtime::RowPricing {
        lanes: Cpu.row_lanes(),
        model,
    }
    .placed_key(field, grid)
}

/// Native row programs specialized to an exact sampling grid.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub mod grid {
    use super::{CompileError, CompiledKernel, Kernel, Linked, SearchModel, emit, explicit};
    use pixelflow_search::representation::JointKey;

    pub use super::Grid;

    /// Dynamic inputs of a grid entry. The origin is fixed by compilation.
    #[derive(Clone, Copy, Debug)]
    pub struct GridInputs {
        /// One base pointer per buffer slot, in slot order.
        pub tables: *const *const f32,
        /// Pointer to the uniform block in declaration order.
        pub uniforms: *const f32,
    }

    /// Native rows bound to one lattice region. Keeping the origin with
    /// the executable prevents calling specialized rows at a different grid.
    pub struct GridRows {
        code: CompiledKernel,
        grid: Grid,
        strip: Option<Strip>,
    }

    /// The immutable word for each reachable code, in increasing order.
    struct Strip {
        key: JointKey,
        words: Box<[u32]>,
    }

    impl Strip {
        fn fill(key: JointKey, producer: &CompiledKernel, grid: Grid) -> Self {
            assert_eq!(producer.tables, 0, "a joint producer cannot read a table");
            let count = key.keys() as usize;
            let mut words = vec![0_u32; count].into_boxed_slice();
            let ctx = emit::CallContext {
                tables: core::ptr::null(),
                uniforms: core::ptr::null(),
                origin: grid.origin.as_ptr(),
            };
            // SAFETY: the selected field has no captures. The same bound
            // origin is live here and the emitted producer writes count
            // words in a single row, including any partial final vector.
            unsafe { producer.call_tables(ctx, words.as_mut_ptr().cast(), count) }
            Self { key, words }
        }
    }

    impl GridRows {
        /// The selected joint projection, or None for direct execution.
        /// A projected entry has already computed one output word per key.
        #[must_use]
        pub fn joint_key(&self) -> Option<&JointKey> {
            self.strip.as_ref().map(|s| &s.key)
        }

        /// The selected implementation, including its constant pool.
        /// For a materialized grid these are the one-row producer bytes.
        /// Use [Self::call] to render the complete grid in either case.
        #[must_use]
        pub fn as_bytes(&self) -> &[u8] {
            self.code.as_bytes()
        }

        /// Run on the bound region.
        ///
        /// # Safety
        /// The table and uniform requirements of [CompiledKernel::call_tables]
        /// apply. The entry supplies its bound origin. For the original W by H
        /// grid, `out` must be writable for (H − 1) × pitch + W aligned words.
        /// Pitch is in f32 elements, including any row padding.
        pub unsafe fn call(&self, inputs: GridInputs, out: *mut f32, pitch: usize) {
            if let Some(strip) = &self.strip {
                let [width, height] = self.grid.shape.extent().map(|n| n as usize);
                for y in 0..height {
                    let offset = y * strip.key.step() as usize;
                    let row = &strip.words[offset..offset + width];
                    // SAFETY: the caller supplies each writable row. The
                    // source belongs to this grid and cannot alias that
                    // output. Only the active words are copied.
                    unsafe {
                        out.add(y * pitch)
                            .cast::<u32>()
                            .copy_from_nonoverlapping(row.as_ptr(), width);
                    }
                }
                return;
            }
            let ctx = emit::CallContext {
                tables: inputs.tables,
                uniforms: inputs.uniforms,
                origin: self.grid.origin.as_ptr(),
            };
            // SAFETY: the origin lives through the synchronous call. The
            // remaining pointers are covered by the caller's contract.
            unsafe { self.code.call_tables(ctx, out, pitch) }
        }
    }

    /// Price a row implementation on one sampling grid. The same model and
    /// extraction as unrestricted rows apply. A constant induction seed would
    /// be invalid at another origin, so this entry stays out of the general cache.
    ///
    /// # Errors
    /// Reports the same failures as [super::compile].
    ///
    /// # Panics
    /// Panics if either extent is zero or either origin coordinate is nonfinite.
    pub fn compile_grid(
        kernel: &Kernel,
        grid: Grid,
        model: &SearchModel,
    ) -> Result<Linked<GridRows>, CompileError> {
        assert!(!grid.shape.extent().contains(&0), "empty sampling grid");
        assert!(
            grid.origin.into_iter().all(f32::is_finite),
            "nonfinite sampling origin"
        );
        let (result, key) = crate::pipeline::ScheduledRows { kernel, model }.grid(grid)?;
        let strip = key.map(|key| Strip::fill(key, &result.code, grid));
        Ok(explicit(
            kernel,
            GridRows {
                code: result.code,
                grid,
                strip,
            },
        ))
    }
}

/// Price selected code and fresh emission without reopening search.
///
/// # Errors
/// Returns the target emission error.
#[cfg(test)]
fn compile_extracted_with_schedule(
    kernel: &Kernel,
    shape: LatticeShape,
    model: &SearchModel,
) -> Result<Linked, CompileError> {
    FrameImages::new(Some(model)).extracted(kernel, shape)
}

fn selected_rows(
    kernel: &Kernel,
    shape: LatticeShape,
    model: &SearchModel,
) -> Result<Arc<CompiledKernel>, CompileError> {
    let abi = &kernel.link_signature().expanded;
    let mut arena = ExprArena::new();
    let root = arena.splice_term(kernel.linked().term());
    let (arena, root) = arena.relink(root, &abi.buffers, &abi.uniforms);
    Ok(Arc::new(
        FrameImages::new(Some(model))
            .profile_extracted(arena.term(root), shape)?
            .code,
    ))
}

/// Specialize a previously extracted expression without repeating search.
///
/// # Errors
/// Returns the target emitter's error.
fn compile_extracted(kernel: &Kernel, shape: LatticeShape) -> Result<Linked, CompileError> {
    let Linked {
        kernel: entry,
        buffers,
        uniforms,
    } = lookup(kernel, shape);
    let code = entry.extracted.get(|| {
        let code = selected_rows(kernel, shape, Cpu.search_model())?;
        entry.record(&code);
        Ok(code)
    })?;
    Ok(Linked {
        kernel: code,
        buffers,
        uniforms,
    })
}

fn rows(
    link: Linked<Arc<CpuEntry>>,
    kernel: &Kernel,
    shape: LatticeShape,
) -> Result<Linked, CompileError> {
    let Linked {
        kernel: entry,
        buffers,
        uniforms,
    } = link;
    let code = entry.rows.get(|| {
        let code = Cpu.compile_rows(kernel, shape)?.code;
        entry.record(&code);
        Ok(Arc::new(code))
    })?;
    Ok(Linked {
        kernel: code,
        buffers,
        uniforms,
    })
}

/// Largest linked row entry for this expression and binding layout
/// whose whole rectangle fits within both limits. The ordinary lookup
/// still verifies the full key including the chosen shape.
#[must_use]
pub fn linked_tile(kernel: &Kernel, limit: [u32; 2]) -> Option<[u32; 2]> {
    crate::linker::LinkRegistry::global().linked_tile(kernel, limit)
}

fn lookup(kernel: &Kernel, shape: LatticeShape) -> Linked<Arc<CpuEntry>> {
    let Plan {
        buffers,
        uniforms,
        key,
    } = plan(kernel, shape);
    let mut cache = cache();
    let (entry, evicted) = cache.lookup(key);
    let report = cache
        .report_every
        .filter(|n| cache.clock.is_multiple_of(n.get() as u64))
        .map(|_| cache.stats());
    drop(cache);
    // Reclaim executable pages and perform I/O outside the global lock.
    drop(evicted);
    if let Some(snapshot) = report {
        eprintln!("PixelFlow JIT {snapshot:?}");
    }
    Linked {
        kernel: entry,
        buffers,
        uniforms,
    }
}

/// Compile the general row entry and, for pixel sampling, a profitable tile.
/// The two entries always agree on the public binding layout.
///
/// # Errors
/// Returns the optimizer or emission error for either entry.
pub fn compile_pixels(
    kernel: &Kernel,
    shape: LatticeShape,
) -> Result<(Linked, Option<Arc<PixelTile>>), CompileError> {
    let link = lookup(kernel, shape);
    let tile = pixel_tile_for(&link, kernel, shape)?;
    Ok((rows(link, kernel, shape)?, tile))
}

/// Search the whole image for a profitable tile without demanding a
/// full-frame row entry. The scheduler supplies row shapes independently.
///
/// # Errors
/// Returns the optimizer or tile emission error.
pub fn plan_pixels(
    kernel: &Kernel,
    shape: LatticeShape,
) -> Result<Linked<Option<Arc<PixelTile>>>, CompileError> {
    let link = lookup(kernel, shape);
    let tile = pixel_tile_for(&link, kernel, shape)?;
    Ok(Linked {
        kernel: tile,
        buffers: link.buffers,
        uniforms: link.uniforms,
    })
}

/// Price compatible tile code and fresh traversal with the frame policy.
///
/// # Errors
/// Returns the optimizer or target emission error.
pub fn plan_pixels_with_schedule(
    kernel: &Kernel,
    shape: LatticeShape,
    model: &SearchModel,
) -> Result<Linked<Option<Arc<PixelTile>>>, CompileError> {
    FrameImages::new(Some(model)).pixels(kernel, shape)
}

fn pixel_tile_for(
    link: &Linked<Arc<CpuEntry>>,
    kernel: &Kernel,
    shape: LatticeShape,
) -> Result<Option<Arc<PixelTile>>, CompileError> {
    link.kernel.pixels.get(|| {
        extract_tile(kernel, shape)?
            .map(|tile| {
                let pixels = tile.emit()?;
                link.kernel.record(&pixels.code);
                Ok(Arc::new(pixels))
            })
            .transpose()
    })
}

/// A tile selected at the full image extent, before target code emission.
pub struct TileShader {
    pub arena: ExprArena,
    pub root: ExprId,
    pub extent: [u32; 2],
    pub axes: Vec<usize>,
}
impl TileShader {
    /// Compile the already selected traversal with its private uniform prefix.
    fn emit(&self) -> Result<PixelTile, CompileError> {
        self.emit_with_schedule(Cpu.search_model())
    }

    fn emit_with_schedule(&self, model: &SearchModel) -> Result<PixelTile, CompileError> {
        let code = Cpu
            .scheduled_emit(
                self.arena.term(self.root),
                LatticeShape::new(self.extent),
                model,
            )?
            .code;
        Ok(PixelTile {
            code,
            extent: self.extent.map(|n| n as usize),
            axes: self.axes.clone(),
        })
    }
}

/// Select a tile once, using the same slot order as ordinary row code.
pub fn extract_tile(
    kernel: &Kernel,
    shape: LatticeShape,
) -> Result<Option<TileShader>, CompileError> {
    selected_tile(kernel, shape, SearchModel::production())
}

fn selected_tile(
    kernel: &Kernel,
    shape: LatticeShape,
    model: &SearchModel,
) -> Result<Option<TileShader>, CompileError> {
    let pricing = pixelflow_search::runtime::RowPricing {
        lanes: Cpu.row_lanes(),
        model,
    };
    Ok(Cpu.schedule_with_search(kernel, shape, pricing)?.map(|p| {
        let mut extent = p.tile;
        // A vertical strip has no Y quotient. Split it into worker claims.
        if !p.axes.contains(&1) {
            extent[1] = extent[1].min(DEFAULT_BAND_ROWS);
        }
        TileShader {
            arena: p.arena,
            root: p.root,
            extent,
            axes: p.axes,
        }
    }))
}

/// Emit an extracted row expression in an already linked slot order.
fn emit_rows(
    arena: &ExprArena,
    root: ExprId,
    shape: LatticeShape,
) -> Result<Arc<CompiledKernel>, CompileError> {
    Ok(Arc::new(Cpu.emit(arena, root, shape)?.code))
}

/// Default CPU claim height for an unconstrained row traversal.
pub const DEFAULT_BAND_ROWS: u32 = 8;

/// The compile cache's key: what the code is a function of.
///
/// Without units that is the expanded kernel's structure and the shape.
/// **With units it is also where they are.** The expanded structure cannot
/// say: `body` and `body.by_ref()` expand alike and are different programs,
/// since a unit is optimized by itself, so on that key whichever compiled
/// first would answer for both and the bytes would depend on compile order.
/// `as_written` — the kernel's own canonical bytes, in which a `Ref` is its
/// referent's identity — says it, and is `None` for a kernel that names no
/// unit.
///
/// Applied bodies are keyed structurally. Their expanded key already
/// contains the slot layout, including sharing across the call boundary.
/// Explicit bare references retain their content identity.
/// Query parameters for matching linked tile keys in [`crate::linker::LinkRegistry`].
pub(crate) struct TileQuery<'a> {
    pub(crate) expanded: &'a [u8],
    pub(crate) as_written: Option<&'a [u8]>,
    pub(crate) checkpoint: Option<u64>,
    pub(crate) limit: [u32; 2],
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct CacheKey {
    expanded: Vec<u8>,
    shape: LatticeShape,
    as_written: Option<Vec<u8>>,
    /// Only the opt-in learned named row path carries a checkpoint.
    row_checkpoint: Option<u64>,
}

impl CacheKey {
    /// If this key matches `query` and fits within `query.limit`, return its extent.
    pub(crate) fn matches_tile(&self, query: &TileQuery<'_>) -> Option<[u32; 2]> {
        let [w, h] = self.shape.extent();
        (w <= query.limit[0]
            && h <= query.limit[1]
            && self.expanded.as_slice() == query.expanded
            && self.as_written.as_deref() == query.as_written
            && self.row_checkpoint == query.checkpoint)
            .then_some([w, h])
    }

    /// A digest of the key, the same in every process that builds the same
    /// kernel at the same shape: what a build records beside code it links,
    /// so the process that links it can check the code is this kernel's.
    pub(crate) fn digest(&self) -> u64 {
        let mut bytes = Vec::with_capacity(
            self.expanded.len() + self.as_written.as_ref().map_or(0, Vec::len) + 9,
        );
        bytes.extend_from_slice(&self.expanded);
        for extent in self.shape.extent() {
            bytes.extend_from_slice(&extent.to_le_bytes());
        }
        match &self.as_written {
            Some(written) => {
                bytes.push(1);
                bytes.extend_from_slice(written);
            }
            None => bytes.push(0),
        }
        if let Some(key) = self.row_checkpoint {
            bytes.extend_from_slice(b"named-neon-rows-v1");
            bytes.extend_from_slice(&key.to_le_bytes());
        }
        crate::fnv1a64(&bytes)
    }
}

/// The digest of the compile cache's key for `kernel` at `shape`: what
/// [`crate::linker::LinkRegistry::install_compiled`] checks linked code against.
#[must_use]
pub fn key_digest(kernel: &Kernel, shape: LatticeShape) -> u64 {
    plan(kernel, shape).key.digest()
}

/// Cumulative admissions, including recompiled keys. Benchmarks use
/// deltas to detect churn even after the cache fills. See [stats] for residency.
#[must_use]
pub fn entry_count() -> usize {
    cache().misses
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::Kernel;
    use pixelflow_ir::arena::{BufferIdentity, ExprArena, UniformIdentity};
    use pixelflow_ir::fold::{Binder, Bound, Fold, Monoid};
    use pixelflow_ir::key::Canonical;
    use pixelflow_ir::kind::OpKind;

    const TEST_SHAPE: LatticeShape = LatticeShape::new([64, 64]);

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    mod native {
        use super::*;

        #[test]
        #[should_panic(expected = "nonfinite sampling origin")]
        fn reject_nonfinite_grid_before_selection() {
            grid::compile_grid(
                &Kernel::x(),
                grid::Grid {
                    shape: TEST_SHAPE,
                    origin: [0., f32::NAN],
                },
                crate::platform_search_model(),
            )
            .expect("expected a grid precondition failure");
        }

        #[test]
        #[should_panic(expected = "empty sampling grid")]
        fn reject_empty_grid_before_selection() {
            grid::compile_grid(
                &Kernel::x(),
                grid::Grid {
                    shape: LatticeShape::new([0, 4]),
                    origin: [0.; 2],
                },
                crate::platform_search_model(),
            )
            .expect("expected a grid precondition failure");
        }

        #[test]
        fn a_joint_coordinate_cannot_cover_a_second_reader_or_a_capture() {
            let x = Kernel::x();
            let y = Kernel::y();
            let cut = x.add(&y.mul(&Kernel::constant(3.))).sin();
            let model = crate::platform_search_model();
            let grid = grid::Grid {
                shape: TEST_SHAPE,
                origin: [0.; 2],
            };
            let compile = |k: &Kernel| grid::compile_grid(k, grid, model).unwrap().kernel;
            let shared = compile(&cut);
            let key = shared
                .joint_key()
                .expect("one coordinate supplies the entire sine");
            assert_eq!((key.step(), key.keys()), (3, 253));
            let independent = cut.add(&x);
            assert!(compile(&independent).joint_key().is_none());
            let live = pixelflow_ir::Uniform::new(2.);
            assert!(compile(&cut.add(&live.kernel())).joint_key().is_none());
        }

        #[test]
        fn named_row_policy_separates_resident_keys_and_linked_digests() {
            let kernel = Kernel::x().sin().by_ref().add(&Kernel::y());
            let mut prior = plan(&kernel, TEST_SHAPE).key;
            assert_eq!(
                prior.row_checkpoint.is_some(),
                option_env!("PF_PRICING") == Some("learned")
            );
            assert_eq!(prior.digest(), key_digest(&kernel, TEST_SHAPE));
            prior.row_checkpoint = None;
            let mut first = prior.clone();
            first.row_checkpoint = Some(7);
            let mut second = first.clone();
            second.row_checkpoint = Some(8);
            assert!(prior != first && first != second);
            assert_ne!(prior.digest(), first.digest());
            assert_ne!(first.digest(), second.digest());
        }

        #[test]
        fn fresh_price_rejects_a_warm_image_and_runs_the_requested_schedule() {
            use std::collections::BTreeSet;
            let x = Kernel::x();
            let y = Kernel::y();
            let field = x.lt(&y).select(x.add(&y), x.mul(&y));
            let shape = LatticeShape::new([67, 5]);
            let prior = crate::platform_search_model();
            let original = compile(&field, shape).unwrap();
            let selected = compile_extracted(&field, shape).unwrap();
            let mut bytes = BTreeSet::new();
            for vectors in [1, 4] {
                let visited = Arc::new(Mutex::new(BTreeSet::new()));
                let log = visited.clone();
                let model = prior
                    .reweighted([
                        (("calls.reuse", "bytes"), 1),
                        (("interleave.single", "fixed"), u32::from(vectors != 1)),
                        (("interleave.pair", "fixed"), 1),
                        (("interleave.quad", "fixed"), u32::from(vectors != 4)),
                    ])
                    .unwrap()
                    .observe(move |o| {
                        log.lock().unwrap().insert(o.site.row());
                    });
                let changed = compile_with_schedule(&field, shape, &model).unwrap();
                assert!(!Arc::ptr_eq(&changed.kernel, &original.kernel));
                let visits = core::mem::take(&mut *visited.lock().unwrap());
                assert!(visits.contains("costs.extraction.ready"));
                assert!(visits.contains("allocation.vector_reserve"));
                let extracted = compile_extracted_with_schedule(&field, shape, &model).unwrap();
                assert!(!Arc::ptr_eq(&extracted.kernel, &selected.kernel));
                let visits = visited.lock().unwrap();
                assert!(!visits.contains("costs.extraction.ready"));
                assert!(visits.contains("allocation.vector_reserve"));
                bytes.insert(extracted.kernel.as_bytes().to_vec());
            }
            let neon = crate::isa::target().isa() == crate::isa::Isa::Neon;
            assert_eq!(bytes.len(), if neon { 2 } else { 1 });
            assert!(Arc::ptr_eq(
                &original.kernel,
                &compile(&field, shape).unwrap().kernel
            ));
            assert!(Arc::ptr_eq(
                &selected.kernel,
                &compile_extracted(&field, shape).unwrap().kernel
            ));
        }

        #[test]
        fn explicit_frames_price_the_traversal_and_the_winning_tile() {
            use pixelflow_search::runtime::tiles::traversal::Weights;
            use std::collections::BTreeSet;
            let u = pixelflow_ir::Uniform::new(2.);
            let cell = Kernel::x().mul(&Kernel::constant(0.0625)).floor();
            let field = cell.cos().mul(&Kernel::y()).add(&u.kernel());
            let shape = LatticeShape::new([96, 64]);
            let cached = plan_pixels(&field, shape).unwrap();
            for tile in [true, false, true] {
                let visited = Arc::new(Mutex::new(BTreeSet::new()));
                let log = visited.clone();
                let mut model = crate::platform_search_model().clone().observe(move |o| {
                    log.lock().unwrap().insert(o.site.row());
                });
                model.calls.reuse.bytes = 1;
                if tile {
                    model.traversal.tile = Weights::ZERO;
                } else {
                    model.traversal.frame = Weights::ZERO;
                }
                let linked = plan_pixels_with_schedule(&field, shape, &model).unwrap();
                assert_eq!(linked.kernel.is_some(), tile);
                assert_eq!(linked.uniforms, cached.uniforms);
                assert_eq!(linked.buffers, cached.buffers);
                let visits = visited.lock().unwrap();
                assert!(visits.contains("traversal.frame") && visits.contains("traversal.tile"));
                assert_eq!(visits.contains("allocation.vector_reserve"), tile);
            }
        }

        fn applied_kernel() -> Kernel {
            Kernel::x().sub(&Kernel::y()).at(Kernel::y(), Kernel::x())
        }

        #[test]
        fn named_rows_reuse_identical_links_but_never_the_expansion() {
            const SHAPE: LatticeShape = LatticeShape::new([32, 3]);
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
                (applied_kernel(), applied_kernel()),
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
                let artifact =
                    crate::aot::compile(&first, SHAPE.extent()).expect("compile all tiers");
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
            const SHAPE: LatticeShape = LatticeShape::new([32, 3]);
            let kernel = applied_kernel();
            let mut other = plan(&kernel, SHAPE).key;
            other.row_checkpoint = match other.row_checkpoint {
                Some(_) => None,
                None => Some(crate::isa::named_rows::test_checkpoints().0),
            };
            crate::linker::LinkRegistry::new().install_compiled(
                crate::linker::CompiledSlot {
                    kernel: &kernel,
                    shape: SHAPE,
                    digest: other.digest(),
                },
                |_| panic!("loaded stale code"),
            );
        }

        #[test]
        #[should_panic(expected = "different kernel or pricing checkpoint")]
        fn named_link_refuses_a_different_checkpoint_before_loading_code() {
            const SHAPE: LatticeShape = LatticeShape::new([32, 3]);
            let kernel = applied_kernel();
            let mut other = plan(&kernel, SHAPE).key;
            other.row_checkpoint = Some(crate::isa::named_rows::test_checkpoints().1);
            crate::linker::LinkRegistry::new().install_compiled(
                crate::linker::CompiledSlot {
                    kernel: &kernel,
                    shape: SHAPE,
                    digest: other.digest(),
                },
                |_| panic!("loaded stale code"),
            );
        }
    }

    #[test]
    fn lru_refreshes_hits_and_releases_only_the_cache_reference() {
        let mut cache = Cache::new(NonZeroUsize::new(2).unwrap());
        let field = Kernel::x();
        let mut get = |width| {
            let shape = LatticeShape::new([width, 1]);
            let Plan {
                buffers,
                uniforms,
                key,
            } = plan(&field, shape);
            let (kernel, removed) = cache.lookup(key);
            drop(removed);
            let linked = rows(
                Linked {
                    kernel,
                    buffers,
                    uniforms,
                },
                &field,
                shape,
            )
            .unwrap();
            (linked.kernel, cache.stats())
        };
        let (hot, first) = get(16);
        let (cold, full) = get(32);
        assert!(first.key_bytes > 0 && first.code_bytes > 0);
        assert!(full.code_bytes > first.code_bytes);
        let (again, hit) = get(16);
        assert!(Arc::ptr_eq(&hot, &again));
        assert_eq!(hit.code_bytes, full.code_bytes);
        let (third, pressure) = get(48);
        assert_eq!(
            (pressure.hits, pressure.misses, pressure.evictions),
            (1, 3, 1)
        );
        assert_eq!(pressure.resident, 2);
        assert!(Arc::ptr_eq(&hot, &get(16).0));
        let weak_cold = Arc::downgrade(&cold);
        let (rebuilt, stats) = get(32);
        assert!(!Arc::ptr_eq(&cold, &rebuilt));
        drop(cold);
        assert!(weak_cold.upgrade().is_none());
        assert_eq!(Arc::strong_count(&third), 1);
        assert_eq!(stats.code_bytes, full.code_bytes);
        assert_eq!(stats.key_bytes, full.key_bytes);
        assert_eq!((stats.hits, stats.misses, stats.evictions), (2, 4, 2));
    }

    #[test]
    fn churn_stays_bounded_while_admissions_keep_counting() {
        let mut cache = Cache::new(NonZeroUsize::MIN);
        let field = Kernel::x();
        for width in 1..=1024 {
            let key = plan(&field, LatticeShape::new([width, 1])).key;
            drop(cache.lookup(key));
            let stats = cache.stats();
            assert_eq!(stats.resident, 1);
            assert_eq!(stats.misses, width as usize);
            assert_eq!(stats.evictions, stats.misses - 1);
            assert_eq!(stats.code_bytes, 0);
        }
    }

    #[test]
    fn failed_build_can_retry_and_a_negative_tile_decision_is_cached() {
        let slot = Slot::<Option<usize>>(Mutex::new(None));
        assert!(matches!(
            slot.get(|| Err(CompileError::Mmap)),
            Err(CompileError::Mmap)
        ));
        assert_eq!(slot.get(|| Ok(None)).unwrap(), None);
        assert_eq!(slot.get(|| panic!("already decided")).unwrap(), None);
    }

    #[test]
    fn concurrent_requests_build_one_entry() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let builds = AtomicUsize::new(0);
        let start = std::sync::Barrier::new(8);
        let slot = Slot(Mutex::new(None));
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    start.wait();
                    let value = slot
                        .get(|| Ok(builds.fetch_add(1, Ordering::Relaxed)))
                        .unwrap();
                    assert_eq!(value, 0);
                });
            }
        });
        assert_eq!(builds.load(Ordering::Relaxed), 1);
    }

    fn kernel_of(kernel: &Kernel) -> Arc<CompiledKernel> {
        compile(kernel, TEST_SHAPE).expect("compile").kernel
    }

    fn circle_arena() -> Kernel {
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let x2 = a.push_binary(OpKind::Mul, x, x);
        let y2 = a.push_binary(OpKind::Mul, y, y);
        let s = a.push_binary(OpKind::Add, x2, y2);
        let root = a.push_unary(OpKind::Sqrt, s);
        Kernel::from_parts(a, root)
    }

    #[test]
    fn extracted_rows_are_reused_independently_of_source_rows() {
        let field = circle_arena();
        let extracted = || compile_extracted(&field, TEST_SHAPE).unwrap().kernel;
        let first = extracted();
        let source = kernel_of(&field);
        assert!(!Arc::ptr_eq(&first, &source));
        assert!(Arc::ptr_eq(&first, &extracted()));
        assert!(Arc::ptr_eq(&source, &kernel_of(&field)));
    }

    #[test]
    fn distinct_kernels_do_not_collide() {
        let k1 = circle_arena();
        let mut a2 = ExprArena::new();
        let x = a2.push_var(0);
        let y = a2.push_var(1);
        let r2 = a2.push_binary(OpKind::Sub, x, y);
        let k2 = Kernel::from_parts(a2, r2);
        let m1 = kernel_of(&k1);
        let m2 = kernel_of(&k2);
        assert!(!Arc::ptr_eq(&m1, &m2));
    }

    #[test]
    fn a_folds_range_is_part_of_its_kernel_identity() {
        // Two kernels alike but for one fold's extent must not share a cache
        // entry: the property is that `FoldHeader::to_bits` is in the key.
        let slot = |s: u8| Binder::from_slot(s).expect("a live binder");
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let body1 = a.push_binary(OpKind::Add, x, x);
        let r1 = a.push_reduce(
            Fold::new(Monoid::SUM, slot(0)),
            Bound::Lit(0),
            Bound::Lit(3),
            body1,
        );
        let body2 = a.push_binary(OpKind::Mul, x, x);
        let r2 = a.push_reduce(
            Fold::new(Monoid::PRODUCT, slot(1)),
            Bound::Lit(0),
            Bound::Lit(6),
            body2,
        );
        let root = a.push_binary(OpKind::Add, r1, r2);

        let mut a2 = ExprArena::new();
        let x2 = a2.push_var(0);
        let body1b = a2.push_binary(OpKind::Add, x2, x2);
        let r1b = a2.push_reduce(
            Fold::new(Monoid::SUM, slot(0)),
            Bound::Lit(0),
            Bound::Lit(3),
            body1b,
        );
        let body2b = a2.push_binary(OpKind::Mul, x2, x2);
        // The extent differs only here.
        let r2b = a2.push_reduce(
            Fold::new(Monoid::PRODUCT, slot(1)),
            Bound::Lit(0),
            Bound::Lit(9),
            body2b,
        );
        let root2 = a2.push_binary(OpKind::Add, r1b, r2b);

        let m1 = kernel_of(&Kernel::from_parts(a, root));
        let m2 = kernel_of(&Kernel::from_parts(a2, root2));
        assert!(
            !Arc::ptr_eq(&m1, &m2),
            "a change confined to the second reduce's extent must not share a cache entry"
        );
    }

    /// A subterm written twice and the same subterm shared are one program,
    /// so they are one compiled region — and one argument: the link folds
    /// the two slots naming one instance back to one, which is the only
    /// duplicate an interning arena can carry.
    #[test]
    fn a_duplicated_subterm_and_a_shared_one_are_one_entry() {
        let decl = UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(0.25),
        };
        let shared = {
            let mut a = ExprArena::new();
            let u = a.declare_uniform(decl);
            let x = a.push_var(0);
            let leaf = a.push_uniform(u);
            let xu = a.push_binary(OpKind::Mul, x, leaf);
            let root = a.push_binary(OpKind::Add, xu, xu);
            Kernel::from_parts(a, root)
        };
        let duplicated = {
            let mut a = ExprArena::new();
            let u1 = a.declare_uniform(decl);
            let u2 = a.declare_uniform(decl);
            let x = a.push_var(0);
            let leaf1 = a.push_uniform(u1);
            let leaf2 = a.push_uniform(u2);
            let xu1 = a.push_binary(OpKind::Mul, x, leaf1);
            let xu2 = a.push_binary(OpKind::Mul, x, leaf2);
            let root = a.push_binary(OpKind::Add, xu1, xu2);
            Kernel::from_parts(a, root)
        };
        let l_shared = compile(&shared, TEST_SHAPE).expect("compile");
        let l_duplicated = compile(&duplicated, TEST_SHAPE).expect("compile");
        assert!(
            Arc::ptr_eq(&l_shared.kernel, &l_duplicated.kernel),
            "a duplicated subterm and a shared one must share one compiled region"
        );
        assert_eq!(l_shared.uniforms, [decl]);
        assert_eq!(l_duplicated.uniforms, [decl], "two slots, one argument");
    }

    /// One argument read twice and two arguments read once each are two
    /// programs: the same shape bytes but for the slot numbers, which is
    /// enough.
    #[test]
    fn one_argument_read_twice_and_two_arguments_are_two_entries() {
        let decl = |default| UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(default),
        };
        let one_argument = {
            let mut a = ExprArena::new();
            let u = a.declare_uniform(decl(0.0));
            let leaf = a.push_uniform(u);
            let root = a.push_binary(OpKind::Add, leaf, leaf);
            Kernel::from_parts(a, root)
        };
        let two_arguments = {
            let mut a = ExprArena::new();
            let u = a.declare_uniform(decl(0.0));
            let v = a.declare_uniform(decl(0.0));
            let (lu, lv) = (a.push_uniform(u), a.push_uniform(v));
            let root = a.push_binary(OpKind::Add, lu, lv);
            Kernel::from_parts(a, root)
        };
        assert!(
            !Arc::ptr_eq(&kernel_of(&one_argument), &kernel_of(&two_arguments)),
            "u + u and u + v must not share a cache entry"
        );
    }

    #[test]
    fn same_kernel_at_two_extents_is_two_entries() {
        let k = circle_arena();
        let frame = kernel_of(&k);
        let again = kernel_of(&k);
        let wider = compile(&k, LatticeShape::new([65, 64]))
            .expect("compile")
            .kernel;
        assert!(
            Arc::ptr_eq(&frame, &again),
            "the same kernel at the same extents must share one entry"
        );
        assert!(
            !Arc::ptr_eq(&frame, &wider),
            "one more column is a different lattice, hence a different kernel"
        );
    }

    // ─────────────────────── the link step ───────────────────────

    /// `canonical` over a whole kernel — its fragment is already linked in
    /// these tests, so the arena and root are just its parts.
    fn canon(k: &Kernel) -> Canonical {
        k.term().canonical()
    }

    /// The order a circle's uniforms enter its declaration table.
    #[derive(Clone, Copy)]
    enum Declared {
        CentreFirst,
        RadiusFirst,
    }

    /// `(x − cx)·r + cy` over fresh uniform instances: one shape, many
    /// factors. `declared` flips the table order so the link, not the
    /// declaration order, is what the code is compiled against.
    fn circle_of(declared: Declared) -> (Kernel, [UniformDecl; 3]) {
        let decl = |default| UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(default),
        };
        let (cx, cy, r) = (decl(0.0), decl(0.0), decl(1.0));
        let mut a = ExprArena::new();
        let (scx, scy, sr) = if matches!(declared, Declared::CentreFirst) {
            let scx = a.declare_uniform(cx);
            let scy = a.declare_uniform(cy);
            let sr = a.declare_uniform(r);
            (scx, scy, sr)
        } else {
            let sr = a.declare_uniform(r);
            let scy = a.declare_uniform(cy);
            let scx = a.declare_uniform(cx);
            (scx, scy, sr)
        };
        let x = a.push_var(0);
        let ucx = a.push_uniform(scx);
        let ur = a.push_uniform(sr);
        let ucy = a.push_uniform(scy);
        let d = a.push_binary(OpKind::Sub, x, ucx);
        let scaled = a.push_binary(OpKind::Mul, d, ur);
        let root = a.push_binary(OpKind::Add, scaled, ucy);
        (Kernel::from_parts(a, root), [cx, r, cy])
    }

    /// Every instance shares the one region and gets its own link.
    #[test]
    fn a_thousand_circles_share_one_region_with_a_thousand_links() {
        let mut first: Option<Arc<CompiledKernel>> = None;
        for i in 0..1000 {
            let (k, [cx, r, cy]) = circle_of([Declared::CentreFirst, Declared::RadiusFirst][i % 2]);
            let linked = compile(&k, TEST_SHAPE).expect("compile");
            // The link is this instance's, in first-occurrence order.
            assert_eq!(linked.uniforms, [cx, r, cy]);
            assert!(linked.buffers.is_empty());
            match &first {
                None => first = Some(linked.kernel),
                Some(k_ptr) => assert!(Arc::ptr_eq(k_ptr, &linked.kernel), "circle {i} recompiled"),
            }
        }
    }

    #[test]
    fn a_uniform_and_a_constant_are_different_kernels() {
        let (k, _) = circle_of(Declared::CentreFirst);
        let mut folded = ExprArena::new();
        let x = folded.push_var(0);
        let cx = folded.push_const(0.0);
        let r = folded.push_const(1.0);
        let cy = folded.push_const(0.0);
        let d = folded.push_binary(OpKind::Sub, x, cx);
        let scaled = folded.push_binary(OpKind::Mul, d, r);
        let froot = folded.push_binary(OpKind::Add, scaled, cy);
        let k_folded = Kernel::from_parts(folded, froot);
        assert!(!Arc::ptr_eq(&kernel_of(&k), &kernel_of(&k_folded)));
    }

    fn gather_over(decl: BufferDecl) -> Kernel {
        let mut a = ExprArena::new();
        let buf = a.declare_buffer(decl);
        let x = a.push_var(0);
        let y = a.push_var(1);
        let root = a.push_gather(buf, x, y);
        Kernel::from_parts(a, root)
    }

    #[test]
    fn bound_memory_of_one_shape_shares_code_and_of_another_does_not() {
        let decl = |width, height| BufferDecl {
            id: BufferIdentity::mint(),
            width,
            height,
        };
        let k1 = gather_over(decl(8, 4));
        let k2 = gather_over(decl(8, 4));
        let k3 = gather_over(decl(8, 5));
        let l1 = compile(&k1, TEST_SHAPE).expect("compile");
        let l2 = compile(&k2, TEST_SHAPE).expect("compile");
        let l3 = compile(&k3, TEST_SHAPE).expect("compile");
        assert!(
            Arc::ptr_eq(&l1.kernel, &l2.kernel),
            "two atlases of one shape are one kernel — the link tells them apart"
        );
        assert_ne!(l1.buffers[0].id, l2.buffers[0].id);
        assert!(
            !Arc::ptr_eq(&l1.kernel, &l3.kernel),
            "a buffer of different extents is different code"
        );
    }

    /// The link is by first occurrence in the canonical traversal, and the
    /// relinked arena's slots follow it regardless of declaration order.
    #[test]
    fn slots_follow_first_occurrence_not_declaration_order() {
        let (k, [cx, r, cy]) = circle_of(Declared::RadiusFirst);
        assert_eq!(k.uniforms(), &[r, cy, cx], "declared in the other order");
        let Canonical { uniforms, .. } = canon(&k);
        assert_eq!(uniforms, [cx, r, cy]);
        let mut a = ExprArena::new();
        let root = a.splice_term(k.term());
        let (linked, lroot) = a.relink(root, &[], &uniforms);
        assert_eq!(linked.uniforms(), &[cx, r, cy]);
        let k_linked = Kernel::from_parts(linked, lroot);
        assert_eq!(
            canon(&k_linked).key,
            canon(&k).key,
            "relinking changes no structure"
        );
        // Both declaration orders canonicalize to one key — the shape, not
        // the table, is what the code is a function of.
        let (kb, _) = circle_of(Declared::CentreFirst);
        assert_eq!(canon(&k).key, canon(&kb).key);
    }

    /// A table naming an instance the graph never reads — what `Kernel::at`
    /// leaves behind for every axis the receiver does not read — must link.
    /// The link omits it; the relink drops it with the garbage.
    #[test]
    fn a_declared_but_unread_uniform_links() {
        let decl = |default| UniformDecl {
            id: UniformIdentity::mint(),
            default: Some(default),
        };
        let (phase, scale) = (decl(0.0), decl(2.0));
        let mut a = ExprArena::new();
        // Declared and read by a node nothing reaches — the `.at` shape.
        let dead = a.declare_uniform(phase);
        let _dead_read = a.push_uniform(dead);
        let live = a.declare_uniform(scale);
        let x = a.push_var(0);
        let s = a.push_uniform(live);
        let root = a.push_binary(OpKind::Mul, x, s);
        let k = Kernel::from_parts(a, root);
        assert_eq!(k.uniforms().len(), 2, "the table names both");

        let linked = compile(&k, TEST_SHAPE).expect("a dead declaration must not refuse to link");
        assert_eq!(
            linked.uniforms,
            [scale],
            "the link holds what the graph reads"
        );
        assert!(linked.buffers.is_empty());
    }
}
