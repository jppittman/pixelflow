//! Ahead-of-time CPU scene families. A manifest is specific to one set of
//! immutable captures and a declared set of extents. Each schedule gets new
//! table bindings, new cache state and new frame arguments, but no source compiler.
use super::*;
use crate::render::packed::{Schedule, Variant};
use pixelflow_core::{
    Uniform,
    lattice::{
        manifold::archive::{Archive, CompiledKernel, Loader},
        materialize::BindingGuard,
    },
};
use std::collections::BTreeMap;

const FORMAT: usize = 0x50465302;
type Program = (PackedManifold, pixelflow_core::UniformBlock, Tables);
/// A closed set of linked CPU schedules for one scene and target.
pub struct SceneLibrary<const N: usize> {
    entries: BTreeMap<[u32; 2], &'static [u8]>,
    tables: Vec<std::sync::Arc<[f32]>>,
    link: Box<dyn Fn(usize, usize) -> CompiledKernel + Send + Sync>,
}

impl<const N: usize> CpuScene<N> {
    /// Capture this scene for the build's CPU target. Store both sides
    /// of any specialization, without running a frame or baking a plane.
    /// Inputs must have finite defaults. Constrained inputs are rejected.
    pub fn archive(&self, w: &mut Archive) -> Vec<u8> {
        w.word(FORMAT);
        w.word(N);
        for p in self.params {
            let d = p.decl();
            assert!(matches!(d.id.admits(), pixelflow_ir::arena::Admits::Finite));
            w.word(
                d.default
                    .expect("frame parameter must have a default")
                    .to_bits() as usize,
            );
        }
        if let Some(guard) = self.guard() {
            let (slot, bits) = guard.parts();
            w.word(slot + 1);
            w.word(bits as usize);
        } else {
            w.word(0)
        }
        for (code, tables, slots) in self.variants() {
            w.slots(slots);
            tables.store(code, &self.params, w);
        }
        w.take_layout()
    }
}

impl<const N: usize> SceneLibrary<N> {
    /// Link a family produced by the build for this exact target.
    ///
    /// # Safety
    /// Each manifest must be original, unmodified output of CpuScene::archive.
    /// Supply captures and executable code at exactly the indices emitted by this build
    /// and with its original table ABI. Never accept user-provided images.
    pub unsafe fn link(
        entries: impl IntoIterator<Item = ([u32; 2], &'static [u8])>,
        tables: &[u8],
        link: impl Fn(usize, usize) -> CompiledKernel + Send + Sync + 'static,
    ) -> Self {
        let mut map = BTreeMap::new();
        for (extent, data) in entries {
            assert!(
                !extent.contains(&0) && map.insert(extent, data).is_none(),
                "invalid or duplicated extent"
            );
        }
        assert!(!map.is_empty(), "empty scene library");
        Self {
            entries: map,
            tables: Loader::tables(tables),
            link: Box::new(link),
        }
    }

    /// Select a prepared plan. A missing size leaves the current plan untouched.
    ///
    /// # Errors
    /// The build must cover the requested extent.
    pub fn schedule(&self, extent: [u32; 2]) -> Result<CpuScene<N>, String> {
        let &data = self
            .entries
            .get(&extent)
            .ok_or_else(|| format!("unprepared scene extent {extent:?}"))?;
        // SAFETY: link checked the contract for this immutable pair.
        let mut r = unsafe { Loader::new(data, &self.tables, &*self.link) };
        assert_eq!(r.word(), FORMAT, "incompatible scene version");
        assert_eq!(r.word(), N, "scene arity mismatch");
        let params = std::array::from_fn(|_| Uniform::new(f32::from_bits(r.word() as u32)));
        let guard = r.word().checked_sub(1).map(|i| {
            assert!(i < N);
            BindingGuard::from_parts(i, r.word() as u32)
        });
        let mut get = || {
            let slots = r.slots();
            assert!(slots.iter().all(|i| *i < N));
            // SAFETY: both variants are written in this order by archive.
            let (program, tables) = unsafe { Tables::load(&mut r, &params) };
            assert_eq!(program.extent(), extent);
            let packed = PackedManifold {
                program,
                shifts: packed_shifts_of::<PlatformPixel>("linked scene"),
            };
            let block = packed.block();
            Variant {
                program: (packed, block, tables),
                slots,
            }
        };
        let general: Variant<Program> = get();
        let temporal = guard.map(|g| (g, get()));
        r.finish();
        Ok(CpuScene {
            schedule: Schedule { general, temporal },
            params,
        })
    }
}
