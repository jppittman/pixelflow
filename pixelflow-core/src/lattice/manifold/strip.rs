//! A closed output on the pixel lattice can retain its final words by joint
//! key. The address proof belongs to this extent and pixel-center origin.
use super::*;
use jit_cache::Grid;

pub(super) struct PixelStrip {
    pub(super) step: u32,
    pub(super) words: Arc<[f32]>,
}

impl PixelStrip {
    pub(super) fn length([width, height]: [u32; 2], step: u32) -> usize {
        assert!(
            height > 1 && step > 0 && step < width,
            "invalid row overlap"
        );
        step.checked_mul(height - 1)
            .and_then(|offset| offset.checked_add(width))
            .expect("strip length overflow") as usize
    }

    // Shallow rasters also split work into horizontal spans. The code
    // for their first sample includes both offsets on the original grid.
    pub(super) fn rows(
        &self,
        region: PlaneRegion,
        extent: [u32; 2],
    ) -> Option<impl Iterator<Item = &[f32]>> {
        let [x0, y0] = region.pixel_origin?;
        let end = y0.checked_add(region.rows)?;
        if x0.checked_add(region.width)? > extent[0] as usize || end > extent[1] as usize {
            return None;
        }
        Some((y0..end).map(move |y| {
            let start = x0 + y * self.step as usize;
            &self.words[start..start + region.width]
        }))
    }
}

impl Manifold {
    pub(super) fn joint_bands(
        kernel: &Kernel,
        Bands { extent, rows }: Bands,
        model: Option<&SearchModel>,
    ) -> Option<Self> {
        if extent[1] < 2 {
            return None;
        }
        let shape = LatticeShape::new(extent);
        let abi = &kernel.link_signature().expanded;
        if !abi.uniforms.is_empty() || !abi.buffers.is_empty() {
            return None;
        }
        let prices = model.unwrap_or_else(|| pixelflow_codegen::platform_frame_model());
        let selected;
        let field = if kernel.term().has_precision() {
            selected = pixelflow_search::runtime::resolve_precision(kernel, shape.extent(), prices)
                .expect("select closed pixel representation");
            &selected
        } else {
            kernel
        };
        let field = field.linked();
        let grid = Grid {
            shape,
            origin: [PIXEL_CENTER; 2],
        };
        let key = jit_cache::placed_key(&field, grid, prices)?;
        // Emit only this producer. It has the proved arithmetic and the
        // caller's origin. Raw indices would shift every sample by half a pixel.
        let count = PixelStrip::length(shape.extent(), key.step());
        assert_eq!(count, key.keys() as usize);
        let images = jit_cache::FrameImages::new(model);
        let producer =
            Self::regions_with(&field, [key.keys(), 1], [], |k, s| images.extracted(k, s));
        let mut words = Arc::<[f32]>::from(alloc::vec![0.; count]);
        // SAFETY: use the same arithmetic mode as pixel workers for this fill.
        let _mode = unsafe { crate::FastMathGuard::new() };
        producer.collapse_rows(
            PlaneRegion::rows(count, 0, 1),
            Arc::get_mut(&mut words).expect("new pixel capture"),
            count,
        );
        let mut program = Self::from_entries(
            kernel,
            shape.extent(),
            jit_cache::Linked {
                kernel: None,
                uniforms: Vec::new(),
                buffers: Vec::new(),
            },
            Vec::new(),
        );
        let codes = Arc::get_mut(&mut program.codes).expect("new closed pixel program");
        codes.strip = Some(PixelStrip {
            step: key.step(),
            words,
        });
        codes.band_rows = rows as usize;
        codes.retain_policy(model.map(|m| Arc::new(m.clone())));
        Some(program)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn horizontal_worker_spans_use_both_global_offsets() {
        let extent = [16384, 2];
        let count = PixelStrip::length(extent, 2);
        let strip = PixelStrip {
            step: 2,
            words: (0..count).map(|i| f32::from_bits(i as u32)).collect(),
        };
        let mut plane = Manifold::from_entries(
            &Kernel::x(),
            extent,
            jit_cache::Linked {
                kernel: None,
                uniforms: Vec::new(),
                buffers: Vec::new(),
            },
            Vec::new(),
        );
        let codes = Arc::get_mut(&mut plane.codes).unwrap();
        codes.source = SourceProgram::Linked(Vec::new());
        codes.strip = Some(strip);
        let pitch = 1024 + 13;
        let mut out = alloc::vec![u32::MAX; pitch * 2];
        for x in (0..16384).step_by(1024).rev() {
            plane.collapse_int_rows(PlaneRegion::pixels(x, 0, 1024, 2), &mut out, pitch);
            for (y, row) in out.chunks_exact(pitch).enumerate() {
                assert!(
                    row[..1024]
                        .iter()
                        .copied()
                        .eq((x + 2 * y..x + 2 * y + 1024).map(|k| k as u32))
                );
                assert!(row[1024..].iter().all(|&v| v == u32::MAX));
            }
        }
        let table = plane.codes.strip.as_ref().unwrap();
        assert!(
            table
                .rows(PlaneRegion::pixels(16383, 0, 2, 1), extent)
                .is_none()
        );
        assert!(
            table
                .rows(PlaneRegion::at_index(3, 1, 0, 0), extent)
                .is_none()
        );
    }
}
