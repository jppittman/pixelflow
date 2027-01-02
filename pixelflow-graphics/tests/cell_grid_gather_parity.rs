//! End-to-end parity tests for `expand_gather` index lowering across
//! `BilinearSampler`, `CellGridView` (`CellGridPackedFrame`), and
//! `CellGridPackedManifold`.
//!
//! Covers:
//! - full-frame and partial-width tiles (1, 5, 7, 10, 13, 17, 25 px wide)
//! - left-edge and right-edge buffer clamping
//! - `Rgba8` and `Bgra8` pixel packing
//! - native (1:1) and scaled (`scale != 1.0`, `density != 1.0`) `CellGridMetrics`

use std::sync::Arc;

use pixelflow_core::{DiscreteManifold, IndexRange, Kernel, Lattice};
use pixelflow_graphics::render::Pixel;
use pixelflow_graphics::render::cell_grid::{
    CellGridMetrics, CellGridProgram, CellGridShape, CellGridSnapshot, CellGridView,
};
use pixelflow_graphics::render::color::{Bgra8, Rgba8};
use pixelflow_graphics::render::scene::compile_cell_grid_for;

fn scalar_bilinear(tex: &[f32], width: usize, height: usize, x: f32, y: f32) -> f32 {
    let x0 = x.floor();
    let y0 = y.floor();
    let x1 = x0 + 1.0;
    let y1 = y0 + 1.0;
    let fx = x - x0;
    let fy = y - y0;
    let gx = 1.0 - fx;
    let gy = 1.0 - fy;

    let sample = |sx: f32, sy: f32| -> f32 {
        let xi = sx.floor().clamp(0.0, (width - 1) as f32) as usize;
        let yi = sy.floor().clamp(0.0, (height - 1) as f32) as usize;
        tex[yi * width + xi]
    };

    let c00 = sample(x0, y0);
    let c10 = sample(x1, y0);
    let c01 = sample(x0, y1);
    let c11 = sample(x1, y1);
    c00 * (gx * gy) + c10 * (fx * gy) + c01 * (gx * fy) + c11 * (fx * fy)
}

#[test]
fn bilinear_sampler_parity_across_widths_edges_and_scales() {
    let (tw, th) = (20usize, 12usize);
    let data: Vec<f32> = (0..tw * th)
        .map(|i| ((i * 37 + 5) % 97) as f32 / 96.0)
        .collect();
    let tex = DiscreteManifold::new(data.clone(), tw, th);
    let sampler = tex.bilinear();

    // 1:1 native sampling across partial widths, right-edge clamped origins,
    // and negative left-edge origins.
    for &(w, h, x0, y0) in &[
        (20u32, 12u32, 0.0f32, 0.0f32),
        (1, 3, 0.0, 0.0),
        (5, 4, 2.0, 1.0),
        (7, 4, 15.0, 9.0),
        (10, 6, 14.0, 7.0),
        (17, 5, -2.0, -1.0),
        (25, 4, 3.5, 2.25),
    ] {
        let shifted = sampler.kernel().at([
            Kernel::x().add(&Kernel::constant(x0)),
            Kernel::y().add(&Kernel::constant(y0)),
        ]);
        let lattice = Lattice::frame(w as usize, h as usize);
        let out = lattice.bake(&shifted);
        for row in 0..h as usize {
            for col in 0..w as usize {
                let expected = scalar_bilinear(&data, tw, th, x0 + col as f32, y0 + row as f32);
                let actual = out.buffer()[row * w as usize + col];
                assert!(
                    (actual - expected).abs() <= 1e-6,
                    "bilinear 1:1 mismatch at ({col},{row}) origin=({x0},{y0}) extent=({w}x{h}): actual={actual} expected={expected}"
                );
            }
        }
    }

    // Scaled sampling (non-unit stride): must match scalar bilinear reference.
    let scaled = sampler.kernel().at([
        Kernel::x().mul(&Kernel::constant(1.5)),
        Kernel::y().mul(&Kernel::constant(0.75)),
    ]);
    let out = Lattice::frame(17, 9).bake(&scaled);
    for row in 0..9usize {
        for col in 0..17usize {
            let expected = scalar_bilinear(&data, tw, th, col as f32 * 1.5, row as f32 * 0.75);
            let actual = out.buffer()[row * 17 + col];
            assert!(
                (actual - expected).abs() <= 1e-6,
                "bilinear scaled mismatch at ({col},{row}): actual={actual} expected={expected}"
            );
        }
    }
}

fn make_grid_tables(shape: CellGridShape) -> (Vec<f32>, Vec<f32>) {
    let mut atlas = vec![0.0f32; shape.atlas_len()];
    for (i, v) in atlas.iter_mut().enumerate() {
        *v = ((i * 19 + 3) % 29) as f32 / 28.0;
    }
    let mut cells = vec![0.0f32; shape.cells_len()];
    for row in 0..shape.rows as usize {
        for col in 0..shape.cols as usize {
            let base = (row * shape.cols as usize + col) * 10;
            // Include cells near atlas left (0) and right (atlas_width - 4) edges
            // to exercise both interior and clamped edge gathers.
            let u0 = match (row + col) % 4 {
                0 => 0.0,
                1 => 2.0,
                2 => (shape.atlas_width.saturating_sub(4)) as f32,
                _ => 8.0,
            };
            let v0 =
                ((row * 3 + col) % shape.atlas_height.saturating_sub(4).max(1) as usize) as f32;
            cells[base] = u0;
            cells[base + 1] = v0;
            for c in 0..4 {
                cells[base + 2 + c] = ((col * 5 + row * 3 + c * 7) % 15 + 1) as f32 / 16.0;
                cells[base + 6 + c] = ((col * 2 + row * 7 + c * 11) % 15 + 1) as f32 / 16.0;
            }
        }
    }
    (cells, atlas)
}

fn pack_channel_planes<P: Pixel>(planes: &[Vec<f32>; 4], idx: usize) -> u32 {
    let shifts = P::packed_shifts().expect("packed pixel format");
    let mut word = 0u32;
    for ch in 0..4 {
        let byte = u32::from((planes[ch][idx] * 255.0).clamp(0.0, 255.0) as u8);
        word |= byte << shifts[ch];
    }
    word
}

#[test]
fn cell_grid_packed_manifold_and_view_parity_rgba8_bgra8_native_and_scaled() {
    let cases = [
        // Native 1:1 with partial-width cells (10px wide -> 8 + 2 tail)
        (
            CellGridShape {
                cols: 5,
                rows: 3,
                atlas_width: 32,
                atlas_height: 32,
                frame_w: 50,
                frame_h: 48,
            },
            CellGridMetrics {
                cell_w: 10.0,
                cell_h: 16.0,
                density: 1.0,
                tile_w: 10,
                tile_h: 16,
                scale: 1.0,
            },
        ),
        // Partial-width narrow frame (7px wide, narrower than AVX2 8-lane batch)
        (
            CellGridShape {
                cols: 1,
                rows: 2,
                atlas_width: 16,
                atlas_height: 16,
                frame_w: 7,
                frame_h: 12,
            },
            CellGridMetrics {
                cell_w: 7.0,
                cell_h: 6.0,
                density: 1.0,
                tile_w: 7,
                tile_h: 6,
                scale: 1.0,
            },
        ),
        // Scaled metrics (scale != 1.0, density != 1.0)
        (
            CellGridShape {
                cols: 3,
                rows: 2,
                atlas_width: 32,
                atlas_height: 32,
                frame_w: 45,
                frame_h: 36,
            },
            CellGridMetrics {
                cell_w: 10.0,
                cell_h: 12.0,
                density: 2.0,
                tile_w: 10,
                tile_h: 12,
                scale: 1.5,
            },
        ),
    ];

    let border = [0.1, 0.2, 0.3, 1.0];

    for (shape, metrics) in cases {
        let (cells_vec, atlas_vec) = make_grid_tables(shape);
        let cells = Arc::new(cells_vec);
        let atlas = Arc::new(atlas_vec);

        let w = shape.frame_w as usize;
        let h = shape.frame_h as usize;
        let region = IndexRange::new(0, 0, w, h);

        // Reference: four-channel CellGridProgram.
        let four_prog = CellGridProgram::compile(shape, border);
        let four_frame = four_prog.frame(&four_prog.params(&metrics), cells.clone(), atlas.clone());
        let mut planes = [
            vec![0.0f32; w * h],
            vec![0.0f32; w * h],
            vec![0.0f32; w * h],
            vec![0.0f32; w * h],
        ];
        for (ch, plane) in planes.iter_mut().enumerate() {
            Lattice::from_buffer(region, plane).collapse(&four_frame.channel_at(ch, 0));
        }

        // Packed Rgba8 parity (CellGridPackedManifold).
        let rgba_prog = compile_cell_grid_for::<Rgba8>(shape, border);
        let rgba_frame = rgba_prog.frame(&rgba_prog.params(&metrics), cells.clone(), atlas.clone());
        let mut rgba_out = vec![0u32; w * h];
        Lattice::from_buffer(region, &mut rgba_out).collapse(rgba_frame.manifold());
        for (i, &pixel) in rgba_out.iter().enumerate() {
            assert_eq!(
                pixel,
                pack_channel_planes::<Rgba8>(&planes, i),
                "Rgba8 CellGridPackedManifold mismatch at pixel {i} for shape={shape:?} metrics={metrics:?}"
            );
        }

        // Packed Bgra8 parity (CellGridPackedManifold).
        let bgra_prog = compile_cell_grid_for::<Bgra8>(shape, border);
        let bgra_frame = bgra_prog.frame(&bgra_prog.params(&metrics), cells.clone(), atlas.clone());
        let mut bgra_out = vec![0u32; w * h];
        Lattice::from_buffer(region, &mut bgra_out).collapse(bgra_frame.manifold());
        for (i, &pixel) in bgra_out.iter().enumerate() {
            assert_eq!(
                pixel,
                pack_channel_planes::<Bgra8>(&planes, i),
                "Bgra8 CellGridPackedManifold mismatch at pixel {i} for shape={shape:?} metrics={metrics:?}"
            );
        }

        // CellGridView (specialized + tiled CellGridPackedFrame) parity.
        let mut view = CellGridView::default();
        let view_frame = view.frame(
            shape,
            metrics,
            CellGridSnapshot {
                cells: cells.clone(),
                atlas: atlas.clone().into(),
                border,
            },
        );
        let mut view_out = vec![0u32; w * h];
        Lattice::from_buffer(region, &mut view_out).collapse(view_frame.manifold());
        for (i, &pixel) in view_out.iter().enumerate() {
            let expected =
                pack_channel_planes::<pixelflow_graphics::render::color::PlatformPixel>(&planes, i);
            assert_eq!(
                pixel,
                expected,
                "CellGridView mismatch at pixel {i} (planes*255={:?}) for shape={shape:?} metrics={metrics:?}",
                [
                    planes[0][i] * 255.0,
                    planes[1][i] * 255.0,
                    planes[2][i] * 255.0,
                    planes[3][i] * 255.0
                ]
            );
        }
    }
}

#[test]
fn sibling_clamped_gathers_far_off_coordinates_match_edge_clamping() {
    let (tw, th) = (16usize, 4usize);
    // Table value equals its column index so `left * 100 + right` encodes both
    // clamped column reads unambiguously (e.g. both at last column -> 1515).
    let data: Vec<f32> = (0..tw * th).map(|i| (i % tw) as f32).collect();
    let tex = DiscreteManifold::new(data, tw, th);
    let lattice = Lattice::frame(tw, th);

    let eval_pair = |cx: Kernel, off0: f32, off1: f32| -> Vec<f32> {
        let col0 = if off0 == 0.0 {
            cx.clone()
        } else {
            cx.add(&Kernel::constant(off0))
        };
        let col1 = if off1 == 0.0 {
            cx
        } else {
            cx.add(&Kernel::constant(off1))
        };
        let left = tex.kernel().at([col0, Kernel::y()]);
        let right = tex.kernel().at([col1, Kernel::y()]);
        let combined = left.mul(&Kernel::constant(100.0)).add(&right);
        lattice.bake(&combined).buffer().to_vec()
    };

    let x_plus_1 = Kernel::x().add(&Kernel::constant(1.0));

    // 1. floor((X + 1) * 2^31) with offsets (0, +1) -> both clamp to col 15 (1515).
    let cx_pow31 = x_plus_1.mul(&Kernel::constant(2_147_483_648.0)).floor();
    for (i, &actual) in eval_pair(cx_pow31, 0.0, 1.0).iter().enumerate() {
        assert_eq!(actual, 1515.0, "2^31 case mismatch at pixel {i}");
    }

    // 2. floor((X + 1) * 1e10) with offsets (0, +1) -> both clamp to col 15 (1515).
    let cx_pos_huge = x_plus_1.mul(&Kernel::constant(1e10)).floor();
    for (i, &actual) in eval_pair(cx_pos_huge, 0.0, 1.0).iter().enumerate() {
        assert_eq!(actual, 1515.0, "+1e10 case mismatch at pixel {i}");
    }

    // 3. floor((X + 1) * -1e10) with offsets (-1, 0) -> both clamp to col 0 (0).
    let cx_neg_huge = x_plus_1.mul(&Kernel::constant(-1e10)).floor();
    for (i, &actual) in eval_pair(cx_neg_huge, -1.0, 0.0).iter().enumerate() {
        assert_eq!(actual, 0.0, "-1e10 case mismatch at pixel {i}");
    }

    // 4. floor(1 / X) with offsets (0, +1):
    //    at X = 0 -> +inf -> both clamp to col 15 (1515);
    //    at X = 1 -> 1 -> (1, 2) -> 102;
    //    at X >= 2 -> 0 -> (0, 1) -> 1.
    let cx_inv = Kernel::constant(1.0).div(&Kernel::x()).floor();
    let inv_out = eval_pair(cx_inv, 0.0, 1.0);
    for row in 0..th {
        for col in 0..tw {
            let expected = match col {
                0 => 1515.0,
                1 => 102.0,
                _ => 1.0,
            };
            let actual = inv_out[row * tw + col];
            assert_eq!(
                actual, expected,
                "floor(1/X) mismatch at ({col},{row}): actual={actual} expected={expected}"
            );
        }
    }

    // 5. floor(-1 / X) with offsets (-1, 0): at X = 0 -> -inf -> both clamp to col 0 (0).
    let cx_neg_inv = Kernel::constant(-1.0).div(&Kernel::x()).floor();
    let neg_inv_out = eval_pair(cx_neg_inv, -1.0, 0.0);
    for row in 0..th {
        let actual = neg_inv_out[row * tw];
        assert_eq!(
            actual, 0.0,
            "floor(-1/X) at X=0 mismatch at row {row}: actual={actual}"
        );
    }
}
