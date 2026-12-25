//! Build-local transport of a linked expression and its open table producers.
//! Slots cross the boundary, process-local identities and executable code do not.
//! An argument's name goes with its identity: one that arrives with no value
//! still has to be bound, and is refused by number. Which values it takes does
//! cross, and still holds it.
use super::term::{byte, number, word};
use super::{DiscreteParam, Manifold, PlaneCache, UniformBlock};
use alloc::{boxed::Box, format, sync::Arc, vec::Vec};
use pixelflow_ir::{
    ExprArena, Kernel,
    arena::{Admits, BufferDecl, Parameter, UniformDecl, UniformIdentity},
};

type Recipe = (DiscreteParam, Kernel, [u32; 2]);

fn write(out: &mut Vec<u8>, field: &Kernel, planes: &[Recipe]) {
    let signature = &field.link_signature().expanded;
    let mut source = ExprArena::new();
    let root = source.splice_term(field.linked().term());
    let (a, root) = source.relink(root, &signature.buffers, &signature.uniforms);
    word(out, a.buffers().len());
    for b in a.buffers() {
        word(out, b.width as usize);
        word(out, b.height as usize);
        if let Some((_, body, grid)) = planes.iter().find(|(p, _, _)| p.matches(b)) {
            assert_eq!(*grid, [b.width, b.height]);
            out.push(1);
            // A tile and its clipped edges sample the same field. Search
            // once at the normal tile cost, then specialize only the loops.
            let shape = pixelflow_ir::LatticeShape::new(super::cache::Plane::step(*grid));
            let extracted = super::term::rows(body, shape);
            let (arena, root) = extracted.as_ref();
            let mut optimized = Kernel::from_parts(arena.clone(), *root);
            for (id, data) in body.buffer_data() {
                if arena.buffers().iter().any(|b| b.id == id) {
                    optimized = optimized.with_buffer_data(id, Arc::clone(data));
                }
            }
            write(out, &optimized, &[]);
            continue;
        }
        let (_, data) = field
            .buffer_data()
            .find(|(id, _)| *id == b.id)
            .expect("missing scene table");
        assert_eq!(data.len(), b.width as usize * b.height as usize);
        out.push(0);
        for v in data.iter() {
            out.extend(v.to_le_bytes());
        }
    }
    word(out, a.uniforms().len());
    for u in a.uniforms() {
        match u.default {
            None => out.push(0),
            Some(value) => {
                out.push(1);
                out.extend(value.to_le_bytes());
            }
        }
        match u.id.admits() {
            Admits::Finite => out.push(0),
            Admits::Within(ends) => {
                out.push(1);
                out.extend(ends.iter().flat_map(|end| end.to_le_bytes()));
            }
            Admits::Count(ends) => {
                out.push(3);
                out.extend(ends.into_iter().flat_map(u32::to_le_bytes));
            }
            Admits::Whole(greatest) => {
                out.push(2);
                out.extend(greatest.to_le_bytes());
            }
        }
    }
    super::term::write(out, &a, root);
}

fn read(input: &mut &[u8], recipes: &mut Vec<Recipe>) -> Kernel {
    let mut a = ExprArena::new();
    let mut literals = Vec::new();
    for _ in 0..number(input) {
        let grid = [number(input), number(input)];
        let param = DiscreteParam::new(grid);
        a.declare_buffer(BufferDecl {
            id: param.id,
            width: grid[0],
            height: grid[1],
        });
        match byte(input) {
            0 => {
                let count = grid[0].checked_mul(grid[1]).expect("oversized scene table");
                let data: Arc<[f32]> = (0..count).map(|_| f32::from_bits(number(input))).collect();
                literals.push((param, data));
            }
            1 => {
                let body = read(input, recipes);
                recipes.push((param, body, grid));
            }
            other => panic!("invalid scene storage {other}"),
        }
    }
    for argument in 0..number(input) {
        let default = match byte(input) {
            0 => None,
            1 => Some(f32::from_bits(number(input))),
            other => panic!("invalid scene uniform {other}"),
        };
        let admits = match byte(input) {
            0 => Admits::Finite,
            1 => Admits::Within([number(input), number(input)].map(f32::from_bits)),
            2 => Admits::Whole(number(input)),
            3 => Admits::Count([number(input), number(input)]),
            other => panic!("invalid scene argument {other}"),
        };
        let id = match admits {
            Admits::Finite => UniformIdentity::mint(),
            // A parameter is a `static`, so one restored from bytes is never
            // freed: a few words for each such argument of an image loaded.
            Admits::Within(_) | Admits::Whole(_) | Admits::Count(_) => {
                UniformIdentity::of(Box::leak(Box::new(Parameter {
                    of: "image",
                    name: Box::leak(format!("argument {argument}").into_boxed_str()),
                    admits,
                })))
            }
        };
        a.declare_uniform(UniformDecl { id, default });
    }
    let field = super::term::read(input, a);
    literals
        .into_iter()
        .fold(field, |field, (p, data)| p.capture(field, data))
}

use pixelflow_codegen::jit_cache::{self, Linked, TileShader};
use pixelflow_ir::{ExprId, LatticeShape};

/// Build-local scene bytes and the extracted rows used by other targets.
pub struct PixelImage {
    /// Linked source, producer recipes and traversal plans.
    pub bytes: Vec<u8>,
    /// One optimized row expression in the source binding order.
    pub rows: (ExprArena, ExprId),
}

/// Keep the source reads for cache demand and GPU table order. The row
/// and optional tile share that link, even if search reorders their reads.
#[must_use]
pub fn encode_pixels(field: &Kernel, planes: &[Recipe], extent: [u32; 2]) -> PixelImage {
    let shape = LatticeShape::new(extent);
    let mut out = b"PFP3".to_vec();
    for n in extent {
        word(&mut out, n as usize);
    }
    write(&mut out, field, planes);
    let link = &field.link_signature().expanded;
    let extracted = super::term::rows(field, shape);
    let (a, root) = extracted.as_ref();
    let (a, root) = a.relink(*root, &link.buffers, &link.uniforms);
    super::term::write(&mut out, &a, root);
    match jit_cache::extract_tile(field, shape).expect("extract pixel tile") {
        None => out.push(0),
        Some(tile) => {
            out.push(1);
            for n in tile.extent {
                word(&mut out, n as usize);
            }
            word(&mut out, tile.axes.len());
            for axis in tile.axes {
                word(&mut out, axis);
            }
            super::term::write(&mut out, &tile.arena, tile.root);
        }
    }
    PixelImage {
        bytes: out,
        rows: (a, root),
    }
}

struct Shaders {
    extent: [u32; 2],
    rows: (ExprArena, ExprId),
    tile: Option<TileShader>,
}

impl Shaders {
    fn read(input: &mut &[u8], field: &Kernel, extent: [u32; 2]) -> Self {
        let link = &field.link_signature().expanded;
        let read = |input: &mut &[u8], prefix: usize| {
            let mut a = ExprArena::new();
            for b in &link.buffers {
                a.declare_buffer(*b);
            }
            for _ in 0..prefix {
                a.declare_uniform(UniformDecl {
                    id: UniformIdentity::mint(),
                    default: None,
                });
            }
            for u in &link.uniforms {
                a.declare_uniform(*u);
            }
            super::term::read_arena(input, a)
        };
        let rows = read(input, 0);
        let tile = match byte(input) {
            0 => None,
            1 => {
                let size = [number(input), number(input)];
                assert!(
                    !size.contains(&0) && extent[0].is_multiple_of(size[0]) && size[1] <= extent[1],
                    "invalid pixel tile"
                );
                let n = number(input);
                assert!(n <= 2, "invalid tile rank");
                let axes: Vec<_> = (0..n).map(|_| number(input) as usize).collect();
                assert!(axes.iter().all(|&axis| axis < 2), "invalid tile axis");
                let (arena, root) = read(input, axes.len());
                Some(TileShader {
                    arena,
                    root,
                    axes,
                    extent: size,
                })
            }
            _ => panic!("invalid pixel schedule"),
        };
        Self { extent, rows, tile }
    }

    fn compile(&self, field: &Kernel) -> Manifold {
        let (arena, root) = &self.rows;
        let tile = self
            .tile
            .as_ref()
            .map(|tile| Arc::new(tile.emit().expect("emit pixel tile")));
        let linked = Linked {
            kernel: tile,
            buffers: arena.buffers().to_vec(),
            uniforms: arena.uniforms().to_vec(),
        };
        Manifold::pixel_bands(
            field,
            self.extent,
            Manifold::DEFAULT_BAND_ROWS,
            linked,
            |shape| Linked {
                kernel: jit_cache::emit_rows(arena, *root, shape).expect("emit pixel rows"),
                buffers: arena.buffers().to_vec(),
                uniforms: arena.uniforms().to_vec(),
            },
        )
    }
}

/// A linked field and the cache shared by CPU draws and device uploads.
pub struct Drawing {
    field: Kernel,
    cache: PlaneCache,
    shaders: Shaders,
    simd: Option<(Manifold, UniformBlock)>,
}
impl Drawing {
    /// Restore a build-local image. Compile the final pixel program on first use.
    #[must_use]
    pub fn new(image: &[u8]) -> Self {
        let mut bytes = image.strip_prefix(b"PFP3").expect("expected a pixel image");
        let extent = [number(&mut bytes), number(&mut bytes)];
        assert!(!extent.contains(&0), "empty pixel image");
        let mut recipes = Vec::new();
        let field = read(&mut bytes, &mut recipes);
        let shaders = Shaders::read(&mut bytes, &field, extent);
        assert!(bytes.is_empty(), "trailing pixel image bytes");
        let cache = PlaneCache::extracted(&recipes);
        Self {
            field,
            cache,
            shaders,
            simd: None,
        }
    }
    /// Samples used and reserved, and the number of planes touched.
    #[must_use]
    pub fn residency(&self) -> [usize; 3] {
        let (used, total) = self.cache.samples();
        [self.cache.resident(), used, total]
    }
    /// Resolve all inputs for a device with immutable storage.
    pub fn capture(&self, dispatch: impl FnOnce(usize, &(dyn Fn(usize) + Sync))) -> Kernel {
        self.cache.capture_with(&self.field, dispatch)
    }
    /// Apply the image's declared arguments to a pixel frame.
    ///
    /// # Panics
    ///
    /// Panics when `args` is not one value per argument, or holds one its
    /// argument does not take.
    pub fn bind(&mut self, extent: [u32; 2], args: &[f32]) -> Manifold {
        assert_eq!(self.shaders.extent, extent, "image extent changed");
        let (program, block) = self.simd.get_or_insert_with(|| {
            let program = self.shaders.compile(&self.field).with_cache(&self.cache);
            let block = program.block();
            (program, block)
        });

        if let Err(refused) = block.set_declared(args.iter().copied()) {
            panic!("scene arguments: {refused}");
        }
        program.with_uniforms(block)
    }
}

#[test]
fn constrained_plane_archive_stores_only_the_selected_row_program() {
    use pixelflow_ir::{
        OpKind, Uniform,
        requirement::{Domain, Requirement},
    };
    let mut source = ExprArena::new();
    let input = Uniform::new(7.);
    let slot = source.declare_uniform(input.decl());
    let x = source.push_uniform(slot);
    let sum = source.push_binary(OpKind::Add, x, x);
    let req = Requirement {
        inputs: alloc::vec![Domain::Count([0, 255])],
        scheduled: 0,
        abs_error: (0, 1.try_into().unwrap()),
    };
    let (a, r) = pixelflow_search::representation::defer(&source, sum, &req).unwrap();
    let body = Kernel::from_parts(a, r).by_ref().add(&Kernel::x());
    let grid = [37, 5];
    let slot = DiscreteParam::new(grid);
    let shape = LatticeShape::new(super::cache::Plane::step(grid));
    assert!(body.term().has_precision());
    let expected = super::term::rows(&body, shape);
    let mut bytes = Vec::new();
    write(&mut bytes, &slot.nearest(), &[(slot, body, grid)]);
    let mut recipes = Vec::new();
    let mut bytes = bytes.as_slice();
    let _field = read(&mut bytes, &mut recipes);
    assert!(bytes.is_empty());
    let [(_, program, extent)] = recipes.as_slice() else {
        panic!("missing producer")
    };
    assert_eq!(*extent, grid);
    assert!(!program.term().has_precision());
    assert_eq!(
        program.term().canonical().key,
        expected.0.term(expected.1).canonical().key
    );
}
