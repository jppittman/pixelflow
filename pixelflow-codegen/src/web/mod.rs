//! Cross-compile packed pixel and real-valued fields. Targets share the
//! optimizer and canonical argument order. Pixels use a read-only table
//! image. Compute dispatches retain their inputs as separate planes.
mod wasm;
use crate::backend::Backend;
use pixelflow_ir::{ExprArena, ExprId, Kernel, LatticeShape, Uniform};
pub use wasm::simd_bytes;
type Error = Box<dyn std::error::Error>;

/// A browser program with its linked input data.
pub struct Pixels {
    graph: Graph,
    /// Read-only tables in little-endian order.
    pub tables: Vec<u8>,
    /// Canonical slot for each caller argument.
    pub slots: Vec<usize>,
    /// Initial argument block including captured constants.
    pub defaults: Vec<f32>,
}

struct Graph {
    arena: ExprArena,
    root: ExprId,
    extent: [u32; 2],
    tables: Vec<(u32, u32)>,
    words: u32,
}

impl Pixels {
    /// Shared memory required by the SIMD module, in 64 KiB Wasm pages.
    pub fn minimum_pages(&self) -> Result<u64, Error> {
        let g = &self.graph;
        wasm::minimum_pages(g.extent, g.words, g.arena.uniforms().len())
    }

    /// Emit a SIMD128 module importing shared env.memory. The exported
    /// collapse(first_row, exclusive_end, tables, args, output) takes byte
    /// addresses. Output begins at the first pixel of the supplied stripe.
    pub fn wasm(&self) -> Result<Vec<u8>, Error> {
        let g = &self.graph;
        wasm::pixels(
            "collapse",
            (&g.arena, &[g.root], &[0]),
            g.extent,
            &g.tables,
            wasm::Abi::Linear {
                pages: self.minimum_pages()?,
            },
        )
    }

    /// Emit a fullscreen triangle and fragment shader. The low byte is red.
    /// Storage bindings 0 and 1 hold canonical arguments and tables respectively.
    pub fn wgsl(&self) -> Result<String, Error> {
        let g = &self.graph;
        crate::wgsl::pixels(&g.arena, g.root, &g.tables)
    }
}

struct Browser;
impl Backend for Browser {
    type Program = Graph;
    type Error = Error;
    fn emit(
        &self,
        arena: &ExprArena,
        root: ExprId,
        shape: LatticeShape,
    ) -> Result<Self::Program, Error> {
        let mut words = 0u32;
        let mut tables = Vec::new();
        for b in arena.buffers() {
            let len = b
                .width
                .checked_mul(b.height)
                .filter(|&n| n > 0)
                .ok_or("invalid table extent")?;
            tables.push((words, len));
            words = words.checked_add(len).ok_or("table overflow")?;
        }
        Ok(Graph {
            arena: arena.clone(),
            root,
            extent: shape.extent(),
            tables,
            words,
        })
    }
}
/// One real-valued WebGPU dispatch. Its binding order is canonical even
/// if the optimizer eliminates a read. The driver supplies read-only inputs
/// at bindings 2 and up, with defaults at 0 and a new output at 1.
pub struct Compute {
    /// Source of the collapse entry.
    pub source: String,
    /// Number of workgroups across and down.
    pub groups: [u32; 2],
    /// Exact output lattice, excluding dispatch padding.
    pub extent: [u32; 2],
    /// Captured argument values in link order.
    pub defaults: Vec<f32>,
    /// Input table identities and shapes in link order.
    pub inputs: Vec<pixelflow_ir::arena::BufferDecl>,
}

impl Compute {
    /// Compile an integer-indexed field through the ordinary browser backend.
    pub fn compile(kernel: &Kernel, extent: [u32; 2]) -> Result<Self, Error> {
        if extent.contains(&0) {
            return Err("empty WebGPU lattice".into());
        }
        if extent
            .iter()
            .any(|&n| u64::from(n - 1) > pixelflow_ir::Fold::EXACT_BOUND)
        {
            return Err("WebGPU lattice coordinates must be exact in f32".into());
        }
        let plan = &kernel.link_signature().expanded;
        let graph = Browser.compile(
            kernel,
            LatticeShape::new(extent),
            &plan.buffers,
            &plan.uniforms,
        )?;
        let (source, groups) =
            crate::wgsl::compute(&graph.arena, graph.root, &graph.tables, extent)?;
        Ok(Self {
            source,
            groups,
            extent,
            defaults: plan.uniforms.iter().map(|u| u.default).collect(),
            inputs: plan.buffers.clone(),
        })
    }
}

/// Fragment code and its binding layout. The driver supplies table data on first use.
pub struct Fragment {
    /// WGSL for the packed field.
    pub source: String,
    /// Byte length of the immutable storage binding.
    pub table_bytes: usize,
    /// Argument positions in the canonical block.
    pub slots: Vec<usize>,
    /// Captured uniform values.
    pub defaults: Vec<f32>,
}

fn slots(
    uniforms: &[pixelflow_ir::arena::UniformDecl],
    args: &[Uniform],
) -> Result<Vec<usize>, Error> {
    args.iter()
        .map(|a| {
            uniforms
                .iter()
                .position(|u| a.identity() == u.id)
                .ok_or_else(|| "missing browser uniform".into())
        })
        .collect()
}

/// Emit directly from the extracted row term, before its tables are populated.
pub fn fragment(
    rows: &(ExprArena, ExprId),
    extent: [u32; 2],
    args: &[Uniform],
) -> Result<Fragment, Error> {
    let (arena, root) = rows;
    let graph = Browser.emit(arena, *root, LatticeShape::new(extent))?;
    Ok(Fragment {
        source: crate::wgsl::pixels(arena, *root, &graph.tables)?,
        table_bytes: (graph.words as usize)
            .checked_mul(4)
            .ok_or("table byte count overflow")?,
        slots: slots(arena.uniforms(), args)?,
        defaults: arena.uniforms().iter().map(|u| u.default).collect(),
    })
}

/// Compile a packed-word field sampled at pixel centers. Arguments are linked by identity.
pub fn pixels(kernel: &Kernel, extent: [u32; 2], args: &[Uniform]) -> Result<Pixels, Error> {
    if extent.contains(&0) {
        return Err("empty browser lattice".into());
    }
    let shape = LatticeShape::new(extent);
    let plan = &kernel.link_signature().expanded;
    let slots = slots(&plan.uniforms, args)?;
    let mut tables = Vec::new();
    for b in &plan.buffers {
        let (_, data) = kernel
            .buffer_data()
            .find(|(id, _)| *id == b.id)
            .ok_or("missing browser table")?;
        if b.width.checked_mul(b.height) != Some(u32::try_from(data.len())?) {
            return Err("browser table length mismatch".into());
        }
        tables.extend(data.iter().flat_map(|x| x.to_le_bytes()));
    }
    let graph = Browser.compile(kernel, shape, &plan.buffers, &plan.uniforms)?;
    Ok(Pixels {
        graph,
        tables,
        slots,
        defaults: plan.uniforms.iter().map(|u| u.default).collect(),
    })
}

/// Emit the JIT entry for a table directory, sample origin and row stride.
pub fn executable(arena: &ExprArena, root: ExprId, shape: LatticeShape) -> Result<Vec<u8>, Error> {
    let tables = arena
        .buffers()
        .iter()
        .map(|b| (0, b.width.checked_mul(b.height).expect("table overflow")))
        .collect::<Vec<_>>();
    wasm::pixels(
        "collapse",
        (arena, &[root], &[0]),
        shape.extent(),
        &tables,
        wasm::Abi::Directory,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_simd(bytes: &[u8], script: &str) {
        use std::{
            io::Write,
            process::{Command, Stdio},
        };
        let mut child = Command::new("node")
            .args(["-e", script])
            .stdin(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(bytes).unwrap();
        assert!(child.wait().unwrap().success());
    }

    fn nested_select() -> (ExprArena, ExprId) {
        use pixelflow_ir::{
            OpKind,
            arena::{BufferDecl, BufferIdentity},
        };
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_const(0.);
        let [left, middle, right] = [(); 3].map(|_| {
            let table = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 16,
                height: 1,
            });
            a.push_gather(table, x, y)
        });
        let four = a.push_const(4.);
        let eight = a.push_const(8.);
        let lt4 = a.push_binary(OpKind::Lt, x, four);
        let lt8 = a.push_binary(OpKind::Lt, x, eight);
        let rest = a.push_ternary(OpKind::If, lt8, middle, right);
        let root = a.push_ternary(OpKind::If, lt4, left, rest);
        (a, root)
    }

    #[test]
    fn fragment_keeps_float_math_and_mask_logic_typed() {
        use pixelflow_ir::OpKind;
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let sum = a.push_binary(OpKind::Add, x, y);
        let less = a.push_binary(OpKind::Lt, x, y);
        let greater = a.push_binary(OpKind::Gt, sum, y);
        for (logic, symbol) in [(OpKind::BitAnd, " && "), (OpKind::BitOr, " || ")] {
            let both = a.push_binary(logic, less, greater);
            let root = a.push_ternary(OpKind::If, both, sum, x);
            let shader = crate::wgsl::pixels(&a, root, &[]).unwrap();
            assert!(shader.contains(symbol), "{shader}");
            assert!(!shader.contains("0xffffffffu"), "{shader}");
            assert_eq!(shader.matches("bitcast<u32>").count(), 1, "{shader}");
            let mixed = a.push_binary(logic, both, sum);
            let shader = crate::wgsl::pixels(&a, mixed, &[]).unwrap();
            assert!(shader.contains("0xffffffffu"), "{shader}");
        }
    }

    #[test]
    fn quantifier_feedback_keeps_mask_bits() {
        for field in [
            Kernel::any_over(8, |i| i.lt(&Kernel::x())),
            Kernel::all_over(8, |i| i.lt(&Kernel::x())),
        ] {
            let shader = pixels(&field, [4, 1], &[]).unwrap().wgsl().unwrap();
            assert!(shader.contains("loop {"), "{shader}");
            assert!(shader.contains("0xffffffffu"), "{shader}");
            assert!(!shader.contains("bitcast<f32>(select("), "{shader}");
        }
    }

    #[test]
    fn repeated_sentinel_joins_keep_their_float_representation() {
        use pixelflow_ir::OpKind;
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let limit = a.push_const(0.125);
        let sentinel = a.push_const(f32::NAN);
        let mut result = x;
        for coord in [x, y] {
            let mask = a.push_binary(OpKind::Lt, coord, limit);
            result = a.push_ternary(OpKind::If, mask, result, sentinel);
        }
        let root = a.push_unary(OpKind::TruncToInt, result);
        let shader = crate::wgsl::pixels(&a, root, &[]).unwrap();
        assert_eq!(shader.matches("bitcast<f32>").count(), 1, "{shader}");
        assert!(!shader.contains("bitcast<u32>"), "{shader}");
    }

    #[test]
    fn fragment_loads_stay_inside_their_select_arms() {
        let (a, root) = nested_select();
        let shader = crate::wgsl::pixels(&a, root, &[(0, 16), (16, 16), (32, 16)]).unwrap();
        let mut depth = 0;
        let mut loads = Vec::new();
        for line in shader.lines() {
            if line.starts_with("if (") {
                depth += 1;
            }
            if line.contains("tables[") {
                loads.push(depth);
            }
            if line == "}" && depth > 0 {
                depth -= 1;
            }
        }
        assert_eq!(loads, [1, 2, 2]);
    }

    #[test]
    #[ignore = "requires Node.js with Wasm SIMD"]
    fn nested_select_skips_unreachable_tables() {
        let (a, root) = nested_select();
        let bytes = executable(&a, root, LatticeShape::new([4, 1])).unwrap();
        run_simd(
            &bytes,
            r#"
            const assert = require("node:assert/strict");
            const memory = new WebAssembly.Memory({initial:1, maximum:1, shared:true});
            const code = new WebAssembly.Module(require("node:fs").readFileSync(0));
            const {collapse} = new WebAssembly.Instance(code,{env:{memory}}).exports;
            const origin = new Float32Array(memory.buffer,0,2);
            const dir = new Uint32Array(memory.buffer,8,3);
            const out = new Float32Array(memory.buffer,512,4);
            for(let j=0;j<3;j++){
                const data=new Float32Array(memory.buffer,64+j*64,16);
                for(let i=0;i<16;i++)data[i]=100*j+i;
            }
            for(const x of [0,4,8,2,6]){
                origin[0]=x;
                dir.fill(memory.buffer.byteLength);
                for(let i=x;i<x+4;i++) dir[i>>2]=64+64*(i>>2);
                collapse(0,4,8,0,512);
                assert.deepEqual([...out],[x,x+1,x+2,x+3].map(i=>100*(i>>2)+i));
            }
            dir.fill(memory.buffer.byteLength);
            assert.throws(()=>collapse(0,4,8,0,512),WebAssembly.RuntimeError);
        "#,
        );
    }

    #[test]
    #[ignore = "requires Node.js with Wasm SIMD"]
    fn shared_gather_runs_only_when_a_sibling_needs_it() {
        use pixelflow_ir::{
            OpKind as Op,
            arena::{BufferDecl, BufferIdentity},
        };
        let mut a = ExprArena::new();
        let table = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 16,
            height: 1,
        });
        let x = a.push_var(0);
        let zero = a.push_const(0.);
        let four = a.push_const(4.);
        let eight = a.push_const(8.);
        let value = a.push_gather(table, x, zero);
        for (lo, hi) in [(Op::Lt, Op::Ge), (Op::Lt, Op::Lt), (Op::Ge, Op::Lt)] {
            let left = a.push_binary(lo, x, four);
            let first = if lo == Op::Lt {
                a.push_ternary(Op::If, left, value, zero)
            } else {
                a.push_ternary(Op::If, left, zero, value)
            };
            let right = a.push_binary(hi, x, eight);
            let second = if hi == Op::Ge {
                a.push_ternary(Op::If, right, value, zero)
            } else {
                a.push_ternary(Op::If, right, zero, value)
            };
            let root = a.push_binary(Op::Add, first, second);
            let bytes = executable(&a, root, LatticeShape::new([4, 1])).unwrap();
            run_simd(
                &bytes,
                r#"
                const assert = require("node:assert/strict");
                const memory = new WebAssembly.Memory({initial:1,maximum:1,shared:true});
                const code = new WebAssembly.Module(require("node:fs").readFileSync(0));
                const {collapse}=new WebAssembly.Instance(code,{env:{memory}}).exports;
                const origin=new Float32Array(memory.buffer,0,2);
                const dir=new Uint32Array(memory.buffer,8,1);
                const data=new Float32Array(memory.buffer,64,16);
                const out=new Float32Array(memory.buffer,512,4);
                for(let i=0;i<16;i++)data[i]=i+1;
                for(const x of [0,2,4,6,8]){
                    origin[0]=x;
                    dir[0]=x===4?memory.buffer.byteLength:64;
                    collapse(0,4,8,0,512);
                    assert.deepEqual([...out],[x,x+1,x+2,x+3].map(i=>i<4||i>=8?i+1:0));
                }
                dir[0]=memory.buffer.byteLength;
                assert.throws(()=>collapse(0,4,8,0,512),WebAssembly.RuntimeError);
            "#,
            );
        }
    }

    #[test]
    #[ignore = "requires Node.js with Wasm SIMD"]
    fn directory_preserves_pitch_origin_and_tail() {
        use pixelflow_ir::arena::{BufferDecl, BufferIdentity};
        let mut arena = ExprArena::new();
        let table = arena.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 16,
            height: 4,
        });
        let x = arena.push_var(0);
        let y = arena.push_var(1);
        let root = arena.push_gather(table, x, y);
        let bytes = executable(&arena, root, LatticeShape::new([7, 2])).unwrap();
        let script = r#"
            const assert = require("node:assert/strict");
            const memory = new WebAssembly.Memory({initial:1, maximum:1, shared:true});
            const code = new WebAssembly.Module(require("node:fs").readFileSync(0));
            const {collapse} = new WebAssembly.Instance(code,{env:{memory}}).exports;
            new Float32Array(memory.buffer,0,2).set([3,1]);
            new Uint32Array(memory.buffer,8,1)[0] = 64;
            const data = new Float32Array(memory.buffer,64,64);
            for (let i=0; i<data.length; i++) data[i]=i;
            const out = new Float32Array(memory.buffer,512,20).fill(-1);
            collapse(0,10,8,0,512);
            assert.deepEqual([...out],[19,20,21,22,23,24,25,-1,-1,-1,35,36,37,38,39,40,41,-1,-1,-1]);
        "#;
        run_simd(&bytes, script);
    }

    #[test]
    fn canonical_arguments_keep_captured_defaults() {
        let a = Uniform::new(2.);
        let b = Uniform::new(7.);
        let k = Kernel::x()
            .mul(&a.kernel())
            .add(&b.kernel())
            .trunc_to_int()
            .into_kernel();
        let linked = pixels(&k, [8, 2], &[b]).unwrap();
        assert_eq!(linked.defaults[linked.slots[0]], 7.);
        assert!(linked.defaults.contains(&2.));
        assert!(linked.wasm().unwrap().starts_with(b"\0asm"));
        assert!(linked.wgsl().unwrap().contains("@fragment"));
        assert!(pixels(&k, [8, 2], &[Uniform::new(7.)]).is_err());
    }

    #[test]
    fn shared_memory_includes_the_uniform_after_a_full_plane() {
        let u = Uniform::new(1.);
        let k = Kernel::x().add(&u.kernel());
        let linked = pixels(&k, [2048, 2048], &[u]).unwrap();
        assert_eq!(linked.minimum_pages().unwrap(), 257);
    }

    #[test]
    fn partial_batches_compile_on_both_targets() {
        let k = Kernel::x().trunc_to_int().into_kernel();
        let linked = pixels(&k, [7, 2], &[]).unwrap();
        linked.wasm().unwrap();
        linked.wgsl().unwrap();
        assert!(pixels(&k, [0, 2], &[]).is_err());
    }
}
