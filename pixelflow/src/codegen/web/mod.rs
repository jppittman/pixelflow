//! Cross-compile packed pixel kernels. Targets share the authored kernel,
//! canonical argument order and contiguous, read-only f32 table image.
pub(crate) mod wasm;
use crate::ir::{ExprArena, ExprId, Kernel, LatticeShape, Uniform};
pub(crate) use wasm::SimdProfile;
pub use wasm::{cost_model, cost_vector, search_model};
type Error = Box<dyn std::error::Error>;

/// A browser program with its linked input data.
pub struct Pixels {
    kernel: Kernel,
    shape: LatticeShape,
    profile: SimdProfile,
    /// Read-only tables in little-endian order.
    pub tables: Vec<u8>,
    /// Canonical slot for each caller argument.
    pub slots: Vec<usize>,
    /// The argument block, holding captured constants. The host sets the
    /// caller's at [`Pixels::slots`]; it gives up no values while one that was
    /// declared without any is unset, and refuses one the argument does not
    /// take.
    pub args: crate::ir::Bindings,
}

struct Graph {
    arena: ExprArena,
    root: ExprId,
    tables: Vec<(u32, u32)>,
}

impl Pixels {
    /// Shared memory required by the SIMD module, in 64 KiB Wasm pages.
    pub fn minimum_pages(&self) -> Result<u64, Error> {
        wasm::minimum_pages(
            self.shape.extent(),
            u32::try_from(self.tables.len() / 4)?,
            self.kernel.link_signature().expanded.uniforms.len(),
        )
    }

    /// Emit a Wasm SIMD module importing shared `env.memory`.
    /// The exported `collapse(first_row, exclusive_end, tables, args, output)`
    /// takes byte addresses. Output begins at the first pixel of the supplied
    /// stripe.
    pub fn wasm(&self) -> Result<Vec<u8>, Error> {
        self.wasm_for(self.profile)
    }

    /// Emit a Wasm SIMD module for an explicit [`SimdProfile`] importing
    /// shared `env.memory`.
    pub(crate) fn wasm_for(&self, profile: SimdProfile) -> Result<Vec<u8>, Error> {
        let g =
            crate::codegen::backend::Backend::compile(&Browser(profile), &self.kernel, self.shape)?;
        wasm::pixels(
            g.arena.term(g.root),
            self.shape,
            &g.tables,
            wasm::Target {
                abi: wasm::Abi::Linear {
                    pages: self.minimum_pages()?,
                },
                profile,
            },
            profile.search_model(),
        )
    }

    /// Emit a fullscreen triangle and fragment shader. The low byte is red.
    /// Storage bindings 0 and 1 hold canonical arguments and tables respectively.
    pub fn wgsl(&self) -> Result<String, Error> {
        crate::codegen::wgsl_program::surface(&self.kernel, self.shape)
    }
}

struct Browser(SimdProfile);
impl crate::codegen::backend::Backend for Browser {
    type Program = Graph;
    type Error = Error;
    fn extract_rows(
        &self,
        kernel: &Kernel,
        shape: LatticeShape,
        model: &crate::search::egraph::decision::SearchModel,
    ) -> Result<alloc::sync::Arc<(ExprArena, ExprId)>, Error> {
        let lanes = core::num::NonZeroU32::new(wasm::LANES).expect("SIMD lanes");
        Ok(crate::codegen::schedule::Rows::independent(lanes, model).extract(kernel, shape)?)
    }
    fn search_model(&self) -> &'static crate::search::egraph::decision::SearchModel {
        self.0.search_model()
    }
    fn emit(
        &self,
        arena: &ExprArena,
        root: ExprId,
        _shape: LatticeShape,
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
            tables,
        })
    }
}
fn slots(
    uniforms: &[crate::ir::arena::UniformDecl],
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

impl SimdProfile {
    /// Link the inputs of a packed-word field sampled at pixel centers for this Wasm SIMD
    /// profile. Arguments are linked by identity.
    pub(crate) fn pixels(
        self,
        kernel: &Kernel,
        extent: [u32; 2],
        args: &[Uniform],
    ) -> Result<Pixels, Error> {
        if extent.contains(&0) {
            return Err("empty browser lattice".into());
        }
        let shape = LatticeShape::new(extent);
        let plan = &kernel.link_signature().expanded;
        let slots = slots(&plan.uniforms, args)?;
        crate::ir::OpenArguments::none_beyond(&plan.uniforms, args)?;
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
        Ok(Pixels {
            kernel: kernel.clone(),
            shape,
            profile: self,
            tables,
            slots,
            args: crate::ir::Bindings::new(&plan.uniforms),
        })
    }

    /// Emit the JIT entry for a table directory, sample origin and row stride
    /// targeting this Wasm SIMD profile.
    #[cfg(test)]
    pub(crate) fn executable(
        self,
        arena: &ExprArena,
        root: ExprId,
        shape: LatticeShape,
    ) -> Result<Vec<u8>, Error> {
        self.executable_with_schedule(arena.term(root), shape, self.search_model())
    }

    pub(crate) fn executable_with_schedule(
        self,
        term: crate::ir::Term<'_>,
        shape: LatticeShape,
        model: &crate::search::egraph::decision::SearchModel,
    ) -> Result<Vec<u8>, Error> {
        let tables = term
            .env()
            .buffers
            .iter()
            .map(|b| (0, b.width.checked_mul(b.height).expect("table overflow")))
            .collect::<Vec<_>>();
        wasm::pixels(
            term,
            shape,
            &tables,
            wasm::Target {
                abi: wasm::Abi::Directory,
                profile: self,
            },
            model,
        )
    }
}

/// Active Wasm SIMD profile for this host: probed once through the `jit` WASI
/// seam on `wasm32`, and portable baseline SIMD128 on native build hosts.
pub(crate) fn host_profile() -> SimdProfile {
    static PROFILE: std::sync::OnceLock<SimdProfile> = std::sync::OnceLock::new();
    *PROFILE.get_or_init(|| {
        SimdProfile::from_probe_flag(crate::codegen::host_policy::wasm_relaxed_simd_flag())
    })
}

/// Link the inputs of a packed-word field sampled at pixel centers for portable Wasm
/// SIMD128. Arguments are linked by identity.
pub fn pixels(kernel: &Kernel, extent: [u32; 2], args: &[Uniform]) -> Result<Pixels, Error> {
    SimdProfile::Baseline.pixels(kernel, extent, args)
}

/// Emit the JIT entry for a table directory, sample origin and row stride,
/// targeting the active host's Wasm SIMD profile (portable SIMD128 on native
/// build hosts, or Relaxed SIMD when confirmed by the browser probe).
pub fn executable(arena: &ExprArena, root: ExprId, shape: LatticeShape) -> Result<Vec<u8>, Error> {
    let profile = host_profile();
    profile.executable_with_schedule(arena.term(root), shape, profile.search_model())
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

    #[test]
    #[ignore = "requires Node.js with Wasm SIMD"]
    fn linked_schedule_reuses_the_same_module() {
        let count = crate::ScheduleParam::new(3);
        let child = Kernel::x().add(&Kernel::constant(7.)).by_ref();
        let kernel = Kernel::over_schedule(crate::Monoid::SUM, count, |i| child.add(i));
        let artifact = crate::Lattice::new([16, 2])
            .on(crate::codegen::aot::Targets)
            .compile(&kernel)
            .unwrap();
        run_simd(
            &artifact.wasm,
            r#"
            const assert = require("node:assert/strict");
            const memory = new WebAssembly.Memory({initial:1, maximum:1, shared:true});
            const code = new WebAssembly.Module(require("node:fs").readFileSync(0));
            const {collapse} = new WebAssembly.Instance(code,{env:{memory}}).exports;
            const args = new Float32Array(memory.buffer,0,1);
            const out = new Float32Array(memory.buffer,512,32);
            for (const n of [0,3,5]) {
                args[0] = n;
                out.fill(-1);
                collapse(0,16,8,0,512);
                for (let i=0; i<32; ++i)
                    assert.equal(out[i],n*(7+i%16)+n*(n-1)/2);
            }
        "#,
        );
    }

    #[test]
    #[ignore = "requires Node.js with Wasm SIMD"]
    fn nested_definitions_preserve_pixel_centers_and_captures() {
        let gain = Uniform::new(2.);
        let k = crate::codegen::linker::nested(gain);
        use crate::codegen::backend::Backend;
        let shape = LatticeShape::new([16, 2]);
        let profile = SimdProfile::Baseline;
        let model = crate::codegen::linker::held(profile.search_model());
        let graph = Browser(profile)
            .compile_with_search(&k, shape, &model)
            .unwrap();
        assert!(graph.arena.at(graph.root).names_a_kernel());
        let target = wasm::Target {
            abi: wasm::Abi::Linear { pages: 1 },
            profile,
        };
        let bytes = wasm::pixels(
            graph.arena.term(graph.root),
            shape,
            &graph.tables,
            target,
            &model,
        )
        .unwrap();
        run_simd(
            &bytes,
            r#"
            const assert=require("node:assert/strict");
            const memory=new WebAssembly.Memory({initial:8,maximum:65536,shared:true});
            const code=new WebAssembly.Module(require("node:fs").readFileSync(0));
            const {collapse}=new WebAssembly.Instance(code,{env:{memory}}).exports;
            const out=new Float32Array(memory.buffer,512,32);
            for (const gain of [2,-5]) {
                new Float32Array(memory.buffer,0,1)[0]=gain;
                collapse(0,2,256,0,512);
                for(let i=0;i<32;i++) assert.equal(out[i],4032*(i%16+.5)+496*(1.5+(i>>4))+2016+160*gain);
            }
        "#,
        );
    }

    fn nested_select() -> (ExprArena, ExprId) {
        use crate::ir::{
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
        use crate::ir::OpKind;
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let sum = a.push_binary(OpKind::Add, x, y);
        let less = a.push_binary(OpKind::Lt, x, y);
        let greater = a.push_binary(OpKind::Gt, sum, y);
        for (logic, symbol) in [(OpKind::BitAnd, " && "), (OpKind::BitOr, " || ")] {
            let both = a.push_binary(logic, less, greater);
            let root = a.push_ternary(OpKind::If, both, sum, x);
            let shader = crate::codegen::wgsl::pixels(&a, root, &[]).unwrap();
            assert!(shader.contains(symbol), "{shader}");
            assert!(!shader.contains("0xffffffffu"), "{shader}");
            assert_eq!(shader.matches("bitcast<u32>").count(), 1, "{shader}");
            let mixed = a.push_binary(logic, both, sum);
            let shader = crate::codegen::wgsl::pixels(&a, mixed, &[]).unwrap();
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
        use crate::ir::OpKind;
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
        let shader = crate::codegen::wgsl::pixels(&a, root, &[]).unwrap();
        assert_eq!(shader.matches("bitcast<f32>").count(), 1, "{shader}");
        assert!(!shader.contains("bitcast<u32>"), "{shader}");
    }

    #[test]
    fn fragment_loads_stay_inside_their_select_arms() {
        let (a, root) = nested_select();
        let shader =
            crate::codegen::wgsl::pixels(&a, root, &[(0, 16), (16, 16), (32, 16)]).unwrap();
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

    fn shift_arena(a: &ExprArena, root: ExprId) -> (ExprArena, ExprId) {
        let mut s = a.clone();
        let ux = s.declare_uniform(crate::ir::Uniform::new(0.0).decl());
        let uy = s.declare_uniform(crate::ir::Uniform::new(0.0).decl());
        let x0 = s.push_var(0);
        let y0 = s.push_var(1);
        let ox = s.push_uniform(ux);
        let oy = s.push_uniform(uy);
        let sx = s.push_binary(crate::ir::OpKind::Add, x0, ox);
        let sy = s.push_binary(crate::ir::OpKind::Add, y0, oy);
        let sroot = s.substitute_vars_with(root, &[(0, sx), (1, sy)]);
        (s, sroot)
    }

    #[test]
    #[ignore = "requires Node.js with Wasm SIMD"]
    fn nested_select_skips_unreachable_tables() {
        let (a, root) = nested_select();
        let (a, root) = shift_arena(&a, root);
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
        use crate::ir::{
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
            let (sa, sroot) = shift_arena(&a, root);
            let bytes = executable(&sa, sroot, LatticeShape::new([4, 1])).unwrap();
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
    fn directory_preserves_origin_and_tail() {
        use crate::ir::arena::{BufferDecl, BufferIdentity};
        let mut arena = ExprArena::new();
        let table = arena.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 16,
            height: 4,
        });
        let x = arena.push_var(0);
        let y = arena.push_var(1);
        let root = arena.push_gather(table, x, y);
        let (arena, root) = shift_arena(&arena, root);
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
            const out = new Float32Array(memory.buffer,512,14).fill(-1);
            collapse(0,0,8,0,512);
            assert.deepEqual([...out],[19,20,21,22,23,24,25,35,36,37,38,39,40,41]);
        "#;
        run_simd(&bytes, script);
    }

    /// `op` on the words of two tables of sixteen, column by column: a shift's
    /// second operand is the literal count instead.
    fn on_two_tables(op: crate::ir::OpKind) -> (ExprArena, ExprId) {
        use crate::ir::{
            OpKind,
            arena::{BufferDecl, BufferIdentity},
        };
        const COUNT: f32 = 5.;
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_const(0.);
        let [left, right] = [(); 2].map(|_| {
            let table = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 16,
                height: 1,
            });
            let word = a.push_gather(table, x, y);
            a.push_unary(OpKind::Bits, word)
        });
        let right = if op == OpKind::Sar {
            a.push_const(COUNT)
        } else {
            right
        };
        let root = a.push_binary(op, left, right);
        (a, root)
    }

    /// Each word op is its one SIMD128 instruction, `0xFD` and the opcode the
    /// WebAssembly SIMD specification numbers it, in LEB128.
    #[test]
    fn a_word_op_is_its_simd128_instruction() {
        use crate::ir::OpKind;
        for (op, encoding) in [
            (OpKind::BitXor, &[0xFD, 0x51][..]),
            (OpKind::ISub, &[0xFD, 0xB1, 0x01]),
            (OpKind::IMul, &[0xFD, 0xB5, 0x01]),
            (OpKind::IMin, &[0xFD, 0xB6, 0x01]),
            (OpKind::IMax, &[0xFD, 0xB8, 0x01]),
            (OpKind::UMin, &[0xFD, 0xB7, 0x01]),
            (OpKind::Sar, &[0xFD, 0xAC, 0x01]),
        ] {
            let (a, root) = on_two_tables(op);
            let module = executable(&a, root, LatticeShape::new([16, 1])).unwrap();
            assert!(
                module.windows(encoding.len()).any(|code| code == encoding),
                "{op:?}"
            );
        }
    }

    #[test]
    #[ignore = "requires Node.js with Wasm SIMD"]
    fn a_word_op_computes_what_the_integers_say() {
        use crate::ir::OpKind;
        for (op, oracle) in [
            (OpKind::BitXor, "a ^ b"),
            (OpKind::IAdd, "a + b"),
            (OpKind::ISub, "a - b"),
            (OpKind::IMul, "Math.imul(a, b)"),
            (OpKind::IMin, "Math.min(a, b)"),
            (OpKind::IMax, "Math.max(a, b)"),
            (OpKind::UMin, "Math.min(a >>> 0, b >>> 0)"),
            (
                OpKind::UAddSat,
                "Math.min((a >>> 0) + (b >>> 0), 0xffffffff)",
            ),
            (OpKind::Sar, "a >> 5"),
        ] {
            let (a, root) = on_two_tables(op);
            let module = executable(&a, root, LatticeShape::new([16, 1])).unwrap();
            let script = r#"
                const assert = require("node:assert/strict");
                const memory = new WebAssembly.Memory({initial:1, maximum:1, shared:true});
                const code = new WebAssembly.Module(require("node:fs").readFileSync(0));
                const {collapse} = new WebAssembly.Instance(code,{env:{memory}}).exports;
                const edges = [0, 1, -1, 1<<31, 0x7fffffff, 0x7fc00001, 0x7f800001, 0x10001];
                new Uint32Array(memory.buffer,8,2).set([64,128]);
                const left = new Int32Array(memory.buffer,64,16);
                const right = new Int32Array(memory.buffer,128,16);
                const out = new Int32Array(memory.buffer,512,16);
                for (const turn of edges.keys()) {
                    for (let i=0; i<16; i++) {
                        left[i] = edges[i % 8] + (i >> 3);
                        right[i] = edges[(i + turn) % 8];
                    }
                    collapse(0,16,8,0,512);
                    for (let i=0; i<16; i++) {
                        const [a, b] = [left[i], right[i]];
                        assert.equal(out[i], (ORACLE) | 0, `ORACLE: ${a}, ${b}`);
                    }
                }
            "#;
            run_simd(&module, &script.replace("ORACLE", oracle));
        }
    }

    /// Both bit matrix products with a matrix per lane, `(a, b)`, on `a ^ b`,
    /// against the entries read one at a time.
    #[test]
    #[ignore = "requires Node.js with Wasm SIMD"]
    fn a_bit_matrix_product_computes_what_scalar_code_says() {
        use crate::ir::OpKind;
        for (op, join) in [(OpKind::BitMatXor, "^"), (OpKind::BitMatOr, "|")] {
            let (mut a, x) = on_two_tables(OpKind::BitXor);
            let [m0, m1] = {
                let kids = a.at(x).kids();
                [kids[0], kids[1]].map(|kid| a.id_of(kid))
            };
            let root = a.push_ternary(op, m0, m1, x);
            let module = executable(&a, root, LatticeShape::new([16, 1])).unwrap();
            let script = r#"
                const assert = require("node:assert/strict");
                const memory = new WebAssembly.Memory({initial:1, maximum:1, shared:true});
                const code = new WebAssembly.Module(require("node:fs").readFileSync(0));
                const {collapse} = new WebAssembly.Instance(code,{env:{memory}}).exports;
                new Uint32Array(memory.buffer,8,2).set([64,128]);
                const left = new Uint32Array(memory.buffer,64,16);
                const right = new Uint32Array(memory.buffer,128,16);
                const out = new Uint32Array(memory.buffer,512,16);
                let seed = 0x2545f491;
                const next = () => {
                    seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5;
                    return seed >>> 0;
                };
                for (let turn=0; turn<32; turn++) {
                    for (let i=0; i<16; i++) { left[i] = next(); right[i] = next(); }
                    collapse(0,16,8,0,512);
                    for (let i=0; i<16; i++) {
                        const m = BigInt(left[i]) | BigInt(right[i]) << 32n;
                        const x = left[i] ^ right[i];
                        let want = 0;
                        for (let bit=0; bit<32; bit++) {
                            const [k, r] = [bit >> 3, bit & 7];
                            let y = 0;
                            for (let c=0; c<8; c++)
                                y = y JOIN (Number(m >> BigInt(8*c + r) & 1n) & x >> (8*k + c));
                            want |= y << bit;
                        }
                        assert.equal(out[i], want >>> 0, `JOIN: ${left[i]}, ${right[i]}`);
                    }
                }
            "#;
            run_simd(&module, &script.replace("JOIN", join));
        }
    }

    /// A lane-invariant `BitMatOr` (matrix varying by `y`, operand by `x`) uses
    /// `i8x16.swizzle` (`0xFD 0x0E`) nibble tables; a per-lane `BitMatOr` does
    /// not.
    #[test]
    fn lane_invariant_bitmat_or_uses_swizzle() {
        use crate::ir::{
            OpKind,
            arena::{BufferDecl, BufferIdentity},
        };
        let build = |matrix_axis: u8| {
            let mut a = ExprArena::new();
            let axis = a.push_var(matrix_axis);
            let x = a.push_var(0);
            let zero = a.push_const(0.);
            let [m0, m1, operand] = [(axis, 4u32), (axis, 4u32), (x, 16u32)].map(|(idx, width)| {
                let table = a.declare_buffer(BufferDecl {
                    id: BufferIdentity::mint(),
                    width,
                    height: 1,
                });
                let word = a.push_gather(table, idx, zero);
                a.push_unary(OpKind::Bits, word)
            });
            let root = a.push_ternary(OpKind::BitMatOr, m0, m1, operand);
            executable(&a, root, LatticeShape::new([16, 4])).unwrap()
        };
        const SWIZZLE: [u8; 2] = [0xFD, 0x0E];
        let invariant = build(1);
        assert!(invariant.windows(SWIZZLE.len()).any(|code| code == SWIZZLE));
        let per_lane = build(0);
        assert!(!per_lane.windows(SWIZZLE.len()).any(|code| code == SWIZZLE));
    }

    /// Lane-invariant `BitMatOr` through `i8x16.swizzle` matches the scalar
    /// definition across random 8x8 matrices and all 4 lanes.
    #[test]
    #[ignore = "requires Node.js with Wasm SIMD"]
    fn lane_invariant_bitmat_or_computes_what_scalar_code_says() {
        use crate::ir::{
            OpKind,
            arena::{BufferDecl, BufferIdentity},
        };
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let zero = a.push_const(0.);
        let [m0, m1, operand] = [(y, 4u32), (y, 4u32), (x, 16u32)].map(|(idx, width)| {
            let table = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width,
                height: 1,
            });
            let word = a.push_gather(table, idx, zero);
            a.push_unary(OpKind::Bits, word)
        });
        let root = a.push_ternary(OpKind::BitMatOr, m0, m1, operand);
        let module = executable(&a, root, LatticeShape::new([16, 4])).unwrap();
        let script = r#"
            const assert = require("node:assert/strict");
            const memory = new WebAssembly.Memory({initial:1, maximum:1, shared:true});
            const code = new WebAssembly.Module(require("node:fs").readFileSync(0));
            const {collapse} = new WebAssembly.Instance(code,{env:{memory}}).exports;
            new Uint32Array(memory.buffer,8,3).set([64,128,192]);
            const m0 = new Uint32Array(memory.buffer,64,4);
            const m1 = new Uint32Array(memory.buffer,128,4);
            const xs = new Uint32Array(memory.buffer,192,16);
            const out = new Uint32Array(memory.buffer,512,64);
            let seed = 0x2545f491;
            const next = () => {
                seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5;
                return seed >>> 0;
            };
            for (let turn=0; turn<32; turn++) {
                for (let row=0; row<4; row++) { m0[row] = next(); m1[row] = next(); }
                for (let col=0; col<16; col++) { xs[col] = next(); }
                collapse(0,16,8,0,512);
                for (let row=0; row<4; row++) {
                    const m = BigInt(m0[row]) | BigInt(m1[row]) << 32n;
                    for (let col=0; col<16; col++) {
                        const x = xs[col];
                        let want = 0;
                        for (let bit=0; bit<32; bit++) {
                            const [k, r] = [bit >> 3, bit & 7];
                            let y = 0;
                            for (let c=0; c<8; c++)
                                y = y | (Number(m >> BigInt(8*c + r) & 1n) & (x >>> (8*k + c)) & 1);
                            want |= y << bit;
                        }
                        assert.equal(out[row * 16 + col], want >>> 0, `row=${row}, col=${col}`);
                    }
                }
            }
        "#;
        run_simd(&module, script);
    }

    /// A fold's step is no node, so the selector itself writes a saturating
    /// sum in word arithmetic on SIMD128, which has no such 32-bit add.
    #[test]
    #[ignore = "requires Node.js with Wasm SIMD"]
    fn a_cost_fold_computes_what_scalar_code_says() {
        use crate::ir::{
            Cost,
            arena::{BufferDecl, BufferIdentity},
        };
        let table = BufferDecl {
            id: BufferIdentity::mint(),
            width: 16,
            height: 1,
        };
        // Column `x` folds the words from column `x` up, clamped to the last.
        let cost = |i: &Kernel| {
            let mut a = ExprArena::new();
            let slot = a.declare_buffer(table);
            let column = a.splice_term(Kernel::x().add(i).term());
            let zero = a.push_const(0.);
            let word = a.push_gather(slot, column, zero);
            Kernel::from_parts(a, word).bits().cost()
        };
        let sum = Cost::sum_over(0..8, cost);
        let least = Cost::min_over(0..8, cost);
        for (fold, oracle) in [
            (sum, "Math.min(a + b, 0xffffffff)"),
            (least, "Math.min(a, b)"),
        ] {
            let mut a = ExprArena::new();
            let root = a.splice_term(fold.bits().into_kernel().term());
            let module = executable(&a, root, LatticeShape::new([16, 1])).unwrap();
            let script = r#"
                const assert = require("node:assert/strict");
                const memory = new WebAssembly.Memory({initial:1, maximum:1, shared:true});
                const code = new WebAssembly.Module(require("node:fs").readFileSync(0));
                const {collapse} = new WebAssembly.Instance(code,{env:{memory}}).exports;
                new Uint32Array(memory.buffer,8,1).set([64]);
                const table = new Uint32Array(memory.buffer,64,16);
                const out = new Uint32Array(memory.buffer,512,16);
                table.set([1, 2, 3, 4, 5, 6, 7, 8, 9, 0x7fffffff, 0x7fffffff, 3,
                           0x80000001, 0x90000000, 0xffffffff, 0xfffffff0]);
                collapse(0,16,8,0,512);
                for (let x=0; x<16; x++) {
                    const words = Array.from({length: 8}, (_, i) => table[Math.min(x + i, 15)]);
                    assert.equal(out[x], words.reduce((a, b) => ORACLE), `column ${x}`);
                }
            "#;
            run_simd(&module, &script.replace("ORACLE", oracle));
        }
    }

    /// A lookup through row `row` of an eight-row table, and the bits set in
    /// its answer: four words of input, one word out per column.
    fn looked_up_then_counted(row: &Kernel) -> (ExprArena, ExprId, ExprId) {
        use crate::ir::arena::{BufferDecl, BufferIdentity};
        let [table, input] = [(4, 8), (16, 1)].map(|(width, height)| BufferDecl {
            id: BufferIdentity::mint(),
            width,
            height,
        });
        let mut a = ExprArena::new();
        // The table takes the first slot, the input the second.
        a.declare_buffer(table);
        let input = a.declare_buffer(input);
        let (x, zero) = (a.push_var(0), a.push_const(0.));
        let word = a.push_gather(input, x, zero);
        let word = Kernel::from_parts(a, word).bits();
        let found = crate::ir::Bits::lookup(table, row, &word);
        let mut a = ExprArena::new();
        a.declare_buffer(table);
        let counted = a.splice_term(found.popcount().bits().into_kernel().term());
        let found = a.splice_term(found.into_kernel().term());
        (a, found, counted)
    }

    /// A lookup whose row is the same in every lane is `i8x16.swizzle`
    /// (`0xFD 0x0E`) against a `v128.load`, and a bit count `i8x16.popcnt`
    /// (`0xFD 0x62`); a row the lanes disagree on is word arithmetic.
    #[test]
    fn a_table_op_is_its_simd128_instruction() {
        let holds = |a: &ExprArena, root, encoding: &[u8]| {
            let module = executable(a, root, LatticeShape::new([16, 1])).unwrap();
            module.windows(encoding.len()).any(|code| code == encoding)
        };
        let (a, found, counted) = looked_up_then_counted(&Kernel::y());
        assert!(holds(&a, found, &[0xFD, 0x0E]));
        assert!(holds(&a, counted, &[0xFD, 0x62]));
        let (a, found, _) = looked_up_then_counted(&Kernel::x());
        assert!(!holds(&a, found, &[0xFD, 0x0E]));
    }

    #[test]
    #[ignore = "requires Node.js with Wasm SIMD"]
    fn a_table_op_computes_what_scalar_code_says() {
        for (row, scalar) in [(Kernel::y(), "2"), (Kernel::x(), "i")] {
            let (a, found, counted) = looked_up_then_counted(&row);
            for (root, oracle) in [(found, "found"), (counted, "bits(found)")] {
                let (sa, sroot) = shift_arena(&a, root);
                let module = executable(&sa, sroot, LatticeShape::new([16, 1])).unwrap();
                let script = r#"
                    const assert = require("node:assert/strict");
                    const memory = new WebAssembly.Memory({initial:1, maximum:1, shared:true});
                    const code = new WebAssembly.Module(require("node:fs").readFileSync(0));
                    const {collapse} = new WebAssembly.Instance(code,{env:{memory}}).exports;
                    new Float32Array(memory.buffer,0,2).set([0, 2]);
                    new Uint32Array(memory.buffer,8,2).set([64,192]);
                    const table = new Uint8Array(memory.buffer,64,128);
                    const input = new Uint8Array(memory.buffer,192,64);
                    const out = new Uint32Array(memory.buffer,512,16);
                    const bits = w => { let n = 0; for (; w; w >>>= 1) n += w & 1; return n; };
                    for (let i=0; i<128; i++) table[i] = (i * 151 + 43) & 255;
                    for (let turn=0; turn<4; turn++) {
                        for (let i=0; i<64; i++) input[i] = 64 * turn + i;
                        collapse(0,16,8,0,512);
                        for (let i=0; i<16; i++) {
                            const row = Math.min(ROW, 7);
                            let found = 0;
                            for (let k=0; k<4; k++)
                                found |= table[16 * row + (input[4 * i + k] & 15)] << (8 * k);
                            found >>>= 0;
                            assert.equal(out[i], ORACLE, `row ${row}, column ${i}`);
                        }
                    }
                "#;
                let script = script.replace("ROW", scalar).replace("ORACLE", oracle);
                run_simd(&module, &script);
            }
        }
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
        assert_eq!(linked.args.get(linked.slots[0]), Some(7.));
        assert!(linked.args.values().unwrap().contains(&2.));
        assert!(linked.wasm().unwrap().starts_with(b"\0asm"));
        assert!(linked.wgsl().unwrap().contains("@fragment"));
        assert!(pixels(&k, [8, 2], &[Uniform::new(7.)]).is_err());
    }

    #[test]
    fn an_open_argument_is_listed_and_set_before_the_block_is_read() {
        static POSE: crate::ir::arena::Parameter = crate::ir::arena::Parameter {
            of: "hero",
            name: "pose",
            admits: crate::ir::arena::Admits::Finite,
            stage: crate::ir::arena::BindingStage::Frame,
        };
        let pose = Uniform::open(&POSE);
        let k = Kernel::x().add(&pose.kernel()).trunc_to_int().into_kernel();
        assert!(pixels(&k, [8, 2], &[]).is_err());
        let mut linked = pixels(&k, [8, 2], &[pose]).unwrap();
        assert!(linked.args.values().is_err());
        assert!(linked.args.set(linked.slots[0], f32::NAN).is_err());
        linked.args.set(linked.slots[0], 0.).unwrap();
        assert_eq!(linked.args.values(), Ok(&[0.][..]));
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

    fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
        haystack.windows(needle.len()).any(|w| w == needle)
    }

    #[test]
    fn baseline_upgrades_emit_lane_loads_lane_stores_and_all_true_false_guards() {
        use crate::ir::{
            OpKind,
            arena::{BufferDecl, BufferIdentity},
        };
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_const(0.);
        let table = a.declare_buffer(BufferDecl {
            id: BufferIdentity::mint(),
            width: 16,
            height: 1,
        });
        let two = a.push_const(2.);
        let idx = a.push_binary(OpKind::Mul, x, two);
        let gather = a.push_gather(table, idx, y);
        let four = a.push_const(4.);
        let cond = a.push_binary(OpKind::Lt, x, four);
        // Put the gather exclusively in the false arm so `open_arm(_, _, IfArm::False)`
        // runs, and use partial width 7 so `store()` emits a 3-lane tail.
        let root = a.push_ternary(OpKind::If, cond, y, gather);
        let module = executable(&a, root, LatticeShape::new([7, 1])).unwrap();

        const V128_LOAD32_LANE: [u8; 2] = [0xFD, 0x56];
        const I32X4_REPLACE_LANE: [u8; 2] = [0xFD, 0x1C];
        const V128_STORE32_LANE: [u8; 2] = [0xFD, 0x5A];
        const I32X4_ALL_TRUE_EQZ: [u8; 4] = [0xFD, 0xA3, 0x01, 0x45];
        const V128_NOT: [u8; 2] = [0xFD, 0x4D];

        assert!(contains_bytes(&module, &V128_LOAD32_LANE));
        assert!(!contains_bytes(&module, &I32X4_REPLACE_LANE));
        assert!(contains_bytes(&module, &V128_STORE32_LANE));
        assert!(contains_bytes(&module, &I32X4_ALL_TRUE_EQZ));
        assert!(!contains_bytes(&module, &V128_NOT));
    }

    fn relaxed_feature_arena() -> (ExprArena, ExprId) {
        use crate::ir::{
            OpKind,
            arena::{BufferDecl, BufferIdentity},
        };
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_const(0.);
        let [ta, tb, tc] = [(); 3].map(|_| {
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 16,
                height: 1,
            });
            a.push_gather(buf, x, y)
        });
        let madd = a.push_ternary(OpKind::MulAdd, ta, tb, tc);
        let lo = a.push_binary(OpKind::Min, madd, ta);
        let hi = a.push_binary(OpKind::Max, lo, tb);
        let cond = a.push_binary(OpKind::Lt, ta, tb);
        let chosen = a.push_ternary(OpKind::If, cond, hi, tc);
        let root = a.push_unary(OpKind::TruncToInt, chosen);
        (a, root)
    }

    #[test]
    fn relaxed_profile_emits_relaxed_opcodes_and_baseline_emits_none() {
        let (a, root) = relaxed_feature_arena();
        let shape = LatticeShape::new([7, 1]);
        let baseline = SimdProfile::Baseline.executable(&a, root, shape).unwrap();
        let relaxed = SimdProfile::Relaxed.executable(&a, root, shape).unwrap();

        const RELAXED_TRUNC_S: [u8; 3] = [0xFD, 0x81, 0x02];
        const RELAXED_MADD: [u8; 3] = [0xFD, 0x85, 0x02];
        const RELAXED_LANESELECT: [u8; 3] = [0xFD, 0x8B, 0x02];
        const RELAXED_MIN: [u8; 3] = [0xFD, 0x8D, 0x02];
        const RELAXED_MAX: [u8; 3] = [0xFD, 0x8E, 0x02];

        const BASELINE_TRUNC_S: [u8; 3] = [0xFD, 0xF8, 0x01];
        const BASELINE_BITSELECT: [u8; 2] = [0xFD, 0x52];
        const BASELINE_MIN: [u8; 3] = [0xFD, 0xE8, 0x01];
        const BASELINE_MAX: [u8; 3] = [0xFD, 0xE9, 0x01];

        for (name, enc) in [
            ("i32x4.relaxed_trunc_f32x4_s", &RELAXED_TRUNC_S[..]),
            ("f32x4.relaxed_madd", &RELAXED_MADD),
            ("i32x4.relaxed_laneselect", &RELAXED_LANESELECT),
            ("f32x4.relaxed_min", &RELAXED_MIN),
            ("f32x4.relaxed_max", &RELAXED_MAX),
        ] {
            assert!(
                contains_bytes(&relaxed, enc),
                "relaxed module missing {name}"
            );
            assert!(
                !contains_bytes(&baseline, enc),
                "baseline module unexpectedly emitted {name}"
            );
        }
        for (name, enc) in [
            ("i32x4.trunc_sat_f32x4_s", &BASELINE_TRUNC_S[..]),
            ("v128.bitselect", &BASELINE_BITSELECT),
            ("f32x4.min", &BASELINE_MIN),
            ("f32x4.max", &BASELINE_MAX),
        ] {
            assert!(
                contains_bytes(&baseline, enc),
                "baseline module missing {name}"
            );
        }
    }

    #[test]
    fn pixels_wasm_follows_compiled_profile_and_wasm_for_overrides() {
        let u = Uniform::new(3.0);
        let k = Kernel::x()
            .mul(&Kernel::y())
            .add(&u.kernel())
            .min(&Kernel::constant(100.0))
            .max(&Kernel::constant(0.0))
            .trunc_to_int()
            .into_kernel();
        const RELAXED_MADD: [u8; 3] = [0xFD, 0x85, 0x02];
        const RELAXED_MIN: [u8; 3] = [0xFD, 0x8D, 0x02];
        const RELAXED_MAX: [u8; 3] = [0xFD, 0x8E, 0x02];
        const RELAXED_TRUNC_S: [u8; 3] = [0xFD, 0x81, 0x02];

        let base_linked = pixels(&k, [7, 2], &[u]).unwrap();
        let base_default = base_linked.wasm().unwrap();
        let base_as_relaxed = base_linked.wasm_for(SimdProfile::Relaxed).unwrap();
        assert!(!contains_bytes(&base_default, &RELAXED_MIN));
        assert!(!contains_bytes(&base_default, &RELAXED_MAX));
        assert!(!contains_bytes(&base_default, &RELAXED_TRUNC_S));
        assert!(contains_bytes(&base_as_relaxed, &RELAXED_MIN));
        assert!(contains_bytes(&base_as_relaxed, &RELAXED_MAX));
        assert!(contains_bytes(&base_as_relaxed, &RELAXED_TRUNC_S));

        // Optimizing under `SimdProfile::Relaxed` prices `MulAdd` as a single
        // instruction, so `x * y + u` fuses into `f32x4.relaxed_madd`.
        let relaxed_linked = SimdProfile::Relaxed.pixels(&k, [7, 2], &[u]).unwrap();
        let relaxed_default = relaxed_linked.wasm().unwrap();
        assert_eq!(base_linked.wgsl().unwrap(), relaxed_linked.wgsl().unwrap());
        assert_eq!(base_as_relaxed, relaxed_default);
        let relaxed_as_base = relaxed_linked.wasm_for(SimdProfile::Baseline).unwrap();
        assert!(contains_bytes(&relaxed_default, &RELAXED_MADD));
        assert!(contains_bytes(&relaxed_default, &RELAXED_MIN));
        assert!(contains_bytes(&relaxed_default, &RELAXED_MAX));
        assert!(contains_bytes(&relaxed_default, &RELAXED_TRUNC_S));
        assert!(!contains_bytes(&relaxed_as_base, &RELAXED_MADD));
        assert!(!contains_bytes(&relaxed_as_base, &RELAXED_MIN));
    }

    #[test]
    fn host_profile_defaults_to_baseline_on_native_and_probe_flag_switches_emission() {
        assert_eq!(host_profile(), SimdProfile::Baseline);
        let (a, root) = relaxed_feature_arena();
        let shape = LatticeShape::new([7, 1]);
        const RELAXED_MADD: [u8; 3] = [0xFD, 0x85, 0x02];
        let from_zero = SimdProfile::from_probe_flag(0)
            .executable(&a, root, shape)
            .unwrap();
        let from_one = SimdProfile::from_probe_flag(1)
            .executable(&a, root, shape)
            .unwrap();
        assert!(!contains_bytes(&from_zero, &RELAXED_MADD));
        assert!(contains_bytes(&from_one, &RELAXED_MADD));
    }

    #[test]
    fn non_canonical_word_mask_blend_keeps_bitselect_under_relaxed_profile() {
        use crate::ir::{
            OpKind,
            arena::{BufferDecl, BufferIdentity},
        };
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let zero = a.push_const(0.);
        let [ta, tb, tm] = [(); 3].map(|_| {
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 16,
                height: 1,
            });
            a.push_gather(buf, x, zero)
        });
        let mask_word = a.push_unary(OpKind::Bits, tm);
        let root = a.push_ternary(OpKind::If, mask_word, ta, tb);
        let relaxed = SimdProfile::Relaxed
            .executable(&a, root, LatticeShape::new([8, 1]))
            .unwrap();
        const RELAXED_LANESELECT: [u8; 3] = [0xFD, 0x8B, 0x02];
        const BASELINE_BITSELECT: [u8; 2] = [0xFD, 0x52];
        assert!(!contains_bytes(&relaxed, &RELAXED_LANESELECT));
        assert!(contains_bytes(&relaxed, &BASELINE_BITSELECT));
    }

    #[test]
    #[ignore = "requires Node.js with Wasm SIMD"]
    fn relaxed_and_baseline_profiles_match_oracle_for_fma_minmax_trunc_and_blend() {
        let (a, root) = relaxed_feature_arena();
        for profile in SimdProfile::ALL {
            let module = profile
                .executable(&a, root, LatticeShape::new([7, 2]))
                .unwrap();
            let script = r#"
                const assert = require("node:assert/strict");
                const memory = new WebAssembly.Memory({initial:1, maximum:1, shared:true});
                const code = new WebAssembly.Module(require("node:fs").readFileSync(0));
                const {collapse} = new WebAssembly.Instance(code,{env:{memory}}).exports;
                new Uint32Array(memory.buffer,8,3).set([64,128,192]);
                const ta = new Float32Array(memory.buffer,64,16);
                const tb = new Float32Array(memory.buffer,128,16);
                const tc = new Float32Array(memory.buffer,192,16);
                const out = new Int32Array(memory.buffer,512,14).fill(-999);
                const av = [2.0, -3.5, 1.25, 10.0, 0.5, -1.0, 4.0];
                const bv = [3.0,  2.0, -4.0,  0.5, 6.0, -2.5, 1.5];
                const cv = [10.0, 1.25, 20.0, -3.0, -2.5, 5.0, -8.0];
                for (let i=0; i<7; i++) { ta[i] = av[i]; tb[i] = bv[i]; tc[i] = cv[i]; }
                collapse(0,0,8,0,512);
                for (let row=0; row<2; row++) {
                    for (let i=0; i<7; i++) {
                        const a = Math.fround(ta[i]), b = Math.fround(tb[i]), c = Math.fround(tc[i]);
                        // Check non-symmetric a*b + c (distinct from a*c+b and b*c+a).
                        const madd = Math.fround(Math.fround(a * b) + c);
                        const lo = Math.min(madd, a);
                        const hi = Math.max(lo, b);
                        const chosen = a < b ? hi : c;
                        const want = Math.trunc(chosen) | 0;
                        assert.equal(out[row * 7 + i], want, `row=${row} col=${i}`);
                    }
                }
                for (let pad=14; pad<out.length; pad++) {
                    assert.equal(out[pad], -999, `tail clobbered at word ${pad}`);
                }
            "#;
            run_simd(&module, script);
        }
    }

    #[test]
    #[ignore = "requires Node.js with Wasm SIMD"]
    fn non_canonical_word_mask_blend_is_bit_exact_under_both_profiles() {
        use crate::ir::{
            OpKind,
            arena::{BufferDecl, BufferIdentity},
        };
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let zero = a.push_const(0.);
        let [ta, tb, tm] = [(); 3].map(|_| {
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 16,
                height: 1,
            });
            a.push_gather(buf, x, zero)
        });
        let mask_word = a.push_unary(OpKind::Bits, tm);
        let root = a.push_ternary(OpKind::If, mask_word, ta, tb);
        for profile in SimdProfile::ALL {
            let module = profile
                .executable(&a, root, LatticeShape::new([7, 1]))
                .unwrap();
            let script = r#"
                const assert = require("node:assert/strict");
                const memory = new WebAssembly.Memory({initial:1, maximum:1, shared:true});
                const code = new WebAssembly.Module(require("node:fs").readFileSync(0));
                const {collapse} = new WebAssembly.Instance(code,{env:{memory}}).exports;
                new Uint32Array(memory.buffer,8,3).set([64,128,192]);
                const ta = new Uint32Array(memory.buffer,64,16);
                const tb = new Uint32Array(memory.buffer,128,16);
                const tm = new Uint32Array(memory.buffer,192,16);
                const out = new Uint32Array(memory.buffer,512,8).fill(0xdeadbeef);
                const masks = [0x00ff00ff, 0x0f0f0f0f, 0x7fffffff, 0x80000000, 0x55555555, 0, 0xffffffff];
                for (let i=0; i<7; i++) {
                    ta[i] = (0x12345678 + i * 0x11111111) >>> 0;
                    tb[i] = (0x9abcdef0 - i * 0x01020304) >>> 0;
                    tm[i] = masks[i] >>> 0;
                }
                collapse(0,8,8,0,512);
                for (let i=0; i<7; i++) {
                    const want = ((ta[i] & tm[i]) | (tb[i] & ~tm[i])) >>> 0;
                    assert.equal(out[i], want, `lane ${i} mask=0x${tm[i].toString(16)}`);
                }
                assert.equal(out[7], 0xdeadbeef);
            "#;
            run_simd(&module, script);
        }
    }

    #[test]
    #[ignore = "requires Node.js with Wasm SIMD"]
    fn linear_stripe_abi_computes_exact_values_under_both_profiles() {
        let u = Uniform::new(1.5);
        // Exercises stripe loop, fold loop, MulAdd, Min/Max, false-arm guard,
        // TruncToInt, and partial-width tail stores (`V128Store32Lane`).
        let sum = Kernel::sum_over(8, |i| i.mul(&Kernel::x()).add(&u.kernel()));
        let guarded = Kernel::x()
            .lt(&Kernel::constant(3.0))
            .select(Kernel::constant(10.0), sum.min(&Kernel::constant(200.0)));
        let k = guarded
            .max(&Kernel::constant(0.0))
            .trunc_to_int()
            .into_kernel();
        for profile in SimdProfile::ALL {
            let linked = profile.pixels(&k, [7, 3], &[u]).unwrap();
            let module = linked.wasm().unwrap();
            let pages = linked.minimum_pages().unwrap();
            let script = format!(
                r#"
                const assert = require("node:assert/strict");
                const memory = new WebAssembly.Memory({{initial:{pages}, maximum:65536, shared:true}});
                const code = new WebAssembly.Module(require("node:fs").readFileSync(0));
                const {{collapse}} = new WebAssembly.Instance(code,{{env:{{memory}}}}).exports;
                const args = new Float32Array(memory.buffer, 64, 1);
                args[0] = 1.5;
                const out = new Int32Array(memory.buffer, 512, 24).fill(-1);
                collapse(1, 3, 0, 64, 512);
                for (let r = 0; r < 2; r++) {{
                    for (let col = 0; col < 7; col++) {{
                        const x = col + 0.5;
                        let s = 0;
                        for (let i = 0; i < 8; i++) s += i * x + 1.5;
                        const v = x < 3.0 ? 10.0 : Math.min(s, 200.0);
                        const want = Math.trunc(Math.max(v, 0.0)) | 0;
                        assert.equal(out[r * 7 + col], want, `row=${{r + 1}} col=${{col}}`);
                    }}
                }}
                assert.equal(out[14], -1);
                assert.throws(() => collapse(3, 3, 0, 64, 512), WebAssembly.RuntimeError);
                assert.throws(() => collapse(0, 4, 0, 64, 512), WebAssembly.RuntimeError);
            "#
            );
            run_simd(&module, &script);
        }
    }

    #[test]
    fn neg_mul_add_emits_relaxed_nmadd_or_baseline_mul_sub() {
        use crate::ir::OpKind;

        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let c = a.push_const(10.0);
        let root = a.push_ternary(OpKind::NegMulAdd, x, y, c);

        let baseline = SimdProfile::Baseline
            .executable(&a, root, LatticeShape::new([4, 1]))
            .expect("baseline wasm");
        let relaxed = SimdProfile::Relaxed
            .executable(&a, root, LatticeShape::new([4, 1]))
            .expect("relaxed wasm");

        // `f32x4.relaxed_nmadd` is SIMD opcode `0x106` -> `0xFD 0x86 0x02` in LEB128.
        let nmadd = [0xFD, 0x86, 0x02];
        assert!(
            !baseline.windows(nmadd.len()).any(|w| w == nmadd),
            "baseline Wasm must not emit relaxed_nmadd"
        );
        assert!(
            relaxed.windows(nmadd.len()).any(|w| w == nmadd),
            "relaxed Wasm must emit f32x4.relaxed_nmadd"
        );
    }

    /// Wasm has no instruction for an absolute difference or a comparison of
    /// magnitudes: each is its meaning, `f32x4.sub` then `f32x4.abs`, and two
    /// `f32x4.abs` then the relation. Both profiles price them as those steps.
    #[test]
    fn the_absolute_fusions_emit_their_meaning_and_are_priced_as_it() {
        use crate::ir::OpKind;

        // SIMD opcodes after the `0xFD` prefix, as LEB128.
        const F32X4_ABS: [u8; 3] = [0xFD, 0xE0, 0x01];
        const F32X4_SUB: [u8; 3] = [0xFD, 0xE5, 0x01];
        let count =
            |module: &[u8], op: &[u8]| module.windows(op.len()).filter(|w| w == &op).count();
        let relations = [
            (OpKind::AbsLt, [0xFD, 0x43]),
            (OpKind::AbsGt, [0xFD, 0x44]),
            (OpKind::AbsLe, [0xFD, 0x45]),
            (OpKind::AbsGe, [0xFD, 0x46]),
        ];
        for profile in SimdProfile::ALL {
            let mut a = ExprArena::new();
            let x = a.push_var(0);
            let y = a.push_var(1);
            let root = a.push_binary(OpKind::AbsDiff, x, y);
            let module = profile
                .executable(&a, root, LatticeShape::new([4, 1]))
                .expect("wasm");
            assert!(count(&module, &F32X4_SUB) >= 1 && count(&module, &F32X4_ABS) >= 1);

            for (op, relation) in relations {
                let mut a = ExprArena::new();
                let x = a.push_var(0);
                let y = a.push_var(1);
                let mask = a.push_binary(op, x, y);
                let [seven, nine] = [7.0, 9.0].map(|v| a.push_const(v));
                let root = a.push_ternary(OpKind::If, mask, seven, nine);
                let module = profile
                    .executable(&a, root, LatticeShape::new([4, 1]))
                    .expect("wasm");
                assert!(count(&module, &F32X4_ABS) >= 2, "{op:?}: two magnitudes");
                assert!(count(&module, &relation) >= 1, "{op:?}: its relation");
            }

            let costs = profile.cost_vector();
            for op in [
                OpKind::AbsDiff,
                OpKind::AbsLt,
                OpKind::AbsLe,
                OpKind::AbsGt,
                OpKind::AbsGe,
            ] {
                assert_eq!(
                    costs.op_cost(op),
                    costs.with_meaning_price(op).op_cost(op),
                    "{profile:?}: {op:?} has no instruction"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires Node.js with Wasm SIMD"]
    fn the_absolute_fusions_match_their_meaning_under_both_wasm_profiles() {
        use crate::ir::OpKind;

        // `|x - y|` where `|x| >= |y|`, else -1: x = -2.5 + col, y = 1.5 - row.
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let mask = a.push_binary(OpKind::AbsGe, x, y);
        let distance = a.push_binary(OpKind::AbsDiff, x, y);
        let otherwise = a.push_const(-1.0);
        let root = a.push_ternary(OpKind::If, mask, distance, otherwise);
        let (a, root) = shift_arena(&a, root);

        for profile in SimdProfile::ALL {
            let module = profile
                .executable(&a, root, LatticeShape::new([4, 2]))
                .expect("wasm");
            let script = r#"
                const assert = require("node:assert/strict");
                const memory = new WebAssembly.Memory({initial:1, maximum:1, shared:true});
                const code = new WebAssembly.Module(require("node:fs").readFileSync(0));
                const {collapse} = new WebAssembly.Instance(code,{env:{memory}}).exports;
                new Float32Array(memory.buffer, 0, 2).set([-2.5, -1.5]);
                const out = new Float32Array(memory.buffer, 512, 8);
                collapse(0, 4, 8, 0, 512);
                for (let r = 0; r < 2; r++) {
                    for (let col = 0; col < 4; col++) {
                        const x = -2.5 + col;
                        const y = -1.5 + r;
                        const want = Math.abs(x) >= Math.abs(y) ? Math.abs(x - y) : -1.0;
                        assert.equal(out[r * 4 + col], want, `r=${r} col=${col}`);
                    }
                }
            "#;
            run_simd(&module, script);
        }
    }

    #[test]
    #[ignore = "requires Node.js with Wasm SIMD"]
    fn neg_mul_add_matches_oracle_under_both_wasm_profiles() {
        use crate::ir::OpKind;

        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let y = a.push_var(1);
        let c = a.push_const(100.0);
        let root = a.push_ternary(OpKind::NegMulAdd, x, y, c);
        let (a, root) = shift_arena(&a, root);

        for profile in SimdProfile::ALL {
            let module = profile
                .executable(&a, root, LatticeShape::new([4, 2]))
                .expect("wasm");
            let script = r#"
                const assert = require("node:assert/strict");
                const memory = new WebAssembly.Memory({initial:1, maximum:1, shared:true});
                const code = new WebAssembly.Module(require("node:fs").readFileSync(0));
                const {collapse} = new WebAssembly.Instance(code,{env:{memory}}).exports;
                new Float32Array(memory.buffer, 0, 2).set([1.5, 2.5]);
                const out = new Float32Array(memory.buffer, 512, 8);
                collapse(0, 4, 8, 0, 512);
                for (let r = 0; r < 2; r++) {
                    for (let col = 0; col < 4; col++) {
                        const x = 1.5 + col;
                        const y = 2.5 + r;
                        assert.equal(out[r * 4 + col], 100.0 - x * y);
                    }
                }
            "#;
            run_simd(&module, script);
        }
    }

    #[test]
    #[ignore = "requires Node.js with Wasm SIMD"]
    fn wasm_atan2_exact_div_matches_math_atan2_under_both_profiles() {
        use crate::ir::{
            OpKind,
            arena::{BufferDecl, BufferIdentity},
        };
        let mut a = ExprArena::new();
        let x = a.push_var(0);
        let zero = a.push_const(0.0);
        let [ty, tx] = [(); 2].map(|_| {
            let buf = a.declare_buffer(BufferDecl {
                id: BufferIdentity::mint(),
                width: 8,
                height: 1,
            });
            a.push_gather(buf, x, zero)
        });
        let root = a.push_binary(OpKind::Atan2, ty, tx);
        for profile in SimdProfile::ALL {
            let module = profile
                .executable(&a, root, LatticeShape::new([8, 1]))
                .unwrap();
            let script = r#"
                const assert = require("node:assert/strict");
                const memory = new WebAssembly.Memory({initial:1, maximum:1, shared:true});
                const code = new WebAssembly.Module(require("node:fs").readFileSync(0));
                const {collapse} = new WebAssembly.Instance(code,{env:{memory}}).exports;
                new Uint32Array(memory.buffer,8,2).set([64,128]);
                const ys = new Float32Array(memory.buffer,64,8);
                const xs = new Float32Array(memory.buffer,128,8);
                const out = new Float32Array(memory.buffer,512,8);
                const pairs = [[1,1],[1,-1],[-1,-1],[-1,1],[0,1],[0,-1],[1,0],[-1,0]];
                for (let i=0; i<8; i++) { ys[i] = pairs[i][0]; xs[i] = pairs[i][1]; }
                collapse(0,8,8,0,512);
                for (let i=0; i<8; i++) {
                    const want = Math.atan2(ys[i], xs[i]);
                    assert.ok(Math.abs(out[i] - want) < 2e-4, `pair ${i}: got ${out[i]}, want ${want}`);
                }
            "#;
            run_simd(&module, script);
        }
    }
}
