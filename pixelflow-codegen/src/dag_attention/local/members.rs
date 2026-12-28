//! A checkpoint fixes the incidence matrix and its ordered questions.
//! Graphs supply columns. Each output word packs independent decisions;
//! bit i of WX is the parity of precisely the tests in gate i.
use super::{Edits, Gate, Key};
use crate::{
    emit::{CallContext, CompiledKernel},
    jit_cache::FrameImages,
};
use pixelflow_ir::{
    arena::{BufferDecl, BufferIdentity},
    contraction::{Contraction, Gf2},
};
use pixelflow_search::{
    contraction::{
        Weights,
        rows::updates::{Delta, Inputs, Prices, Traversal},
    },
    egraph::decision::focus::MemberProbe,
};
use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock},
};

const WORD: usize = u32::BITS as usize;
const TILE: usize = WORD;

struct Entry {
    kernel: Arc<CompiledKernel>,
    left_first: bool,
}

pub(super) struct Program {
    gates: Vec<(Gate, Edits)>,
    keys: Vec<Key>,
    weights: Vec<u32>,
    active: usize,
    entry: OnceLock<Entry>,
}
impl Program {
    pub(super) fn new(gates: Vec<(Gate, Edits)>) -> Self {
        let mut indices = BTreeMap::new();
        for (g, _) in &gates {
            for key in &g.keys {
                let next = indices.len();
                indices.entry(key.clone()).or_insert(next);
            }
        }
        let columns = indices.len() + 1;
        let mut weights = vec![0; columns * gates.len().div_ceil(WORD)];
        let mut active = 0;
        for (i, (gate, _)) in gates.iter().enumerate() {
            let row = i / WORD * columns;
            let bit = 1u32 << (i % WORD);
            if gate.bias {
                weights[row] |= bit;
            }
            for key in &gate.keys {
                weights[row + 1 + indices[key]] ^= bit;
            }
            active += gate.keys.len();
        }
        let mut ordered: Vec<_> = indices.into_iter().collect();
        ordered.sort_unstable_by_key(|(_, slot)| *slot);
        Self {
            gates,
            keys: ordered.into_iter().map(|(k, _)| k).collect(),
            weights,
            active,
            entry: OnceLock::new(),
        }
    }

    // Stage zero uses the ordinary target without this head. It is never
    // asked to run the program that it is in the middle of compiling.
    fn compile(&self) -> Entry {
        let decl = |w: usize, h: usize| BufferDecl {
            id: BufferIdentity::mint(),
            width: w.try_into().expect("head width"),
            height: h.try_into().expect("head height"),
        };
        let n = self.keys.len() + 1;
        let left = decl(n, self.gates.len().div_ceil(WORD));
        let right = decl(TILE, n);
        let product =
            Contraction::<Gf2>::word_planes(left, right).expect("invalid local attention product");
        let prior = crate::platform_search_model();
        let width =
            u32::try_from(crate::jit_vector_bytes() / size_of::<u32>()).expect("host width");
        let selected = Weights::for_target(&prior.costs).select(
            &product,
            &prior.costs,
            width.try_into().expect("zero host width"),
        );
        let link = FrameImages::new(Some(prior))
            .rows(&selected.kernel, product.shape())
            .expect("compile local attention");
        assert!(
            link.uniforms.is_empty(),
            "unexpected uniform in decision kernel"
        );
        assert!(
            link.buffers == [left, right] || link.buffers == [right, left],
            "unexpected attention ABI"
        );
        if std::env::var_os("PF_PATH_AUDIT").is_some() {
            eprintln!(
                "MEMBER_COMPILE {} {} {} {:?} {}",
                self.gates.len(),
                n,
                TILE,
                selected.group,
                link.kernel.as_bytes().len()
            );
        }
        Entry {
            kernel: link.kernel,
            left_first: link.buffers[0] == left,
        }
    }

    fn sparse(&self, n: usize, probe: &MemberProbe<'_>) -> Vec<Edits> {
        (0..n)
            .map(|i| {
                let mut result = Vec::new();
                for (gate, edits) in &self.gates {
                    if gate.selects(&|key| probe(i, key)) {
                        result.extend_from_slice(edits)
                    }
                }
                result
            })
            .collect()
    }

    pub(super) fn project(&self, n: usize, probe: &MemberProbe<'_>) -> Vec<Edits> {
        if self.keys.is_empty() {
            let mut result = Vec::new();
            for (gate, edits) in &self.gates {
                if gate.bias {
                    result.extend_from_slice(edits)
                }
            }
            return vec![result; n];
        }
        let rows = self.gates.len().div_ceil(WORD);
        let stride = self.keys.len() + 1;
        let padded = n.div_ceil(TILE) * TILE;
        let work = Inputs {
            fixed: 1,
            lanes: padded as u128 * self.weights.len() as u128,
            active: self.active as u128 * n as u128,
            output: rows as u128 * n as u128,
            ..Default::default()
        };
        let bytes = TILE * (rows + stride) * size_of::<u32>();
        let fits = self.weights.len().max(stride * TILE).max(rows * TILE) <= 1 << 24;
        let plan = Prices::DEFAULT.select(work, fits.then_some(bytes), Delta::Unavailable);
        if std::env::var_os("PF_PATH_AUDIT").is_some() {
            eprintln!("MEMBER_RUN {plan:?} {n} {}", self.keys.len());
        }
        match plan {
            Traversal::Sparse => self.sparse(n, probe),
            Traversal::Dense => self.dense(n, probe),
            Traversal::Incremental => unreachable!("first projection has no predecessor"),
        }
    }

    fn dense(&self, n: usize, probe: &MemberProbe<'_>) -> Vec<Edits> {
        let entry = self.entry.get_or_init(|| self.compile());
        let mut result = vec![Vec::new(); n];
        let mut input = vec![0u32; (self.keys.len() + 1) * TILE];
        input[..TILE].fill(u32::MAX);
        let mut out = vec![0u32; self.gates.len().div_ceil(WORD) * TILE];
        let origin = [0.5f32; 2];
        for (batch, chunk) in result.chunks_mut(TILE).enumerate() {
            let (rows, tail) = input[TILE..].as_chunks_mut::<TILE>();
            assert!(
                tail.is_empty() && rows.len() == self.keys.len(),
                "invalid member input shape"
            );
            for (row, key) in rows.iter_mut().zip(&self.keys) {
                for (i, v) in row[..chunk.len()].iter_mut().enumerate() {
                    *v = if probe(batch * TILE + i, &key.path) == Some(key.token) {
                        u32::MAX
                    } else {
                        0
                    };
                }
            }
            let mut tables = [self.weights.as_ptr().cast(), input.as_ptr().cast()];
            if !entry.left_first {
                tables.swap(0, 1)
            }
            // SAFETY: both tables match the compiled declarations including
            // the initialized padding. No uniforms. The whole output tile is
            // allocated, and each column has independent reduction state.
            unsafe {
                entry.kernel.call_tables(
                    CallContext {
                        tables: tables.as_ptr(),
                        uniforms: origin.as_ptr(),
                        origin: origin.as_ptr(),
                    },
                    out.as_mut_ptr().cast(),
                    TILE,
                );
            }
            for (i, local) in chunk.iter_mut().enumerate() {
                for (j, (_, edits)) in self.gates.iter().enumerate() {
                    if out[(j / WORD) * TILE + i] >> (j % WORD) & 1 != 0 {
                        local.extend_from_slice(edits)
                    }
                }
            }
        }
        result
    }
}

#[test]
fn one_compiled_head_serves_different_graphs_and_partial_tiles() {
    let gates = (0..35u32)
        .map(|i| {
            let keys = vec![
                Key {
                    path: vec![0],
                    token: (i % 3).into(),
                },
                Key {
                    path: vec![1],
                    token: 5,
                },
                Key {
                    path: vec![],
                    token: 0,
                },
            ];
            let gate = Gate {
                scope: "extract".into(),
                row: "costs.extraction.member".into(),
                bias: i % 2 != 0,
                keys,
            };
            (gate, vec![(("costs.extraction.member", "work"), i)])
        })
        .collect();
    let p = Program::new(gates);
    for (seed, n) in [(0, 65), (1, 3), (5, 128), (3, 38)] {
        let probe = |i: usize, path: &[u16]| {
            let x = (i + seed) as u64;
            match path {
                [] => Some(x % 2),
                [0] => Some(x % 3),
                [1] if x.is_multiple_of(5) => Some(5),
                _ => None,
            }
        };
        assert_eq!(p.dense(n, &probe), p.sparse(n, &probe));
        assert_eq!(p.project(n, &probe), p.sparse(n, &probe));
    }
}
