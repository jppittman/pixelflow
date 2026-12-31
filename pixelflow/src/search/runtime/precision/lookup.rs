//! Optional CPU capture implementations of precision obligations.
//! One recipe can feed distinct arguments. Allocate only after the whole
//! consumer wins, with ordinary immutable captures and no new runtime ABI.
use super::*;
use crate::ir::{Lit, OpKind as O, arena::BufferIdentity};
use crate::search::representation::transfer::{self, ADDRESS, FRAC, Strategy, Table};

#[derive(Default)]
pub(super) struct Bank {
    tables: BTreeMap<Table, BufferDecl>,
    derivatives: transfer::Derivatives,
}

impl Bank {
    pub(super) fn extend(&mut self, a: &mut ExprArena, root: ExprId) -> ExprId {
        passes::rebuild_arena_from(a, root, |a, id, data, kids| {
            let ExprData::Precision(p) = data else {
                return None;
            };
            let Some(options) = self.derivatives.addressed(a, kids[0], p) else {
                if std::env::var_os("PF_PATH_AUDIT").is_some() {
                    eprintln!("TRANSFER_DECLINED source={id:?} no bounded smooth univariate proof");
                }
                return None;
            };
            if options.is_empty() {
                if std::env::var_os("PF_PATH_AUDIT").is_some() {
                    eprintln!(
                        "TRANSFER_DECLINED source={id:?} no table fits the bound and word range"
                    );
                }
                return None;
            }
            let mut proof = (**p).clone();
            let mut alternatives = kids.to_vec();
            for (arg, table, cert) in options {
                let decl = *self
                    .tables
                    .entry(table.clone())
                    .or_insert_with(|| BufferDecl {
                        id: BufferIdentity::mint(),
                        width: if table.packed { 4 } else { table.len() },
                        height: if table.packed {
                            table.intervals.div_ceil(7)
                        } else {
                            1
                        },
                    });
                let read = table.read_at(a, arg, |a, t| table.reader(a, t, decl));
                proof.alternatives.push(cert);
                alternatives.push(read);
                if std::env::var_os("PF_PATH_AUDIT").is_some() {
                    eprintln!(
                        "TRANSFER_OFFER {:?} entries={} error={}/{} packed={} roots={} map={}",
                        table.strategy,
                        table.len(),
                        cert.error.0,
                        cert.error.1,
                        table.packed,
                        table.roots(),
                        table.coordinate()
                    );
                }
            }
            Some(a.push_precision(proof.into(), &alternatives))
        })
    }

    pub(super) fn bind(&self, mut k: Kernel) -> Kernel {
        for (table, decl) in &self.tables {
            if k.buffers().contains(decl) {
                if std::env::var_os("PF_PATH_AUDIT").is_some() {
                    eprintln!(
                        "TRANSFER_CAPTURE {:?} entries={} bytes={} packed={} roots={} map={}",
                        table.strategy,
                        table.len(),
                        decl.width * decl.height * 4,
                        table.packed,
                        table.roots(),
                        table.coordinate()
                    );
                }
                k = k.with_buffer_data(decl.id, table.data(decl, &self.derivatives).into());
            }
        }
        k
    }

    pub(super) fn declarations(&self) -> std::collections::BTreeSet<BufferDecl> {
        self.tables.values().copied().collect()
    }

    pub(super) fn audit(&self, k: &Kernel, trial: usize, rank: u128) {
        if self.tables.is_empty() || std::env::var_os("PF_PATH_AUDIT").is_none() {
            return;
        }
        let picked: Vec<_> = self
            .tables
            .iter()
            .filter_map(|(t, d)| {
                k.buffers().contains(d).then_some((
                    t.strategy,
                    t.len(),
                    t.packed,
                    t.roots(),
                    t.coordinate(),
                ))
            })
            .collect();
        eprintln!("TRANSFER_TRIAL {trial} rank={rank} tables={picked:?}");
    }
}

impl Table {
    // Eight signed halfwords fit one lookup row. Rows overlap by
    // one endpoint. Rotate each so global index j maps to j modulo
    // eight even when a neighboring pair straddles the register end.
    fn data(&self, decl: &BufferDecl, derivatives: &transfer::Derivatives) -> Vec<f32> {
        let values = self.samples(derivatives);
        if !self.packed {
            return values;
        }
        let mut words = vec![0u32; (decl.width * decl.height) as usize];
        let (rows, rest) = words.as_chunks_mut::<4>();
        assert!(rest.is_empty(), "partial packed transfer row");
        assert_eq!(rows.len(), self.intervals.div_ceil(7) as usize);
        for (row, dst) in rows.iter_mut().enumerate() {
            let start = 7 * row;
            for j in start..(start + 8).min(values.len()) {
                let code = values[j] as i32;
                let bits =
                    i16::try_from(code).expect("packed transfer exceeds signed halfword") as u16;
                dst[(j % 8) / 2] |= u32::from(bits) << (16 * (j % 2));
            }
        }
        words.into_iter().map(f32::from_bits).collect()
    }

    fn endpoints(&self, a: &mut ExprArena, buffer: ExprId, i: ExprId) -> (ExprId, ExprId) {
        assert!(self.packed && self.intervals <= transfer::PACKED_MAX);
        // Four selectors per lane [2i,2i+1,2i+2,2i+3]. At most
        // 255, so the affine broadcast carries across no byte.
        let broadcast = a.push_lit(Lit::Int(0x02020202));
        let base = a.push_binary(O::IMul, i, broadcast);
        let offsets = a.push_lit(Lit::Int(0x03020100));
        let index = a.push_binary(O::IAdd, base, offsets);
        let lookup = |a: &mut ExprArena, row: u32| {
            let r = a.push_const(row as f32);
            a.push_ternary(O::Lookup, buffer, r, index)
        };
        let mut pair = lookup(a, 0);
        for row in 1..self.intervals.div_ceil(7) {
            let next = lookup(a, row);
            let cut = a.push_lit(Lit::Int(7 * row as i32));
            let dist = a.push_binary(O::ISub, i, cut);
            let sign = a.push_const(31.);
            let mask = a.push_binary(O::Sar, dist, sign);
            let diff = a.push_binary(O::BitXor, pair, next);
            let keep = a.push_binary(O::BitAnd, mask, diff);
            pair = a.push_binary(O::BitXor, next, keep);
        }
        let shift = a.push_const(16.);
        let low = a.push_binary(O::Shl, pair, shift);
        (
            a.push_binary(O::Sar, low, shift),
            a.push_binary(O::Sar, pair, shift),
        )
    }
    fn reader(&self, a: &mut ExprArena, clamp: ExprId, decl: BufferDecl) -> ExprId {
        let input_scale = a.push_const((1u32 << ADDRESS) as f32);
        let x = a.push_binary(O::Mul, clamp, input_scale);
        let x = a.push_unary(O::TruncToInt, x);
        let count = a.push_lit(Lit::Int(self.intervals as i32));
        let scaled = a.push_binary(O::IMul, x, count);
        let bits = a.push_const(ADDRESS as f32);
        let i = a.push_binary(O::Shr, scaled, bits);
        let zero = a.push_const(0.);
        let buffer = a.declare_buffer(decl);
        let value = match self.strategy {
            Strategy::Nearest => {
                // A gather clamps the right endpoint to the final midpoint.
                let x = a.push_unary(O::IntToFloat, i);
                a.push_gather(buffer, x, zero)
            }
            Strategy::Linear => {
                // At t=1 use the right endpoint of the last interval.
                let last = a.push_lit(Lit::Int(self.intervals as i32 - 1));
                let i = a.push_binary(O::IMin, i, last);
                let start = a.push_binary(O::Shl, i, bits);
                let w = a.push_binary(O::ISub, scaled, start);
                let (lo, hi) = if self.packed {
                    let word = a.push_buffer(buffer);
                    self.endpoints(a, word, i)
                } else {
                    let x = a.push_unary(O::IntToFloat, i);
                    let lo = a.push_gather(buffer, x, zero);
                    let one = a.push_const(1.);
                    let next = a.push_binary(O::Add, x, one);
                    let hi = a.push_gather(buffer, next, zero);
                    let lo = a.push_unary(O::TruncToInt, lo);
                    let hi = a.push_unary(O::TruncToInt, hi);
                    (lo, hi)
                };
                let delta = a.push_binary(O::ISub, hi, lo);
                let product = a.push_binary(O::IMul, delta, w);
                let half = a.push_lit(Lit::Int(1 << (ADDRESS - 1)));
                let rounded = a.push_binary(O::IAdd, product, half);
                let inc = a.push_binary(O::Sar, rounded, bits);
                let code = a.push_binary(O::IAdd, lo, inc);
                a.push_unary(O::IntToFloat, code)
            }
        };
        let unit = a.push_const(1. / (1u32 << FRAC) as f32);
        a.push_binary(O::Mul, value, unit)
    }
}
