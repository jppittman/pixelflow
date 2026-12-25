//! Optional CPU capture implementations of precision obligations.
//! One recipe can feed distinct arguments. Allocate only after the whole
//! consumer wins, with ordinary immutable captures and no new runtime ABI.
use super::*;
use crate::representation::transfer::{self, ADDRESS, FRAC, Strategy, Table};
use pixelflow_ir::{Lit, OpKind as O, arena::BufferIdentity};

#[derive(Default)]
pub(super) struct Bank {
    tables: BTreeMap<Table, BufferDecl>,
}

impl Bank {
    pub(super) fn extend(&mut self, a: &mut ExprArena, root: ExprId) -> ExprId {
        // A derivative needs the mathematical expression before sampling.
        let mut continuous = a.dag().side_table(false);
        for n in a.dag().iter().rev() {
            if continuous[n] || matches!(*n, ExprData::Op(O::Dwrt)) {
                for child in n.children() {
                    continuous[child] = true;
                }
            }
        }
        passes::rebuild_arena_from(a, root, |a, id, data, kids| {
            let ExprData::Precision(p) = data else {
                return None;
            };
            if continuous[a.at(id)] {
                return None;
            }
            let (arg, options) = transfer::offers(a, kids[0], p)?;
            if options.is_empty() {
                return None;
            }
            let mut proof = (**p).clone();
            let mut alternatives = kids.to_vec();
            for (table, cert) in options {
                let decl = *self.tables.entry(table).or_insert_with(|| BufferDecl {
                    id: BufferIdentity::mint(),
                    width: table.len(),
                    height: 1,
                });
                let read = table.reader(a, arg, decl);
                proof.alternatives.push(cert);
                alternatives.push(read);
                if std::env::var_os("PF_PATH_AUDIT").is_some() {
                    eprintln!(
                        "TRANSFER_OFFER {:?} entries={} error={}/{}",
                        table.strategy,
                        table.len(),
                        cert.error.0,
                        cert.error.1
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
                        "TRANSFER_CAPTURE {:?} entries={} bytes={}",
                        table.strategy,
                        table.len(),
                        table.len() * 4
                    );
                }
                k = k.with_buffer_data(decl.id, table.samples().into());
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
            .filter_map(|(t, d)| k.buffers().contains(d).then_some((t.strategy, t.len())))
            .collect();
        eprintln!("TRANSFER_TRIAL {trial} rank={rank} tables={picked:?}");
    }
}

impl Table {
    fn reader(self, a: &mut ExprArena, clamp: ExprId, decl: BufferDecl) -> ExprId {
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
                let x = a.push_unary(O::IntToFloat, i);
                let lo = a.push_gather(buffer, x, zero);
                let one = a.push_const(1.);
                let next = a.push_binary(O::Add, x, one);
                let hi = a.push_gather(buffer, next, zero);
                let lo = a.push_unary(O::TruncToInt, lo);
                let hi = a.push_unary(O::TruncToInt, hi);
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
