//! Up to 32 ordered, legal actions per word. The two-bit query is the
//! number of moves left in the studied prefix, not the full search budget.
use super::*;
use pixelflow_core::{Bits, Kernel, Manifold, PlaneRegion, WordParam, WordValues};

pub(crate) struct Packed {
    input: WordParam,
    kernel: Manifold,
    terms: Vec<Weight>,
}
impl Packed {
    pub(crate) fn compile(head: &Head) -> Self {
        head.check();
        assert!(!head.weights.is_empty(), "neutral head needs no arithmetic");
        let rows = u32::try_from(1 + head.weights.len()).expect("too many active atoms");
        let input = WordParam::new([1, rows]);
        let mut q = Bits::constant(u32::MAX);
        let b = input.at(&Kernel::x(), &Kernel::constant(0.));
        for (n, w) in head.weights.iter().enumerate() {
            assert!(w.budget <= 3, "expected a two-step head");
            let mut on = Bits::constant(if w.bias { u32::MAX } else { 0 });
            for bit in 0..2 {
                if w.budget & (1 << bit) != 0 {
                    let sign = b.shl(31 - bit).int().sar(31).bits();
                    on = on.xor(&sign);
                }
            }
            q = q.xor(&on.and(&input.at(&Kernel::x(), &Kernel::constant((1 + n) as f32))));
        }
        let kernel = Manifold::compile(&q.into_kernel(), [1, 1]);
        Self {
            input,
            kernel,
            terms: head.weights.clone(),
        }
    }
    fn score(&self, chunk: &[Key]) -> u32 {
        assert!((1..=32).contains(&chunk.len()));
        let rem = chunk[0].remaining;
        assert!(
            matches!(rem, 1 | 2) && chunk.iter().all(|k| k.remaining == rem),
            "invalid prefix query"
        );
        let mut matrix = Vec::with_capacity(self.terms.len() + 1);
        matrix.push(u32::try_from(rem).expect("budget overflow"));
        for w in &self.terms {
            matrix.push(chunk.iter().enumerate().fold(0u32, |v, (j, key)| {
                v | (u32::from(
                    w.atom
                        .as_ref()
                        .is_none_or(|a| key.support.binary_search(a).is_ok()),
                ) << j)
            }));
        }
        let data = WordValues::new(&matrix);
        let mut out = [0u32];
        self.kernel
            .with_inputs(&[self.input.snapshot(&data)])
            .collapse_int_rows(PlaneRegion::rows(1, 0, 1), &mut out, 1);
        out[0]
    }
    pub(crate) fn priority(&self, k: &Key) -> u8 {
        (self.score(std::slice::from_ref(k)) & 1) as u8
    }
}
impl Head {
    pub(crate) fn packed(&self, keys: &[Key]) -> Vec<u8> {
        assert!(!keys.is_empty());
        if self.weights.is_empty() {
            return vec![1; keys.len()];
        }
        let compiled = Packed::compile(self);
        let mut result = Vec::with_capacity(keys.len());
        for chunk in keys.chunks(32) {
            let out = compiled.score(chunk);
            for (j, k) in chunk.iter().enumerate() {
                let priority = ((out >> j) & 1) as u8;
                assert_eq!(priority, self.priority(k), "packed selection drift");
                result.push(priority);
            }
        }
        result
    }
}
