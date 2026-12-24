//! Host execution of a checked packed GF(2) plan. Rows hold consecutive
//! words on every CPU and WebAssembly. No expanded set-bit index is kept.
use pixelflow_ir::contraction::PackedRows;
use pixelflow_search::contraction::rows::{self, Plan};

/// Choose the host calibration without naming a processor in caller code.
pub enum Calibration {
    /// Use the model selected by the active compilation platform.
    PlatformLocal,
}

impl Calibration {
    /// Predict the latency/scratch frontier without running a product.
    /// Returns None for an invalid left density or an uncalibrated host.
    /// In that case [Program::compile] still provides a zero-trial schedule.
    #[must_use]
    pub fn predict(self, product: PackedRows, density: f64) -> Option<rows::Frontier> {
        match self {
            Self::PlatformLocal => crate::ROW_MODEL?.predict(product, density),
        }
    }
}

#[test]
fn local_prediction_uses_the_platform_binding() {
    use pixelflow_ir::arena::{BufferDecl, BufferIdentity};
    let decl = |height| BufferDecl {
        id: BufferIdentity::mint(),
        width: 32,
        height,
    };
    let product = PackedRows::new(decl(256), decl(1024)).unwrap();
    let predict = |density| Calibration::PlatformLocal.predict(product, density);
    assert!(predict(f64::NAN).is_none());
    let actual = predict(0.35);
    let expected = crate::ROW_MODEL.and_then(|model| model.predict(product, 0.35));
    assert_eq!(
        actual.as_ref().map(rows::Frontier::points),
        expected.as_ref().map(rows::Frontier::points)
    );
}

/// Storage reused between calls. Neither inputs nor their contents are cached.
pub struct Program {
    plan: Plan,
    scratch: Vec<u32>,
}

/// Supplied row-major storage did not match the declared matrix dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShapeMismatch;

impl Program {
    /// Select the least costly legal plan and allocate its temporary storage.
    #[must_use]
    pub fn compile(product: PackedRows) -> Self {
        Self::from_plan(rows::select(product))
    }

    /// Compile an explicit candidate, for calibration and controlled comparisons.
    #[must_use]
    pub fn from_plan(plan: Plan) -> Self {
        Self {
            plan,
            scratch: vec![0; plan.work().scratch_words],
        }
    }
    /// The selected traversal and factorization.
    #[must_use]
    pub fn plan(&self) -> Plan {
        self.plan
    }

    /// Multiply packed rows, overwriting the supplied output.
    ///
    /// # Errors
    /// Reject any buffer of the wrong length before writing output.
    pub fn execute(&mut self, inputs: [&[u32]; 2], out: &mut [u32]) -> Result<(), ShapeMismatch> {
        let [m, k, n] = self.plan.product().dimensions();
        let [a, b] = inputs;
        validate(self.plan.product(), inputs)?;
        if out.len() != m * (n / 32) {
            return Err(ShapeMismatch);
        }
        let pair = Product {
            a: View::new(a, k / 32),
            b: View::new(b, n / 32),
            panel: self.plan.panel(),
        };
        pair.run(out, &mut self.scratch, self.plan.depth());
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct View<'a> {
    data: &'a [u32],
    stride: usize,
    width: usize,
    height: usize,
}
impl<'a> View<'a> {
    fn new(data: &'a [u32], width: usize) -> Self {
        Self {
            data,
            stride: width,
            width,
            height: data.len() / width,
        }
    }
    #[inline]
    fn row(self, r: usize) -> &'a [u32] {
        let offset = r * self.stride;
        &self.data[offset..offset + self.width]
    }
    fn quadrant(self, q: usize) -> Self {
        let (width, height) = (self.width / 2, self.height / 2);
        let start = q / 2 * height * self.stride + q % 2 * width;
        Self {
            data: &self.data[start..],
            width,
            height,
            ..self
        }
    }
    fn operand(self, form: Form, tmp: &'a mut [u32]) -> Self {
        let (i, j) = match form {
            Form::Single(i) => return self.quadrant(i),
            Form::Sum(i, j) => (i, j),
        };
        let (u, v) = (self.quadrant(i), self.quadrant(j));
        for (r, dst) in tmp.chunks_exact_mut(u.width).enumerate() {
            for ((d, x), y) in dst.iter_mut().zip(u.row(r)).zip(v.row(r)) {
                *d = x ^ y;
            }
        }
        Self::new(tmp, u.width)
    }
}

struct Product<'a> {
    a: View<'a>,
    b: View<'a>,
    panel: usize,
}
enum Form {
    Single(usize),
    Sum(usize, usize),
}

impl Product<'_> {
    // At most one pair of sums and one product live per recursion level.
    // Consume each child immediately into its one or two destination blocks.
    fn run(&self, out: &mut [u32], scratch: &mut [u32], depth: usize) {
        if depth == 0 {
            return self.scan(out);
        }
        use Form::{Single as Q, Sum as S};
        let (a, b) = (self.a, self.b);
        let (left, free) = scratch.split_at_mut(a.height * a.width / 4);
        let (right, free) = free.split_at_mut(b.height * b.width / 4);
        let (tmp, rest) = free.split_at_mut(out.len() / 4);
        out.fill(0);
        for (l, r, dest) in [
            (S(0, 3), S(0, 3), 0b1001),
            (S(2, 3), Q(0), 0b1100),
            (Q(0), S(1, 3), 0b1010),
            (Q(3), S(2, 0), 0b0101),
            (S(0, 1), Q(3), 0b0011),
            (S(2, 0), S(0, 1), 0b1000),
            (S(1, 3), S(2, 3), 0b0001),
        ] {
            let child = Product {
                a: a.operand(l, left),
                b: b.operand(r, right),
                panel: self.panel,
            };
            child.run(tmp, rest, depth - 1);
            for q in 0..4 {
                if dest & (1 << q) == 0 {
                    continue;
                }
                let start = q / 2 * (out.len() / 2) + q % 2 * (b.width / 2);
                for (dst, src) in out[start..]
                    .chunks_mut(b.width)
                    .zip(tmp.chunks_exact(b.width / 2))
                {
                    for (d, x) in dst.iter_mut().zip(src) {
                        *d ^= x;
                    }
                }
            }
        }
    }

    fn scan(&self, out: &mut [u32]) {
        let words = self.panel / 32;
        out.fill(0);
        for first in (0..self.a.width).step_by(words) {
            let end = (first + words).min(self.a.width);
            let rhs = View {
                data: &self.b.data[first * 32 * self.b.stride..],
                ..self.b
            };
            for (i, dst) in out.chunks_exact_mut(rhs.width).enumerate() {
                let bits = &self.a.row(i)[first..end];
                match dst.len() {
                    4 => rhs.accumulate::<4>(bits, dst, 0),
                    8 => rhs.accumulate::<8>(bits, dst, 0),
                    16 => rhs.accumulate::<16>(bits, dst, 0),
                    32 => rhs.accumulate::<32>(bits, dst, 0),
                    64 => rhs.accumulate::<64>(bits, dst, 0),
                    _ => {
                        for (j, chunk) in dst.chunks_mut(64).enumerate() {
                            if chunk.len() == 64 {
                                rhs.accumulate::<64>(bits, chunk, j * 64);
                            } else {
                                rhs.visit(bits, |row| {
                                    for (d, x) in chunk.iter_mut().zip(&row[j * 64..]) {
                                        *d ^= x;
                                    }
                                });
                            }
                        }
                    }
                }
            }
        }
    }
}
impl View<'_> {
    #[inline(always)]
    fn visit(self, bits: &[u32], mut f: impl FnMut(&[u32])) {
        for (k, &mask) in bits.iter().enumerate() {
            let mut live = mask;
            while live != 0 {
                let index = 32 * k + live.trailing_zeros() as usize;
                live &= live - 1;
                f(self.row(index));
            }
        }
    }
    #[inline(always)]
    fn accumulate<const W: usize>(self, bits: &[u32], dst: &mut [u32], offset: usize) {
        let mut acc = [0; W];
        acc.copy_from_slice(dst);
        self.visit(bits, |row| {
            let src = &row[offset..offset + W];
            for i in 0..W {
                acc[i] ^= src[i];
            }
        });
        dst.copy_from_slice(&acc);
    }
}

impl std::fmt::Display for ShapeMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("packed operands must match their declarations and shared identities")
    }
}
impl std::error::Error for ShapeMismatch {}

fn validate(product: PackedRows, [a, b]: [&[u32]; 2]) -> Result<(), ShapeMismatch> {
    let [m, k, n] = product.dimensions();
    let [x, y] = product.operands();
    if a.len() != m * (k / 32) || b.len() != k * (n / 32) || (x.id == y.id && a != b) {
        return Err(ShapeMismatch);
    }
    Ok(())
}

/// Bind word tables to the portable contraction. GPU targets consume the
/// same indexed kernel. The f32 table container preserves raw word bits.
///
/// # Errors
/// Returns an error for incompatible input storage.
pub fn bound_kernel(
    product: PackedRows,
    inputs: [&[u32]; 2],
) -> Result<pixelflow_ir::Kernel, ShapeMismatch> {
    validate(product, inputs)?;
    let mut kernel = product.kernel();
    for (i, (decl, words)) in product.operands().into_iter().zip(inputs).enumerate() {
        if i == 1 && decl.id == product.operands()[0].id {
            continue;
        }
        kernel =
            kernel.with_buffer_data(decl.id, words.iter().copied().map(f32::from_bits).collect());
    }
    Ok(kernel)
}

#[cfg(not(target_arch = "wasm32"))]
mod profile;
