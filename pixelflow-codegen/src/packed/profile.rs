//! Explicit CPU calibration. Compilation alone never executes user data.
use super::{PackedRows, Program, ShapeMismatch, rows::Frontier, validate};
use std::{hint::black_box, time::Instant};

impl Program {
    /// Measure the median of seven warm executions on the supplied data.
    /// Only one candidate's workspace is live at a time. The budget excludes
    /// the output, allocated once. Reuse the frontier for similar inputs on
    /// this CPU. Changes in density, cache state or CPU load can reorder it.
    ///
    /// # Errors
    /// Reject inputs that disagree with the declared layout.
    pub fn profile(
        product: PackedRows,
        inputs: [&[u32]; 2],
        max_scratch_bytes: usize,
    ) -> Result<Frontier, ShapeMismatch> {
        validate(product, inputs)?;
        let [m, _, n] = product.dimensions();
        let mut out = vec![0; m * (n / 32)];
        Ok(Frontier::measure(product, max_scratch_bytes, |plan| {
            let mut program = Program::from_plan(plan);
            let mut run = || {
                program
                    .execute(inputs, black_box(&mut out))
                    .expect("validated storage");
                black_box(&out);
            };
            run();
            let mut times: [_; 7] = std::array::from_fn(|_| {
                let start = Instant::now();
                run();
                start.elapsed()
            });
            times.sort_unstable();
            times[3]
        }))
    }
}

#[test]
fn profile_actual_inputs_and_reuse_the_selection() {
    use pixelflow_ir::arena::{BufferDecl, BufferIdentity};
    let decl = |[height, width]: [u32; 2]| BufferDecl {
        id: BufferIdentity::mint(),
        width,
        height,
    };
    let shape = PackedRows::new(decl([256, 8]), decl([256, 8])).unwrap();
    let a = vec![1; 2048];
    let frontier = Program::profile(shape, [&a, &a], usize::MAX).unwrap();
    let point = frontier.pick(0, std::time::Duration::ZERO);
    let mut out = vec![0; 2048];
    Program::from_plan(point.plan)
        .execute([&a, &a], &mut out)
        .unwrap();
    assert_eq!(out, vec![0; 2048]);
}
