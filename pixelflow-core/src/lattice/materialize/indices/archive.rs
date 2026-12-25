//! Reconnect the index producers to the very same slots the residual reads.
use super::*;
use crate::lattice::manifold::archive::{Archive, Loader};

impl Tables {
    /// Store the selected index programs and their residual together.
    pub fn store(&self, program: &Manifold, params: &[Uniform], writer: &mut Archive) {
        let layout = self.layout(program, params);
        writer.word(self.0.len());
        for ((entry, gates), producer) in layout.producers.iter().zip(&self.0) {
            entry.store(&producer.code, writer);
            writer.gates(gates);
            writer.slots(
                &producer
                    .args
                    .iter()
                    .map(|&(slot, _)| slot)
                    .collect::<Vec<_>>(),
            );
        }
        layout.residual.store(program, writer);
    }

    /// Load the sealed layout at its original build-time extent.
    ///
    /// # Safety
    /// The cursor must point to the start of a matching Tables record.
    pub unsafe fn load(reader: &mut Loader<'_>, params: &[Uniform]) -> (Manifold, Self) {
        let mut inputs = Vec::new();
        let producers = (0..reader.word())
            .map(|_| {
                let code = ProgramLayout::load(reader, params, &[]);
                let grid = code.extent();
                assert_eq!(grid[1], 1, "invalid index grid");
                let input = DiscreteParam::new(grid);
                inputs.push(input);
                let gates = reader.gates();
                let args = reader.slots().into_iter().map(|i| (i, params[i])).collect();
                Producer {
                    block: code.block(),
                    code,
                    args,
                    input,
                    gates,
                    samples: Arc::new(vec![0.; grid[0] as usize]),
                    ready: false,
                }
            })
            .collect();
        (
            ProgramLayout::load(reader, params, &inputs),
            Self(producers),
        )
    }
}
