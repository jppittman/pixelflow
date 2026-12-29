//! One finite sampled field per presentation. Rows are seconds, columns
//! are source samples. The device selects a row and phase from absolute time.
use super::*;
use pixelflow_core::{DiscreteArgument, DiscreteParam};

struct Clip {
    rows: Vec<DiscreteArgument>,
    frames: u64,
}

/// An interruptible, late-bound mono lattice on the platform audio target.
pub struct SampledWindow {
    row: DiscreteParam,
    tx: SpscSender<Option<Arc<Clip>>>,
    // Reclaim replaced snapshots on the producer, outside the device pull.
    retained: Vec<Arc<Clip>>,
}

impl SampledWindow {
    /// Send all rows together. The final row can be partial.
    pub fn present(&mut self, samples: &[f32]) -> Result<(), HandlerError> {
        assert!(!samples.is_empty(), "empty sampled presentation");
        assert!(
            samples.iter().all(|s| (-1.0..=1.0).contains(s)),
            "invalid sampled amplitude"
        );
        let width = self.row.extent()[0] as usize - 1;
        let rows = samples
            .chunks(width)
            .enumerate()
            .map(|(i, row)| {
                // One guard tap joins the last fractional sample to the next row.
                let mut data = Vec::with_capacity(width + 1);
                data.extend_from_slice(row);
                data.push(samples.get((i + 1) * width).copied().unwrap_or(0.));
                data.resize(width + 1, 0.);
                self.row.snapshot(Arc::new(data))
            })
            .collect();
        self.send(Some(Arc::new(Clip {
            rows,
            frames: samples.len() as u64,
        })))
    }

    /// Silence this window at the next device request.
    pub fn stop(&mut self) -> Result<(), HandlerError> {
        self.send(None)
    }

    fn send(&mut self, clip: Option<Arc<Clip>>) -> Result<(), HandlerError> {
        self.retained.retain(|v| Arc::strong_count(v) > 1);
        self.tx.try_send(clip.clone()).map_err(|e| {
            HandlerError::new(
                match e {
                    TrySendError::Full(_) => "sampled audio inbox full",
                    TrySendError::Disconnected(_) => "sampled audio device disconnected",
                }
                .to_owned(),
            )
        })?;
        self.retained.extend(clip);
        Ok(())
    }
}

pub(super) struct Receiver {
    index: usize,
    rate: u32,
    inbox: SpscReceiver<Option<Arc<Clip>>>,
    current: Option<(u64, Arc<Clip>)>,
    silence: DiscreteArgument,
}

impl AudioScene {
    /// Compile one row program for every presentation at this source density.
    /// The application can bind new values after the device starts.
    pub fn sampled_window(&mut self, rate: NonZeroU32) -> SampledWindow {
        let rate = rate.get();
        assert!(rate < 1 << 24, "inexact sampled audio rate");
        let row = DiscreteParam::new([rate + 1, 1]);
        let field = row
            .bilinear()
            .at(Kernel::x().mul(&Kernel::constant(rate as f32)), 0.);
        let index = self
            .bind(field, std::time::Duration::from_secs(1))
            .0
            .expect("sampled field")
            .1;
        let (tx, inbox) = spsc_channel(PENDING_PRESENTATIONS);
        self.sampled.push(Receiver {
            index,
            rate,
            inbox,
            current: None,
            silence: row.snapshot(Arc::new(vec![0.; rate as usize + 1])),
        });
        SampledWindow {
            row,
            tx,
            retained: Vec::new(),
        }
    }
}

impl Receiver {
    pub(super) fn accept(&mut self, clock: u64, sounds: &mut [Prepared]) {
        let count = self.inbox.len();
        if count > 0 {
            sounds[self.index]
                .signal
                .field
                .set_inputs(std::slice::from_ref(&self.silence));
        }
        for _ in 0..count {
            self.current = self
                .inbox
                .try_recv()
                .expect("lost sampled presentation")
                .map(|clip| (clock, clip));
        }
    }

    pub(super) fn mix(&mut self, clock: u64, sounds: &mut [Prepared], mix: &mut [f32]) {
        let Some((origin, clip)) = &self.current else {
            return;
        };
        let sound = &mut sounds[self.index];
        let hz = sound.signal.domain.support.end;
        let end = u64::try_from(
            (u128::from(clip.frames) * u128::from(hz)).div_ceil(u128::from(self.rate)),
        )
        .expect("clip exceeds device clock");
        let offset = clock - origin;
        let mut done = 0;
        while done < mix.len() && offset + (done as u64) < end {
            let t = offset + done as u64;
            let row = &clip.rows[(t / hz) as usize];
            let x = t % hz;
            let n = (hz - x).min(end - t).min((mix.len() - done) as u64);
            sound.signal.field.set_inputs(std::slice::from_ref(row));
            sound.mix_into(
                x..x + n,
                &mut mix[done..done + n as usize],
                &[1.; MIX_SAMPLES],
            );
            done += n as usize;
        }
        if offset.saturating_add(mix.len() as u64) >= end {
            sound
                .signal
                .field
                .set_inputs(std::slice::from_ref(&self.silence));
            self.current = None;
        }
    }
}
