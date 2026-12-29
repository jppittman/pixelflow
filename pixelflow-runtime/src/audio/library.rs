//! Target code for common output clocks, with the same extraction available
//! to a device that negotiates a different rate.
use super::{AudioScene, Lattice, MIX_SAMPLES, NonZeroU32, Source};
use pixelflow_codegen::linker::resident::Image;
use pixelflow_core::lattice::manifold::{
    Blocks,
    archive::{Archive, Loader},
};
use std::{
    fs::File,
    io::{self, Write},
    path::Path,
};

const RATES: [u32; 2] = [44_100, 48_000];

pub(super) struct Library {
    fields: &'static [u8],
    resident: Option<Resident>,
}

struct Resident {
    image: Image,
    rates: &'static [(u32, &'static [u8])],
}

fn fields(image: &[u8]) -> &[u8] {
    image.strip_prefix(b"PFA1").expect("invalid audio image")
}

impl AudioScene {
    /// Use the matching build's extracted fields at device preparation.
    #[must_use]
    pub fn with_image(mut self, bytes: &'static [u8]) -> Self {
        self.image = Some(Library {
            fields: fields(bytes),
            resident: None,
        });
        self
    }

    // Check the entire scene before recording any calls for a clock. A
    // fractional cycle can still be sampled for short, finite playback.
    fn supports_clock(&self, rate: NonZeroU32) -> bool {
        self.sources.iter().all(|source| match source {
            Source::Loop(_) => true,
            Source::Continuous {
                field,
                domain,
                gain,
            } => std::iter::once(field).chain(gain).all(|field| {
                let period = field.x_period().and_then(|p| Lattice::cycle_len(p, rate));
                domain.try_sample(rate, period).is_ok()
            }),
        })
    }

    /// Write resident programs for each supported clock among 44.1 and 48 kHz.
    /// PCM, gains and late-bound tables keep the application's bindings.
    ///
    /// # Errors
    /// Propagates file and linker errors from the target build.
    pub fn export_library(&self, directory: &Path) -> io::Result<()> {
        let extraction = self.export();
        let mut data = File::create(directory.join("scene.bin"))?;
        data.write_all(&extraction)?;
        let mut offset = extraction.len();
        let mut source = File::create(directory.join("scene.rs"))?;
        source.write_all(include_bytes!("library/link.rs"))?;
        writeln!(source, "const FIELDS: usize = {offset};")?;
        writeln!(source, "static RATES: &[(u32, &[u8])] = &[")?;
        let (_, _, object) = Archive::object(|archive| {
            for hz in RATES {
                let rate = NonZeroU32::new(hz).expect("positive device rate");
                if !self.supports_clock(rate) {
                    continue;
                }
                let blocks = Blocks::new(rate, MIX_SAMPLES as u32, Some(fields(&extraction)));
                drop(self.programs(rate, blocks.record(archive)));
                let layout = archive.take_layout();
                data.write_all(&layout)?;
                let len = layout.len();
                writeln!(
                    source,
                    "({hz}, DATA.split_at({offset}).1.first_chunk::<{len}>().unwrap()),"
                )?;
                offset += len;
            }
            Ok::<_, io::Error>(())
        })?;
        writeln!(source, "];")?;
        object.write(source, File::create(directory.join("scene.text"))?)
    }

    /// Install a target build's sealed clock programs.
    ///
    /// # Safety
    /// The extraction, rate directory and image must be the exact outputs of
    /// one `export_library` for this target. Only the generated linker may
    /// supply this association.
    #[doc(hidden)]
    #[must_use]
    pub unsafe fn with_library(
        mut self,
        fields_image: &'static [u8],
        rates: &'static [(u32, &'static [u8])],
        image: Image,
    ) -> Self {
        self.image = Some(Library {
            fields: fields(fields_image),
            resident: Some(Resident { image, rates }),
        });
        self
    }

    pub(super) fn sounds(&self, rate: NonZeroU32) -> Vec<super::Prepared> {
        let blocks = Blocks::new(
            rate,
            MIX_SAMPLES as u32,
            self.image.as_ref().map(|i| i.fields),
        );
        let resident = self.image.as_ref().and_then(|i| i.resident.as_ref());
        let Some((image, layout)) = resident.and_then(|r| r.select(rate)) else {
            return self.programs(rate, blocks);
        };
        let resolve = |i, n| image.resolve(i, n);
        // SAFETY: only with_library installs a directory, together with
        // its private executable image. Captures are rebound from sources.
        let loader = unsafe { Loader::new(layout, &[], &resolve) };
        self.programs(rate, blocks.link(loader))
    }
}

impl Resident {
    fn select(&self, rate: NonZeroU32) -> Option<(&Image, &'static [u8])> {
        let &(_, layout) = self.rates.iter().find(|(hz, _)| *hz == rate.get())?;
        Some((&self.image, layout))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_core::Kernel;
    use std::time::Duration;

    #[test]
    fn only_long_fields_need_whole_sample_cycles_at_each_clock() {
        let clocks = RATES.map(|hz| NonZeroU32::new(hz).unwrap());
        // One eighth of a second spans 5512.5 samples at 44.1 kHz and 6000 at 48 kHz.
        let ramp = Kernel::x().periodic_x(0.125);
        let mut scene = AudioScene::default();
        let _short = scene.bind(ramp.clone(), Duration::from_secs(1));
        assert_eq!(clocks.map(|rate| scene.supports_clock(rate)), [true, true]);
        let _continuous = scene.bind(ramp.clone(), ..);
        assert_eq!(clocks.map(|rate| scene.supports_clock(rate)), [false, true]);

        let mut overlay = AudioScene::default();
        let _overlay =
            overlay.add_overlay(Kernel::x().periodic_x(0.5), Duration::from_secs(400), ramp);
        assert_eq!(
            clocks.map(|rate| overlay.supports_clock(rate)),
            [false, true]
        );
    }
}
