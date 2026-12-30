//! Build-local, closed execution plans. Instructions are linked by the
//! target loader. This stream describes only slots, tables and demand.
//! Equal code can serve many distinct captures, including closed strips.
mod samples;
pub use super::spans::SpanPlan;
use super::{DiscreteParam, Kernel, Manifold, SourceProgram, Vec, jit_cache, term};
use crate::DiscreteManifold;
use crate::lattice::materialize::domain::Gate;
use alloc::{collections::BTreeMap, sync::Arc};
pub use pixelflow_codegen::emit::CompiledKernel;
use pixelflow_codegen::linker::resident::{Call, Object};
use pixelflow_ir::OpKind;
use pixelflow_ir::arena::BufferIdentity;
pub use samples::Samples;

/// Manifest and unique host text sections shared across the schedules of one scene.
#[derive(Default)]
pub struct Archive {
    pub(crate) data: Vec<u8>,
    text: BTreeMap<Vec<u8>, usize>,
    calls: Option<Vec<Call>>,
    tables: BTreeMap<Vec<u32>, usize>,
    pub(super) assets: BTreeMap<BufferIdentity, Vec<u8>>,
    inputs: Vec<DiscreteParam>,
}
fn checked_inputs(inputs: &[DiscreteParam]) -> Vec<DiscreteParam> {
    for (i, input) in inputs.iter().enumerate() {
        assert!(!inputs[..i].contains(input), "duplicate scene input");
    }
    inputs.to_vec()
}

impl Archive {
    /// Declare the order of the changing tables shared by all variants.
    /// The caller supplies their samples when binding a frame.
    ///
    /// # Panics
    /// Rejects duplicate inputs or an unfinished layout.
    pub fn set_inputs(&mut self, inputs: &[DiscreteParam]) {
        assert!(self.data.is_empty(), "unfinished scene layout");
        self.inputs = checked_inputs(inputs);
    }

    /// The scene's discrete arguments in binding order.
    #[must_use]
    pub fn inputs(&self) -> &[DiscreteParam] {
        &self.inputs
    }

    /// Record per-use linker contracts alongside a closed plan. The returned
    /// layout indexes calls, while the object interns identical text independently.
    ///
    /// # Errors
    /// Propagates the build failure without publishing a partial object.
    pub fn object<T, E>(
        build: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<(T, Vec<u8>, Object), E> {
        let mut archive = Self {
            calls: Some(Vec::new()),
            ..Self::default()
        };
        let layout = build(&mut archive)?;
        let calls = archive.calls.take().expect("object builder");
        let (tables, text) = archive.finish();
        Ok((layout, tables, Object::new(calls, text)))
    }

    /// Write one complete schedule, sharing earlier text and captures.
    /// The writer should append to this layout and leave its sealing to this method.
    ///
    /// # Errors
    /// Propagates the writer's error and discards everything added by this attempt.
    ///
    /// # Panics
    /// Panics if a previous layout is unfinished.
    pub fn try_layout<E>(
        &mut self,
        write: impl FnOnce(&mut Self) -> Result<(), E>,
    ) -> Result<Vec<u8>, E> {
        assert!(self.data.is_empty(), "unfinished scene layout");
        // Interning assigns consecutive indices. Roll back only the new
        // suffix, leaving indices in previously returned layouts intact.
        let text = self.text.len();
        let calls = self.calls.as_ref().map_or(0, Vec::len);
        let tables = self.tables.len();
        if let Err(error) = write(self) {
            self.data.clear();
            if let Some(entries) = &mut self.calls {
                entries.truncate(calls);
            }
            self.text.retain(|_, i| *i < text);
            self.tables.retain(|_, i| *i < tables);
            return Err(error);
        }
        Ok(self.take_layout())
    }

    /// End one schedule and keep the shared dictionaries for the next.
    #[must_use]
    pub fn take_layout(&mut self) -> Vec<u8> {
        core::mem::take(&mut self.data)
    }
    /// Consume the build output in the order expected by the linker.
    #[must_use]
    pub fn finish(self) -> (Vec<u8>, Vec<Vec<u8>>) {
        assert!(self.data.is_empty(), "unfinished scene layout");
        let mut code = alloc::vec![Vec::new();self.text.len()];
        for (bytes, i) in self.text {
            code[i] = bytes;
        }
        let mut tables = alloc::vec![Vec::new();self.tables.len()];
        for (words, i) in self.tables {
            tables[i] = words;
        }
        let mut bytes = Vec::new();
        term::word(&mut bytes, tables.len());
        for words in tables {
            term::word(&mut bytes, words.len());
            for v in words {
                bytes.extend(v.to_le_bytes());
            }
        }
        (bytes, code)
    }
    pub(crate) fn capture(&mut self, words: &[u32]) {
        let i = self.intern(words);
        self.word(i);
    }

    /// Share immutable words across programs in this object. Each backend
    /// retains its own slot order and shapes, including repeated references.
    #[doc(hidden)]
    #[must_use]
    pub fn intern(&mut self, words: &[u32]) -> usize {
        match self.tables.get(words) {
            Some(&i) => i,
            None => {
                let i = self.tables.len();
                self.tables.insert(words.to_vec(), i);
                i
            }
        }
    }
    pub(crate) fn entry(&mut self, code: &CompiledKernel, binding: impl FnOnce(usize) -> Call) {
        // Intern storage after selection. The call site's layout, ABI
        // and enclosing stage remain distinct even for identical bytes.
        let bytes = code.as_bytes();
        let id = match self.text.get(bytes) {
            Some(&i) => i,
            None => {
                let i = self.text.len();
                self.text.insert(bytes.to_vec(), i);
                i
            }
        };
        let index = if let Some(calls) = &mut self.calls {
            calls.push(binding(id));
            calls.len() - 1
        } else {
            id
        };
        self.word(index);
    }

    /// Record one rate-independent extraction and its resident block shapes.
    /// The device clock remains a scalar argument of this same row.
    #[doc(hidden)]
    pub fn row(&mut self, field: &Kernel, width: u32) {
        let offset = self.data.len();
        crate::Lattice::export_row(field, width, &mut self.data);
        let linked = term::bind(field, &mut &self.data[offset..]);
        let program = super::linked_row(&linked, width);
        self.blocks(&linked, &program);
    }

    // Resident rows keep their tables open until binding. Capture exactly
    // the worker calls made by the loader, without building a throwaway
    // closed-table schedule at export time.
    pub(super) fn compile_blocks(
        &mut self,
        kernel: &Kernel,
        extent: [u32; 2],
        regions: impl IntoIterator<Item = [u32; 2]>,
    ) -> Manifold {
        let program = Manifold::regions_with(kernel, extent, regions, jit_cache::compile);
        self.blocks(kernel, &program);
        program
    }

    // The exact sampled term identifies a line. Its table contents (often
    // long PCM recordings) are supplied only by the receiving application.
    pub(super) fn blocks(&mut self, kernel: &Kernel, program: &Manifold) {
        let key = &kernel.link_signature().expanded.key;
        self.word(key.len());
        self.data.extend_from_slice(key);
        self.word(program.codes.resident.len());
        for (shape, code) in &program.codes.resident {
            for n in shape.extent() {
                self.bits(n);
            }
            self.entry(code, |text| Call::row(text, shape.extent(), kernel));
        }
    }
    /// Append one checked build-local count.
    pub fn word(&mut self, n: usize) {
        term::word(&mut self.data, n)
    }
    /// Append the positions of arguments in a block.
    pub fn slots(&mut self, s: &[usize]) {
        self.word(s.len());
        for &i in s {
            self.word(i);
        }
    }
    pub(crate) fn bits(&mut self, v: u32) {
        self.data.extend(v.to_le_bytes())
    }
    pub(crate) fn op(&mut self, v: OpKind) {
        self.data.extend(v.marshal().to_bytes())
    }
    pub(crate) fn gates(&mut self, gates: &[Gate]) {
        self.word(gates.len());
        for g in gates {
            let (accepted, ts) = g.columns();
            self.bits(accepted);
            self.word(ts.len());
            for (column, slot, cmp, value) in ts {
                self.bits(column);
                self.word(slot);
                self.op(cmp);
                self.bits(value);
            }
        }
    }
}

type AssetResolver<'a> = &'a dyn Fn(&[u8]) -> DiscreteManifold;

#[cfg(test)]
type ResidentRow<'a> = &'a dyn Fn(usize, usize) -> Arc<CompiledKernel>;

/// A trusted manifest and the matching executable text of the same build.
/// The private cursor cannot be built from user-supplied data.
pub struct Loader<'a> {
    asset: Option<AssetResolver<'a>>,
    data: &'a [u8],
    tables: &'a [Arc<[f32]>],
    inputs: Vec<DiscreteParam>,
    link: &'a dyn Fn(usize, usize) -> CompiledKernel,
    #[cfg(test)]
    resident: Option<ResidentRow<'a>>,
}
impl<'a> Loader<'a> {
    /// # Safety
    /// Supply the exact manifest and indexed text sections produced together
    /// by this build, for the active target, with the declared table counts.
    pub unsafe fn new(
        data: &'a [u8],
        tables: &'a [Arc<[f32]>],
        link: &'a dyn Fn(usize, usize) -> CompiledKernel,
    ) -> Self {
        Self {
            data,
            tables,
            link,
            inputs: Vec::new(),
            asset: None,
            #[cfg(test)]
            resident: None,
        }
    }

    /// # Safety
    /// Each returned row must match the archived text and table layout.
    #[cfg(test)]
    pub(super) unsafe fn resident_rows(data: &'a [u8], resolve: ResidentRow<'a>) -> Self {
        // SAFETY: the caller supplies the original rows. Reject any tile.
        let mut loader = unsafe { Self::new(data, &[], &|_, _| panic!("unexpected tile")) };
        loader.resident = Some(resolve);
        loader
    }

    /// Bind the application's table identities in the order declared by
    /// [Archive::set_inputs]. Each loaded reader checks its original extent.
    ///
    /// # Panics
    /// Rejects duplicate inputs.
    #[must_use]
    pub fn with_inputs(mut self, inputs: &[DiscreteParam]) -> Self {
        self.inputs = checked_inputs(inputs);
        self
    }

    pub(super) fn asset(&mut self) -> DiscreteManifold {
        let n = self.word();
        let (key, rest) = self.data.split_at(n);
        self.data = rest;
        (self.asset.expect("missing sample asset resolver"))(key)
    }

    pub(super) fn input(&mut self) -> DiscreteParam {
        let slot = self.word();
        *self.inputs.get(slot).expect("missing scene input")
    }

    /// Decode immutable input tables once per linked family.
    #[must_use]
    pub fn tables(mut bytes: &[u8]) -> Vec<Arc<[f32]>> {
        let count = term::number(&mut bytes) as usize;
        assert!(count <= bytes.len() / 4, "truncated capture list");
        let result = (0..count)
            .map(|_| {
                let n = term::number(&mut bytes) as usize;
                let (data, rest) = bytes.split_at(n.checked_mul(4).expect("capture size overflow"));
                bytes = rest;
                let (words, tail) = data.as_chunks::<4>();
                assert!(tail.is_empty(), "incomplete capture word");
                words.iter().copied().map(f32::from_le_bytes).collect()
            })
            .collect();
        assert!(bytes.is_empty(), "trailing capture data");
        result
    }
    pub(crate) fn capture(&mut self, n: usize) -> Arc<[f32]> {
        let index = self.word();
        let data = &self.tables[index];
        assert_eq!(data.len(), n, "capture shape mismatch");
        Arc::clone(data)
    }
    /// Bind the exported signal once, before any sink chooses its clock.
    #[doc(hidden)]
    #[must_use]
    pub fn row(mut self, field: &Kernel, width: u32) -> Manifold {
        let linked = term::bind(field, &mut self.data);
        let program = self.blocks(&linked, [width, 1], super::row_regions(width));
        self.finish();
        program
    }

    pub(super) fn blocks(
        &mut self,
        kernel: &Kernel,
        extent: [u32; 2],
        regions: impl IntoIterator<Item = [u32; 2]>,
    ) -> Manifold {
        let slots = &kernel.link_signature().expanded;
        assert_eq!(self.word(), slots.key.len(), "sampled field mismatch");
        self.data = self
            .data
            .strip_prefix(slots.key.as_slice())
            .expect("sampled field mismatch");
        let entries = self.word();
        let mut program = Manifold::regions_with(kernel, extent, regions, |_, shape| {
            assert_eq!(
                shape.extent(),
                [self.bits(), self.bits()],
                "sampled region mismatch"
            );
            Ok(jit_cache::Linked {
                kernel: self.row_entry(slots.buffers.len()),
                buffers: slots.buffers.clone(),
                uniforms: slots.uniforms.clone(),
            })
        });
        let codes = Arc::get_mut(&mut program.codes).expect("fresh blocks");
        assert_eq!(codes.resident.len(), entries, "sampled region count");
        codes.source = SourceProgram::Linked(
            kernel
                .buffer_data()
                .map(|(id, data)| (id, Arc::clone(data)))
                .collect(),
        );
        program
    }
    /// Decode one count.
    pub fn word(&mut self) -> usize {
        self.bits() as usize
    }
    /// Decode a list of argument positions.
    pub fn slots(&mut self) -> Vec<usize> {
        (0..self.word()).map(|_| self.word()).collect()
    }
    /// Refuse disagreement about the manifest schema.
    pub fn finish(self) {
        assert!(self.data.is_empty(), "trailing scene data")
    }
    pub(crate) fn bits(&mut self) -> u32 {
        term::number(&mut self.data)
    }
    pub(crate) fn op(&mut self) -> OpKind {
        term::op(&mut self.data)
    }
    pub(super) fn row_entry(&mut self, tables: usize) -> Arc<CompiledKernel> {
        #[cfg(test)]
        if let Some(resolve) = self.resident {
            return resolve(self.word(), tables);
        }
        Arc::new(self.entry(tables))
    }
    pub(crate) fn entry(&mut self, tables: usize) -> CompiledKernel {
        let index = self.word();
        (self.link)(index, tables)
    }
    pub(crate) fn gates(&mut self) -> Vec<Gate> {
        (0..self.word())
            .map(|_| {
                let accepted = self.bits();
                Gate::from_columns(
                    accepted,
                    (0..self.word()).map(|_| (self.bits(), self.word(), self.op(), self.bits())),
                )
            })
            .collect()
    }
}

#[test]
fn failed_layout_preserves_earlier_indices_and_discards_new_entries() {
    let mut archive = Archive::default();
    archive.capture(&[1]);
    let first = archive.take_layout();
    let failed = archive.try_layout(|w| {
        w.capture(&[1]);
        w.capture(&[2]);
        w.text.insert(alloc::vec![1], 0);
        Err("failed second variant")
    });
    assert_eq!(failed.unwrap_err(), "failed second variant");
    let next = archive
        .try_layout(|w| {
            w.capture(&[1]);
            w.capture(&[3]);
            Ok::<_, ()>(())
        })
        .unwrap();
    assert_eq!(first, 0_u32.to_le_bytes());
    assert_eq!(next, [0_u32.to_le_bytes(), 1_u32.to_le_bytes()].concat());
    let (data, code) = archive.finish();
    assert!(code.is_empty());
    let tables = Loader::tables(&data);
    assert_eq!(tables.len(), 2);
    assert_eq!(tables[0][0].to_bits(), 1);
    assert_eq!(tables[1][0].to_bits(), 3);
}

#[test]
fn archive_interns_exact_bits_across_layouts() {
    let mut w = Archive::default();
    w.capture(&[0]);
    let first = w.take_layout();
    w.capture(&[0]);
    w.capture(&[(-0.0f32).to_bits()]);
    let second = w.take_layout();
    let (bytes, text) = w.finish();
    assert!(text.is_empty());
    let tables = Loader::tables(&bytes);
    assert_eq!(tables.len(), 2);
    let no_code = |_, _| panic!("unexpected text");
    // SAFETY: these complete layouts contain only the above table indices.
    let mut a = unsafe { Loader::new(&first, &tables, &no_code) };
    let mut b = unsafe { Loader::new(&second, &tables, &no_code) };
    assert!(Arc::ptr_eq(&a.capture(1), &b.capture(1)));
    assert_eq!(b.capture(1)[0].to_bits(), (-0.0f32).to_bits());
    a.finish();
    b.finish();
}
