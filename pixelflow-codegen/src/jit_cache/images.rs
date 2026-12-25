//! Code identity is independent of the current captured values. Reuse the
//! entry only. Always bind the requesting kernel's buffers and uniforms.
use super::*;
use pixelflow_search::egraph::decision::image::Image;
use std::cell::RefCell;

#[derive(Clone, Copy, Hash, Eq, PartialEq)]
enum Stage {
    Rows,
    Extracted,
}

/// Geometry of the bounded tiles that may safely pad a grid.
#[derive(Clone, Copy)]
pub struct Padding {
    /// Maximum permissible width and height of a cached tile.
    pub limit: [u32; 2],
    /// Width and height of a fresh tile for this grid.
    pub step: [u32; 2],
}

/// Selections belong to the exact policy and band pair that produced them.
pub(crate) struct Band<'a> {
    pub model: Option<&'a SearchModel>,
    pub witness: &'a mut Option<pixelflow_search::runtime::ColumnProgram>,
}

enum Request<'a> {
    Standalone(Stage),
    Band(&'a mut Option<pixelflow_search::runtime::ColumnProgram>),
}

/// All producers in one compilation share an explicit policy. Keep new
/// policy-dependent binaries here so different training trials cannot
/// publish their variants into the process-wide platform cache.
pub struct FrameImages<'m> {
    model: Option<&'m SearchModel>,
    built: RefCell<HashMap<(Stage, CacheKey), Arc<CompiledKernel>>>,
}

fn tiles([w, h]: [u32; 2], [x, y]: [u32; 2]) -> u128 {
    u128::from(w.div_ceil(x)) * u128::from(h.div_ceil(y))
}

impl<'m> FrameImages<'m> {
    /// Bind one immutable scheduling context to this set of proposals.
    #[must_use]
    pub fn new(model: Option<&'m SearchModel>) -> Self {
        Self {
            model,
            built: RefCell::new(HashMap::new()),
        }
    }

    fn model(&self) -> &SearchModel {
        match self.model {
            Some(m) => m,
            None => Cpu.search_model(),
        }
    }

    /// A bounded producer can cover a partial edge using a whole linked
    /// rectangle. Callers must discard the samples outside the grid.
    #[must_use]
    pub fn padded(
        &self,
        k: &Kernel,
        grid: [u32; 2],
        Padding { limit, step }: Padding,
    ) -> Option<([u32; 2], Linked)> {
        let sig = k.link_signature();
        let checkpoint = crate::host_policy::checkpoint(k);
        let mut candidates: Vec<_> = cache()
            .linked
            .iter()
            .filter_map(|(key, code)| {
                let [w, h] = key.shape.extent();
                (w <= limit[0]
                    && h <= limit[1]
                    && key.expanded == sig.expanded.key
                    && key.as_written == sig.composition
                    && key.row_checkpoint == checkpoint)
                    .then(|| ([w, h], Arc::clone(code)))
            })
            .collect();
        if candidates.is_empty() {
            return None;
        }
        // Reproduce the platform tie order independently of hash iteration.
        candidates.sort_unstable_by_key(|&([w, h], _)| {
            std::cmp::Reverse((u64::from(w) * u64::from(h), w, h))
        });
        let offers: Vec<_> = candidates
            .iter()
            .map(|&(size, ref entry)| {
                let calls = tiles(grid, size);
                Image {
                    bytes: entry.as_bytes().len(),
                    calls,
                    padding: calls * u128::from(size[0]) * u128::from(size[1])
                        - u128::from(grid[0]) * u128::from(grid[1]),
                }
            })
            .collect();
        let winner = self.model().focused("row", k.term()).choose_image(
            tiles(grid, step),
            k.root().descendants().count(),
            &offers,
        )?;
        let (size, entry) = candidates.swap_remove(winner);
        if std::env::var_os("PF_PATH_AUDIT").is_some() {
            eprintln!("IMAGE_HIT padded {grid:?} {size:?}");
        }
        Some((size, explicit(k, entry)))
    }

    /// Price compatible frame, AOT and ordinary JIT rows against a new
    /// compilation. Never hold a cache lock across user callbacks.
    ///
    /// # Errors
    /// Returns the search or emission error for a selected fresh build.
    pub fn rows(&self, k: &Kernel, shape: LatticeShape) -> Result<Linked, CompileError> {
        self.entry(k, shape, Request::Standalone(Stage::Rows))
    }

    /// Prepare both exact shapes under one policy. Keep a witness only
    /// within this pair, never across callers, models or capture bindings.
    /// An existing image still competes before a fresh emission.
    pub fn band_cover(
        &self,
        kernel: &Kernel,
        extent: [u32; 2],
        band: u32,
    ) -> Result<Option<(Linked, Option<Linked>)>, CompileError> {
        let [width, height] = extent;
        let tail = height % band;
        if height <= band || tail == 0 {
            return Ok(None);
        }
        let mut witness = None;
        let mut request = |h| {
            self.entry(
                kernel,
                LatticeShape::new([width, h]),
                Request::Band(&mut witness),
            )
        };
        let full = request(band)?;
        let short = request(tail)?;
        let only_short = if band.is_multiple_of(tail) {
            let added = if full.kernel.as_bytes() == short.kernel.as_bytes() {
                0
            } else {
                full.kernel.as_bytes().len()
            };
            let model = self.model().focused("band", kernel.term());
            model.prefer_short_bands(height / band + 1, height / tail, added)
        } else {
            false
        };
        if std::env::var_os("PF_PATH_AUDIT").is_some() {
            eprintln!("BAND_COVER {width} {height} {band} {tail} {only_short}");
        }
        Ok(Some((short, (!only_short).then_some(full))))
    }

    /// Profile the fresh build of an already extracted producer in the
    /// caller's slot order. The caller supplies the final linked expression,
    /// including its schedule prices through this frame. This is the same
    /// stage used by [`Self::extracted`] on a miss. It retains traffic and
    /// avoids both image reuse and a second round of expression selection.
    /// For source programs use [`Self::rows`] or [`crate::lattice::compile`].
    ///
    /// # Errors
    /// Propagates legalization and emission failures.
    pub fn profile_extracted(
        &self,
        selected: pixelflow_ir::Term<'_>,
        shape: LatticeShape,
    ) -> Result<emit::CompileResult, CompileError> {
        Cpu.scheduled_emit(selected, shape, self.model())
    }

    /// Reuse only code for an already selected expression. A miss emits
    /// the chosen witness directly, including for scheduled requests.
    ///
    /// # Errors
    /// Returns a target emission error.
    pub fn extracted(&self, k: &Kernel, shape: LatticeShape) -> Result<Linked, CompileError> {
        self.entry(k, shape, Request::Standalone(Stage::Extracted))
    }

    fn entry(
        &self,
        k: &Kernel,
        shape: LatticeShape,
        request: Request<'_>,
    ) -> Result<Linked, CompileError> {
        let (stage, band) = match request {
            Request::Standalone(stage) => (stage, None),
            Request::Band(witness) => (Stage::Rows, Some(witness)),
        };
        let id = (stage, plan(k, shape).key);
        let local = self.built.borrow().get(&id).cloned();
        let (aot, slot) = {
            let c = cache();
            let key = &id.1;
            let linked = match stage {
                Stage::Rows => c.linked.get(key).cloned(),
                Stage::Extracted => None,
            };
            (linked, c.entries.get(key).map(|e| Arc::clone(&e.entry)))
        };
        let jit = slot.and_then(|e| {
            let slot = match stage {
                Stage::Rows => &e.rows,
                Stage::Extracted => &e.extracted,
            };
            slot.0.lock().expect("poisoned row slot").clone()
        });
        let scope = match stage {
            Stage::Rows => "row",
            Stage::Extracted => "producer",
        };
        let mut candidates = Vec::new();
        for (kind, entry) in [("local", local), ("aot", aot), ("jit", jit)] {
            if let Some(code) = entry
                && !candidates.iter().any(|(_, e)| Arc::ptr_eq(e, &code))
            {
                candidates.push((kind, code));
            }
        }
        if !candidates.is_empty() {
            let offers: Vec<_> = candidates
                .iter()
                .map(|(_, code)| Image {
                    bytes: code.as_bytes().len(),
                    calls: 1,
                    padding: 0,
                })
                .collect();
            if let Some(winner) = self.model().focused(scope, k.term()).choose_image(
                1,
                k.root().descendants().count(),
                &offers,
            ) {
                let (kind, entry) = candidates.swap_remove(winner);
                if std::env::var_os("PF_PATH_AUDIT").is_some() {
                    eprintln!("IMAGE_HIT {kind} {scope} {:?}", shape.extent());
                }
                return Ok(explicit(k, entry));
            }
        }
        if std::env::var_os("PF_PATH_AUDIT").is_some() {
            eprintln!(
                "IMAGE_FRESH {scope} {:?} {}",
                shape.extent(),
                candidates.len()
            );
        }
        // Only cold platform builds publish into shared slots. A rejected
        // image must not silently return through a second cache lookup.
        let entry = if let Some(witness) = band {
            // A tail selected with its sibling has no standalone cache key.
            // Publish only standalone platform selections to the global slot.
            let global = self.model.is_none() && candidates.is_empty() && witness.is_none();
            let mut build = || {
                Cpu.compile_band(
                    k,
                    shape,
                    crate::jit_cache::Band {
                        model: self.model,
                        witness,
                    },
                )
                .map(Arc::new)
            };
            let code = if global {
                let owner = lookup(k, shape).kernel;
                owner.rows.get(|| {
                    let code = build()?;
                    owner.record(&code);
                    Ok(code)
                })?
            } else {
                build()?
            };
            explicit(k, code)
        } else {
            match (stage, self.model) {
                (Stage::Rows, None) if candidates.is_empty() => compile(k, shape)?,
                (Stage::Extracted, None) if candidates.is_empty() => compile_extracted(k, shape)?,
                (Stage::Rows, Some(model)) => {
                    explicit(k, Arc::new(Cpu.scheduled_rows(k, shape, model)?.code))
                }
                (Stage::Rows, None) => explicit(k, Arc::new(Cpu.compile_rows(k, shape)?.code)),
                (Stage::Extracted, _) => {
                    let model = self.model().focused(scope, k.term());
                    explicit(k, selected_rows(k, shape, &model)?)
                }
            }
        };
        self.built
            .borrow_mut()
            .insert(id, Arc::clone(&entry.kernel));
        Ok(entry)
    }

    /// A tile decision that produced no code is policy-specific. Only
    /// complete tile binaries are alternatives for another policy.
    ///
    /// # Errors
    /// Returns tile planning or emission errors.
    pub fn pixels(
        &self,
        k: &Kernel,
        shape: LatticeShape,
    ) -> Result<Linked<Option<Arc<PixelTile>>>, CompileError> {
        let key = plan(k, shape).key;
        let slot = cache().entries.get(&key).map(|e| Arc::clone(&e.entry));
        let image = slot
            .and_then(|e| e.pixels.0.lock().expect("poisoned pixel slot").clone())
            .flatten();
        let model = self.model().focused("tile", k.term());
        if let Some(tile) = image {
            let offer = Image {
                bytes: tile.code.as_bytes().len(),
                calls: 1,
                padding: 0,
            };
            if model
                .choose_image(1, k.root().descendants().count(), &[offer])
                .is_some()
            {
                if std::env::var_os("PF_PATH_AUDIT").is_some() {
                    eprintln!("IMAGE_HIT jit tile {:?}", shape.extent());
                }
                return Ok(explicit(k, Some(tile)));
            }
        } else if self.model.is_none() {
            return plan_pixels(k, shape);
        }
        let selected = selected_tile(k, shape, &model)?
            .map(|tile| tile.emit_with_schedule(&model).map(Arc::new))
            .transpose()?;
        Ok(explicit(k, selected))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelflow_ir::Uniform;
    use std::collections::BTreeSet;

    #[test]
    fn rebind_inputs_and_keep_selected_and_searched_entries_distinct() {
        let a = Uniform::new(1.25);
        let b = Uniform::new(9.75);
        let expression = |u: &Uniform| Kernel::x().mul(&u.kernel()).add(&Kernel::constant(49.125));
        let first = expression(&a);
        let second = expression(&b);
        let shape = LatticeShape::new([91, 13]);
        let seen = Arc::new(Mutex::new(BTreeSet::new()));
        let log = seen.clone();
        let model = SearchModel::default().observe(move |o| {
            log.lock().unwrap().insert(o.site.row());
        });
        let images = FrameImages::new(Some(&model));
        let rows = images.rows(&first, shape).unwrap();
        let selected = images.extracted(&first, shape).unwrap();
        assert!(!Arc::ptr_eq(&rows.kernel, &selected.kernel));
        seen.lock().unwrap().clear();
        let next = images.rows(&second, shape).unwrap();
        let next_selected = images.extracted(&second, shape).unwrap();
        assert!(Arc::ptr_eq(&rows.kernel, &next.kernel));
        assert!(Arc::ptr_eq(&selected.kernel, &next_selected.kernel));
        assert_eq!(rows.uniforms, [a.decl()]);
        assert_eq!(next.uniforms, [b.decl()]);
        assert_eq!(next_selected.uniforms, [b.decl()]);
        let visits = seen.lock().unwrap().clone();
        assert!(visits.contains("calls.materialize") && visits.contains("calls.reuse"));
        assert!(!visits.contains("costs.extraction.ready"));
        assert!(!visits.contains("allocation.vector_reserve"));
        let different_shape = images.rows(&second, LatticeShape::new([91, 12])).unwrap();
        assert!(!Arc::ptr_eq(&rows.kernel, &different_shape.kernel));
        let another_trial = FrameImages::new(Some(&model)).rows(&first, shape).unwrap();
        assert!(!Arc::ptr_eq(&rows.kernel, &another_trial.kernel));
    }

    #[test]
    fn toggling_one_cost_changes_the_warm_jit_decision_and_does_not_poison_the_slot() {
        let k = Kernel::x().add(&Kernel::constant(75.25)).sin();
        let shape = LatticeShape::new([83, 9]);
        let cached = compile(&k, shape).unwrap();
        let selected = compile_extracted(&k, shape).unwrap();
        let mut policy = SearchModel::default();
        for reuse in [true, false, true] {
            policy.calls.reuse.bytes = u32::from(!reuse);
            let actual = compile_with_schedule(&k, shape, &policy).unwrap();
            let emitted = compile_extracted_with_schedule(&k, shape, &policy).unwrap();
            assert_eq!(Arc::ptr_eq(&actual.kernel, &cached.kernel), reuse);
            assert_eq!(Arc::ptr_eq(&emitted.kernel, &selected.kernel), reuse);
        }
    }
}
