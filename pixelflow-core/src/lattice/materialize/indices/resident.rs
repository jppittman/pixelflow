//! Immutable snapshots on the absolute lattice of a pure producer.
//! Each reader contributes at most one history grid. Newly filled regions
//! become available immediately to subsequent readers of the same function.
use super::*;
use alloc::collections::BTreeMap;
use pixelflow_search::runtime::tiles::Persistent;

#[derive(Clone)]
pub(super) struct Origin {
    pub(super) code: Manifold,
    block: UniformBlock,
    args: Vec<(usize, Uniform)>,
}
impl Origin {
    pub(super) fn new(code: Manifold, params: &[Uniform]) -> Self {
        let args = params
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, u)| code.uniforms().contains(&u.decl()))
            .collect();
        Self {
            block: code.block(),
            code,
            args,
        }
    }
    fn read(&mut self, values: &[f32]) -> f32 {
        for &(i, u) in &self.args {
            self.block
                .set(u, values[i])
                .expect("bind coordinate origin");
        }
        self.code.with_uniforms(&self.block).eval_at(0., 0.)
    }
}

#[derive(Clone)]
pub(super) struct Key {
    offset: [i32; 2],
    captures: Vec<u32>,
}

#[derive(Clone)]
pub(super) struct Window {
    pub(super) group: usize,
    pub(super) slots: Vec<usize>,
    pub(super) origins: [Origin; 2],
    pub(super) last: Option<Key>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Layout {
    group: usize,
    slots: Vec<usize>,
    origins: [ProgramLayout; 2],
}

// Defaults not supplied by the frame remain part of the immutable
// identity. Dynamic slots instead contribute their bits on every bind.
#[derive(Eq, Ord, PartialEq, PartialOrd)]
struct Identity {
    shape: Vec<u8>,
    fixed: Vec<Option<u32>>,
}
#[derive(Default)]
pub(super) struct Families(BTreeMap<Identity, usize>);

impl Families {
    pub(super) fn prepare(
        &mut self,
        factor: &Persistent,
        params: &[Uniform],
        mut compile: impl FnMut(&Kernel) -> Manifold,
    ) -> Window {
        let h = factor.body.term().canonical();
        assert!(h.buffers.is_empty(), "resident key omits a resource");
        let mut slots = Vec::new();
        let fixed = h
            .uniforms
            .iter()
            .map(|decl| {
                if let Some(index) = params.iter().position(|p| p.identity() == decl.id) {
                    slots.push(index);
                    None
                } else {
                    Some(decl.default.expect("missing resident capture").to_bits())
                }
            })
            .collect();
        let identity = Identity {
            shape: h.key,
            fixed,
        };
        let next = self.0.len();
        let group = *self.0.entry(identity).or_insert(next);
        let origins = factor.origins.each_ref().map(|k| {
            assert!(
                !k.root().has_var() && k.buffers().is_empty(),
                "unproved cell origin"
            );
            Origin::new(compile(k), params)
        });
        Window {
            group,
            slots,
            origins,
            last: None,
        }
    }
}

impl Window {
    pub(super) fn layout(&self, params: &[Uniform]) -> Layout {
        Layout {
            group: self.group,
            slots: self.slots.clone(),
            origins: self
                .origins
                .each_ref()
                .map(|o| o.code.program_layout(params, &[])),
        }
    }

    // Integer labels in this range and every local address are exactly
    // representable. Larger translations retain ordinary spatial sampling.
    fn key(&mut self, values: &[f32], grid: [u32; 2]) -> Option<Key> {
        let mut offset = [0; 2];
        for (i, o) in self.origins.iter_mut().enumerate() {
            let x = o.read(values);
            let start = x as i32;
            let end = i64::from(start) + i64::from(grid[i]) - 1;
            if start as f32 != x || start < -(1 << 24) || end > 1 << 24 {
                return None;
            }
            offset[i] = start;
        }
        Some(Key {
            offset,
            captures: self.slots.iter().map(|&i| values[i].to_bits()).collect(),
        })
    }
}

struct Image {
    owner: usize,
    key: Key,
    grid: [u32; 2],
    data: Arc<Vec<f32>>,
}
impl Image {
    fn covers(&self, x: i32, y: i32) -> bool {
        let [u, v] = self.key.offset;
        (x - u).unsigned_abs() < self.grid[0]
            && x >= u
            && y >= v
            && (y - v).unsigned_abs() < self.grid[1]
    }
    fn at(&self, x: i32, y: i32) -> usize {
        assert!(self.covers(x, y));
        let [u, v] = self.key.offset;
        (y - v) as usize * self.grid[0] as usize + (x - u) as usize
    }
}
#[derive(Default)]
struct Usage {
    own: usize,
    other: usize,
}
impl Usage {
    fn hit(&mut self, owner: usize, src: &Image, n: usize) {
        if src.owner == owner {
            self.own += n
        } else {
            self.other += n
        }
    }
}

pub(super) struct History {
    images: Vec<Vec<Image>>,
    region: fn(usize, usize) -> PlaneRegion,
}
impl History {
    pub(super) fn before(tables: &Tables, region: fn(usize, usize) -> PlaneRegion) -> Self {
        let mut h = Self {
            images: Vec::new(),
            region,
        };
        for (i, p) in tables.0.iter().enumerate() {
            if let Some(w) = &p.resident {
                if h.images.len() <= w.group {
                    h.images.resize_with(w.group + 1, Vec::new)
                }
                if let Some(k) = w.last.as_ref() {
                    h.images[w.group].push(Image {
                        owner: i,
                        key: k.clone(),
                        grid: p.input.extent(),
                        data: p.samples.words.clone().expect("resident samples"),
                    });
                }
            }
        }
        h
    }

    // Return true iff at least one element needed a fresh evaluation.
    pub(super) fn fill(&mut self, i: usize, p: &mut Producer, values: &[f32]) -> bool {
        let grid = p.input.extent();
        let [width, height] = grid.map(|x| x as usize);
        let Some(window) = p.resident.as_mut() else {
            full(p, self.region);
            return true;
        };
        let Some(key) = window.key(values, grid) else {
            window.last = None;
            // Report the uncacheable binding. A spatial entry is still legal.
            std::eprintln!(
                "RESIDENT {:?} {width} {height} 0 0 0 0 {} 1",
                p.input.declaration().id,
                width * height
            );
            full(p, self.region);
            return true;
        };
        let group = window.group;
        window.last = Some(key.clone());
        let [x, y] = key.offset;
        let right = x + width as i32;
        let bottom = y + height as i32;
        let overlaps = |image: &&Image| {
            let [a, b] = image.key.offset;
            image.key.captures == key.captures
                && a < right
                && b < bottom
                && a + image.grid[0] as i32 > x
                && b + image.grid[1] as i32 > y
        };
        let mut used = Usage::default();
        let images = &mut self.images[group];
        let mut candidates = images.iter().filter(overlaps).peekable();
        if candidates.peek().is_none() {
            full(p, self.region);
        } else if let Some(image) = candidates
            .clone()
            .find(|r| r.grid == grid && r.key.offset == [x, y] && r.owner == i)
            .or_else(|| {
                candidates
                    .clone()
                    .find(|r| r.grid == grid && r.key.offset == [x, y])
            })
        {
            used.hit(i, image, width * height);
            p.samples.words = Some(image.data.clone());
        } else {
            // The original producer evaluates each missing local coordinate.
            // A partial row only runs scalar entries compiled during preparation.
            let code = p.code.with_uniforms(&p.block);
            let mut out = vec![0.; width * height];
            for (j, row) in out.chunks_exact_mut(width).enumerate() {
                let v = y + j as i32;
                if !candidates
                    .clone()
                    .any(|r| v >= r.key.offset[1] && v < r.key.offset[1] + r.grid[1] as i32)
                {
                    code.collapse_rows(PlaneRegion::at_index(width, 1, 0, j), row, width);
                    continue;
                }
                let mut at = 0;
                while at < width {
                    let u = x + at as i32;
                    if let Some(source) = candidates.clone().find(|r| r.covers(u, v)) {
                        let n = (width - at)
                            .min((source.key.offset[0] + source.grid[0] as i32 - u) as usize);
                        let start = source.at(u, v);
                        row[at..at + n].copy_from_slice(&source.data[start..start + n]);
                        used.hit(i, source, n);
                        at += n;
                    } else {
                        row[at] = code.eval_at(at as f32, j as f32);
                        at += 1;
                    }
                }
            }
            p.samples.words = Some(Arc::new(out));
        }
        let misses = width * height - used.own - used.other;
        if *TRACE {
            std::eprintln!(
                "RESIDENT {:?} {width} {height} {x} {y} {} {} {misses} 0",
                p.input.declaration().id,
                used.own,
                used.other
            );
        }
        if misses != 0 || used.other != 0 {
            images.push(Image {
                owner: i,
                key,
                grid,
                data: p.samples.buffer().clone(),
            });
        }
        misses != 0
    }
}

fn full(p: &mut Producer, region: fn(usize, usize) -> PlaneRegion) {
    let [w, h] = p.input.extent().map(|v| v as usize);
    let region = region(w, h);
    p.code.with_uniforms(&p.block).collapse_rows(
        region,
        Arc::make_mut(p.samples.buffer()).as_mut_slice(),
        w,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_and_signed_origins_keep_only_compatible_capture_values() {
        let a = Uniform::new(0.);
        let b = Uniform::new(0.);
        let gain = Uniform::new(0.);
        let size = [7, 3];
        let args = [a, b, gain];
        let f = |x: Kernel| {
            x.add(&Kernel::y().mul(&Kernel::constant(100.)))
                .add(&gain.kernel())
        };
        let mut d = Decisions::default();
        let [u, v] = [a, b].map(|arg| {
            let slot = DiscreteParam::new(size);
            let origin = arg.kernel().floor();
            let body = f(Kernel::x().add(&origin));
            d.indices.push((slot.declaration(), body));
            d.persistent.insert(
                slot.declaration().id,
                Persistent {
                    body: f(Kernel::x()),
                    origins: [origin, Kernel::constant(0.)],
                },
            );
            slot.nearest()
        });
        let mut plan = Tables::compile_with_search(&u.add(&v), &d, &args);
        let first = plan.bind(&[-3., -3., 10.]);
        assert!(
            core::ptr::eq(first[0].binding().1, first[1].binding().1),
            "same absolute query should share data"
        );
        let again = plan.bind(&[-2., -1., 10.]);
        let moved = plan.bind(&[-2., -1., 20.]);
        let missed = plan.bind(&[-100., 20., 5.]);
        for (frames, offsets, uniform) in [
            (&first, [-3., -3.], 10.),
            (&again, [-2., -1.], 10.),
            (&moved, [-2., -1.], 20.),
            (&missed, [-100., 20.], 5.),
        ] {
            for (frame, bias) in frames.iter().zip(offsets) {
                for (i, x) in frame.binding().1.iter().enumerate() {
                    assert_eq!(*x, (i % 7 + i / 7 * 100) as f32 + bias + uniform);
                }
            }
        }
    }
}
