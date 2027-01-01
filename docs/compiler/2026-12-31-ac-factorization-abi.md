# AC Factorization in the KernelRef ABI

**2026-12-31 · Denotational design (Abbott → Elliott → Pike).**

[Denotation](../DENOTATION.md) ·
[Compile ahead of time, schedule at run time](2026-12-26-compile-ahead-schedule-at-runtime.md) ·
[KernelRef ABI](2026-12-26-kernel-ref-abi.md) ·
[Expression cost is a matrix](2026-12-22-expression-cost-is-a-matrix.md) ·
[Linker module intent](../../pixelflow/src/codegen/linker/intent.md)

## Motivation

> "If I have two nested kernels and one is over `x, y` and the other is over `x, y`, is it smart enough to lift the `x`-only dependencies out of the child without inlining? Each kernel needs to keep that factorization so that when another kernel goes to call it, you can preserve the lifts across calls."

Today, a linked kernel unit's contract carries only its output dependency summary (`variance` and `[X, Y]` cofactors) and a flat operation matrix. Inside the process-global kernel store, `Factors` identifies projection-change boundaries for a single live kernel, but:

1. It is process-local and absent from the KernelRef ABI and `.pixelflow` metadata, so opaque `.o`/`.so` units expose no hoistable structure at all.
2. It stops at `Ref`/`Apply` boundaries: when an `XY` parent calls an `XY` child without inlining, the parent sees only that the child's *output* varies in `XY`, and cannot see or lift the child's `X`-only (or `Y`-only, or frame-constant) work.
3. Because the parent's contract does not preserve the child's lifted cuts, a grandparent calling the parent loses the lift unless every intermediate layer is inlined.

This document specifies **Ashenhurst–Curtis (AC) Factorization** as a first-class, composable, wire-serialized field of the KernelRef ABI, separated into **Stage 1** (ABI record, automatic extraction, wire codec, transitive pullback & composition without inlining, and `LinkOracle`/`RefContract` pricing) and **Stage 2** (separate native entry points per cut and seam calling convention in codegen).

---

## Pass 1 — Abbott: The Problem in Plain English

A picture or field is described as a kernel over two spatial coordinates — column and row — together with frame-constant parameters (uniforms). Kernels compose by calling one another. A caller may pass its own coordinates straight through to a callee (an identity warp), swap them (a transpose warp), fix one to a constant (a projection warp), or combine them into a coupled expression such as column plus row (a shear or nonlinear warp).

When a kernel's final result depends on both column and row, parts of the computation inside it often depend on strictly fewer coordinates: some subexpressions depend only on uniforms (frame-constant), some depend only on the column (column-only), and some depend only on the row (row-only).

In an Ashenhurst–Curtis decomposition, a function over a set of inputs is split into **cuts** (or **stages**) and a **residual combiner**:

- Each **cut** evaluates a tuple of intermediate values from a strict subset of the kernel's spatial coordinates — its **bound set** — together with uniforms.
- Those intermediate values cross the boundary as an **intermediate wire record**: a non-empty, fixed-arity tuple of typed scalar values (real, integer, or mask).
- The **residual combiner** consumes the intermediate wire records together with the remaining coordinates (the **free set**) to produce the kernel's final output.

When a parent kernel calls a child kernel without opening or inlining the child's body, the parent still needs to hoist the child's column-only, row-only, and frame-constant cuts out of the parent's pixel loop. To make that possible across a link boundary, every compiled kernel publishes its **factorization** — the set of cuts it exposes, each with its bound set, its intermediate wire record shape, and the work belonging to it.

When the parent calls the child through a coordinate warp, each cut of the child is **pulled back** through the warp by replacing each coordinate axis the cut reads with the coordinate axes that the warp's corresponding argument depends on:

- Under an identity warp `(column, row)`, a column-only cut stays column-only and a row-only cut stays row-only.
- Under a transpose warp `(row, column)`, a column-only cut becomes row-only and a row-only cut becomes column-only.
- Under a constant-column warp `(uniform, row)`, a column-only cut becomes frame-constant.
- Under a coupled warp `(column + row, row)`, a column-only cut now depends on both column and row; it can no longer be hoisted out of the pixel loop and **merges into the residual**.
- A frame-constant cut stays frame-constant under every warp.

When the parent itself is packaged as a linkable unit, it **composes** its own local cuts with the pulled-back cuts of every child it calls, merging cuts that share the same bound set into one flat factorization for the parent. A grandparent calling the parent then pulls back the parent's factorization by the exact same rule, preserving lifts across arbitrary nesting depth without inlining any layer.

A kernel whose output is already constant, or whose body has no subexpressions strictly narrower than its output and no hoistable child cuts, has an **empty factorization** — zero cuts, with all work in the residual.

### Glossary

| Term | Category | Plain-English Meaning |
|---|---|---|
| Kernel | Noun | A pure function of spatial coordinates (column, row) and uniforms producing a scalar or record. |
| Spatial axis | Noun | One coordinate of the 2D lattice: column or row. |
| Bound set | Noun | The subset of spatial axes a cut depends on (empty, column-only, or row-only). |
| Free set | Noun | The remaining spatial axes consumed only by the residual combiner. |
| Cut (stage) | Noun | A hoistable sub-computation over a strict bound set, producing an intermediate wire record and owning a multiset of operations. |
| Wire record | Noun | Non-empty ordered tuple of scalar field sorts (real, integer, mask) crossing from a cut into a broader scope. |
| Residual combiner | Noun | The remaining computation of a kernel that consumes cut wire records and free coordinates to produce the kernel's output. |
| Factorization | Noun | The canonical set of cuts exposed by a kernel (at most one per strict spatial bound set). |
| Coordinate warp | Noun | A pair of caller expressions supplying the callee's column and row arguments at a call site. |
| Pullback | Verb | Transport a cut or factorization backward through a coordinate warp, reclassifying each cut's bound set and merging any cut that reaches the caller's output scope into the residual. |
| Compose | Verb | Combine a parent's local cuts with the pulled-back cuts of its callees into the parent's own canonical factorization. |
| Price | Verb | Compute the total work of calling a factored kernel on a lattice of given extents by charging each surviving cut at its bound set's visit count (plus wire transfer) and the residual at the call's output visit count. |

### Invariants

1. **Strictness:** Every cut's bound set is a strict subset of the kernel's spatial output dependencies (`∅`, `{X}`, or `{Y}`, and strictly narrower than the output).
2. **Closure over binders:** No cut ever depends on an open reduction (fold) index.
3. **Non-emptiness:** Every cut produces at least one wire field; an empty wire record is never a cut.
4. **Canonicity:** A factorization has at most one cut per distinct bound set, ordered canonically (`∅ < {X} < {Y}`).
5. **Exactness:** Evaluating the cuts and feeding their wire records into the residual produces bit-for-bit the same output as evaluating the unfactored kernel.
6. **Residual collapse:** Any cut whose pulled-back bound set is no longer strictly narrower than the enclosing scope ceases to be a cut and merges its operations into the enclosing scope's residual.
7. **No dead ABI fields:** Every field carried in the ABI has an active reader in Stage 1 and a perturbation test that fails if the field is altered.

---

## Pass 2 — Elliott: Denotation and Algebraic Laws

Let the spatial coordinate set be $\mathcal{A} = \{X, Y\}$, and let $\mathcal{B} = \mathcal{P}(\mathcal{A}) = \{\emptyset, \{X\}, \{Y\}, \{X, Y\}\}$ be the 4-element Boolean lattice of spatial bound sets, ordered by $\subseteq$ with join $\cup$, meet $\cap$, and total canonical order $\emptyset < \{X\} < \{Y\} < \{X, Y\}$.

For a lattice of extent $(W, H) \in (\mathbb{N}^+)^2$, the column multiplicity upper bound (visit count) of a bound set $B \in \mathcal{B}$ is:

$$\operatorname{evals}_{W,H}(\emptyset) = 1, \quad \operatorname{evals}_{W,H}(\{X\}) = W, \quad \operatorname{evals}_{W,H}(\{Y\}) = H, \quad \operatorname{evals}_{W,H}(\{X, Y\}) = W \cdot H$$

### Meanings $\mu$

| Type | Mathematical Meaning $\mu$ |
|---|---|
| `CutOpCount` | A pair $(o, n) \in \text{OpKind} \times \mathbb{N}_{128}$ with $n > 0$: multiplicity $n$ of operation $o$. |
| `FactorCut` | A triple $(B, \vec{\tau}, M_B)$ where $B \in \{\emptyset, \{X\}, \{Y\}\}$ is a strict spatial bound set, $\vec{\tau} \in \text{FieldSort}^+$ is a non-empty wire record type, and $M_B : \text{OpKind} \to \mathbb{N}_{128}$ is the multiset of operations lifted to $B$. Semantically, a cut denotes a pure stage $h_B : D_B \times U \to \prod_{j} \llbracket \tau_j \rrbracket$. |
| `Factorization` | A finite map $\Phi : \mathcal{B}_{\text{strict}} \rightharpoonup \text{FactorCut}$ (where $\mathcal{B}_{\text{strict}} = \{\emptyset, \{X\}, \{Y\}\}$), represented canonically as a sorted list of at most 3 cuts in $\emptyset < \{X\} < \{Y\}$ order. For a kernel $k$ with output variance $V_k \in \mathcal{B}$, $\operatorname{dom}(\Phi) \subseteq \{B \in \mathcal{B} \mid B \subsetneq V_k\}$. |
| `Pullback` | For a coordinate warp $w = (w_X, w_Y) \in \mathcal{B}^2$, the lattice homomorphism $w^* : \mathcal{B} \to \mathcal{B}$ defined by $w^*(B) = \bigcup_{a \in B} w_a$. Lifted to factorizations at target scope $V_{\text{out}} \in \mathcal{B}$: $$w^*_{V_{\text{out}}}(\Phi)(B') = \bigoplus_{\substack{B \in \operatorname{dom}(\Phi) \\ w^*(B) = B'}} \Phi(B) \quad \text{for } B' \subsetneq V_{\text{out}}, \; B' \neq \{X, Y\}$$ where $\oplus$ concatenates wire records and sums operation multisets. Cuts with $w^*(B) \not\subsetneq V_{\text{out}}$ (in particular $w^*(B) = \{X, Y\}$) drop out of $\Phi$ and merge into the residual. |
| `ComposedFactorization` | The commutative monoid join $(\Phi_1 \oplus \Phi_2)$ on `Factorization`, with identity $\Phi_\emptyset = \emptyset$: for each $B \in \mathcal{B}_{\text{strict}}$, $(\Phi_1 \oplus \Phi_2)(B)$ merges $\Phi_1(B)$ and $\Phi_2(B)$ by concatenating wire records and adding operation counts. |

### Algebraic Laws

Every law below corresponds directly to unit and property tests in Stage 1.

1. **L1 — Soundness (Bit-for-Bit Equivalence):**
   For every kernel $k$ with factorization $\Phi = \{h_B\}_{B \in \operatorname{dom}(\Phi)}$ and residual $g$:
   $$\forall (x, y) \in D, \; u \in U: \quad g\big(\{h_B(\pi_B(x, y), u)\}_{B \in \operatorname{dom}(\Phi)}, x, y, u\big) = \llbracket k \rrbracket(x, y, u)$$
   bit-for-bit on every lane. Factoring moves *when* subexpressions are evaluated; it never alters arithmetic or rounding.

2. **L2 — Pullback Homomorphism (Functoriality):**
   For any warps $w_1, w_2 \in \mathcal{B}^2$ and bound set $B \in \mathcal{B}$:
   - **Identity:** $\operatorname{id}^*(B) = B$ where $\operatorname{id} = (\{X\}, \{Y\})$, so $\operatorname{id}^*_{V_k}(\Phi) = \Phi$.
   - **Transpose involution:** $\operatorname{swap}^*(\operatorname{swap}^*(\Phi)) = \Phi$ where $\operatorname{swap} = (\{Y\}, \{X\})$. Specifically:
     - $\operatorname{swap}^*(\{X\}) = \{Y\}$, $\operatorname{swap}^*(\{Y\}) = \{X\}$, $\operatorname{swap}^*(\emptyset) = \emptyset$.
   - **Constant projection:** $(\emptyset, \{Y\})^*(\{X\}) = \emptyset$ (hoists an `X`-only cut to frame-constant).
   - **Coupled collapse:** $(\{X, Y\}, \{Y\})^*(\{X\}) = \{X, Y\}$, which is not strictly smaller than $\{X, Y\}$ and therefore merges into the residual (dropped from `cuts`).
   - **Composition of warps:** $(w_2 \circ w_1)^*(B) = w_2^*(w_1^*(B))$ (contravariance of pullback).

3. **L3 — Associativity & Transitive Composition (No-Inlining Preservation):**
   $(\text{Factorization}, \oplus, \Phi_\emptyset)$ is a commutative monoid:
   - $\Phi \oplus \Phi_\emptyset = \Phi_\emptyset \oplus \Phi = \Phi$
   - $(\Phi_1 \oplus \Phi_2) \oplus \Phi_3 = \Phi_1 \oplus (\Phi_2 \oplus \Phi_3)$
   - $\Phi_1 \oplus \Phi_2$ and $\Phi_2 \oplus \Phi_1$ have identical bound sets, total wire widths, and operation multisets (wire field order follows canonical parent-then-child traversal order).
   - **Transitive nesting:** If child $C$ has factorization $\Phi_C$, parent $P$ calls $C$ at warp $w_1$ producing $\Phi_P = \Phi_{P,\text{local}} \oplus w_1^*(\Phi_C)$, and grandparent $G$ calls $P$ at warp $w_2$ producing $\Phi_G = \Phi_{G,\text{local}} \oplus w_2^*(\Phi_P)$, then $C$'s cuts survive in $\Phi_G$ at bound set $(w_2 \circ w_1)^*(B)$ whenever $(w_2 \circ w_1)^*(B) \subsetneq V_G$ — without inlining either $C$ or $P$.

4. **L4 — Empty & Degenerate Cases:**
   - Constant/uniform kernel ($V_k = \emptyset$): $\Phi = \emptyset$ (no $B \subsetneq \emptyset$).
   - Pure `X`-only kernel with no uniform subexpressions (e.g. $\sin(x)$): $\Phi = \emptyset$.
   - Pure `X`-only kernel *with* a uniform subexpression (e.g. $\sin(x) + \exp(u)$): $\Phi$ has a single `CONST` cut for $\exp(u)$, because $\emptyset \subsetneq \{X\}$.
   - Coupled `XY` kernel with no hoistable subexpressions (e.g. $\sin(x + y)$): $\Phi = \emptyset$.
   - Leaf-only `XY` kernel (e.g. $x + y$): bare coordinate/constant leaves are not cuts, so $\Phi = \emptyset$.

5. **L5 — Operation Conservation:**
   For every kernel $k$ whose `Contract` carries both `cost_matrix` ($M$) and `factorization` ($\Phi$):
   $$\forall B \in \operatorname{dom}(\Phi), \; \forall o \in \text{OpKind}: \quad \Phi(B).\text{ops}[o] \le M[B, o]$$
   Every operation attributed to a cut at $B$ is accounted for in $M[B, \cdot]$, never double-counted across cuts, and the residual operation count is $M_{\text{res}} = M - \sum_{B \in \operatorname{dom}(\Phi)} \Phi(B).\text{ops}$.

6. **L6 — Pricing Monotonicity (Reader Contract):**
   For a contracted call at warp $w$ with output scope $V = w^*(V_k)$ on lattice shape $(W, H)$, op weights $c$, and per-scalar wire-transfer cost $\gamma_{\text{wire}}$ (store at $B'$ + load at $V$):
   $$\text{Work}(k, w, W, H) = \underbrace{\operatorname{evals}_{W,H}(V) \cdot \langle M_{\text{res}}(w), c \rangle}_{\text{residual}} + \sum_{B' \in \operatorname{dom}(w^*_V(\Phi))} \Big(\underbrace{\operatorname{evals}_{W,H}(B') \cdot \langle \Phi'(B').\text{ops}, c \rangle}_{\text{hoisted cut work}} + \underbrace{|\Phi'(B').\vec{\tau}| \cdot \gamma_{\text{wire}}(B', V, W, H)}_{\text{wire transfer}}\Big)$$
   where $\gamma_{\text{wire}}(B', V, W, H) = \operatorname{evals}_{W,H}(B') + \operatorname{evals}_{W,H}(V)$ (one store per cut sample, one load per residual sample).
   - Clearing $\Phi$ to $\emptyset$ (making an opaque unit unfactored) moves all cut ops into $M_{\text{res}}$, raising their frequency from $\operatorname{evals}(B')$ to $\operatorname{evals}(V)$.
   - Perturbing any cut's `bound_set`, `wire_fields`, or `ops` strictly changes $\text{Work}$ in the direction predicted by the equation above.

### What Is Not a Concept (Stage 1)

- **Not a SIMD lane or vector width:** wire records name scalar `FieldSort`s (`Real`, `Int`, `Mask`), never lane counts.
- **Not a separate native entry point per cut:** entry-point emission and seam register/slot allocation belong to Stage 2.
- **Not an e-graph or search state:** `Factorization` is pure data over the extracted/linked term and child contracts.
- **Not an arbitrary cut ID:** because `Factorization` is canonical with at most one cut per strict bound set $B \in \{\emptyset, \{X\}, \{Y\}\}$, `bound_set` itself uniquely identifies the cut. Carrying an extra `cut_id` field with no Stage 1 reader would violate the no-dead-fields rule.

### 64-Bit Control Plane Audit

Per `AGENTS.md`, every control-plane count, index, or bitmask describing the program is 64-bit:

| Field | Type | Width / Justification |
|---|---|---|
| `FactorCut::bound_set` | `Variance` | `u64` bitmask (64-bit control plane). |
| `FactorCut::wire_fields` length on wire | `u64` | 64-bit control plane count. |
| `FactorCut::ops` length on wire | `u64` | 64-bit control plane count. |
| `Factorization::cuts` length on wire | `u64` | 64-bit control plane count. |
| `CutOpCount::count` | `u128` | Matches `OperationMatrix` / `CostMatrixEntry::count`. |
| `RefCut::wire_width` | `u64` | 64-bit control plane count. |
| `FieldSort` / `OpKind` wire tag | `u8` | Fixed enum/opcode discriminant (ISA/format-dictated). |

### No-Dead-Fields Audit (§8 of `2026-12-26-compile-ahead-schedule-at-runtime.md`)

Every field added to the ABI in Stage 1 has a named reader and a perturbation test:

| ABI Field | Named Stage 1 Readers | Perturbation Test |
|---|---|---|
| `FactorCut::bound_set` | `Factorization::pullback`, `Factorization::compose`, `RefContract::factored_work` (via `applications.rs`), `decode_metadata` | Perturb `X` → `Y` or drop to `COORDS`: changes `pullback` bound set and shifts priced work between `W`, `H`, and `W*H`. |
| `FactorCut::wire_fields` | `Factorization::compose`, `RefContract::factored_work` (wire transfer cost via `wire_width`), `decode_metadata` | Perturb 1 `Real` → 8 `Real`s: increases `factored_work` by `7 * (evals(B') + evals(V))`; invalid `FieldSort` tag fails decode. |
| `FactorCut::ops` | `Factorization::compose`, `RefContract::factored_work` (hoisted vs. residual op split), `decode_metadata` | Perturb `Sin` count `1` → `10`: increases cut work by `9 * evals(B') * cost(Sin)` and decreases residual credit; overflow or unknown opcode fails decode. |
| `FLAG_HAS_FACTORIZATION` (`1 << 2`) | `loader.rs` (`validate_and_decode_manifest`), `dynamic_link.rs` (`validate_static_unit`), `object.rs` (`emit_object`) | Clear/set flag in disagreement with `!contract.factorization.is_empty()`: rejected with `LinkerError::InvalidNativeImpl`. |

---

## Pass 3 — Pike: Exact Rust Types, Wire Codec, and Stage 1 Split

### 3.1 `pixelflow/src/codegen/linker/v1alpha1.rs`

#### ABI Version Bump: `v1alpha4` → `v1alpha5`

Adding `factorization` to `Contract` changes the `.pixelflow` metadata binary layout. Per the module's release-switch versioning contract, `ABI_VERSION` bumps from `v1alpha4` to `v1alpha5` so older `v1alpha4` artifacts are refused loudly with `LinkerError::VersionMismatch`:

```rust
pub const ABI_VERSION: AbiVersion = AbiVersion {
    major: 1,
    stage: AbiStage::Alpha(5),
};
pub const MANIFEST_SYMBOL: &str = "pixelflow_manifest_v1alpha5";
pub const FLAG_HAS_FACTORIZATION: u32 = 1 << 2;
```

#### Data Structures

```rust
/// One non-zero `(op, count)` entry inside a [`FactorCut`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CutOpCount {
    /// Operation kind lifted into this cut.
    pub op: OpKind,
    /// Exact multiplicity of `op` in this cut (matching [`OperationMatrix`]).
    pub count: u128,
}

/// One canonical Ashenhurst–Curtis cut in a kernel's [`Factorization`].
///
/// Represents all hoistable work at a strict spatial `bound_set`
/// (`CONST`, `X`, or `Y`), crossing into broader scopes through a non-empty
/// intermediate wire record (`wire_fields`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FactorCut {
    /// Strict spatial bound set (`CONST`, `X`, or `Y`).
    pub bound_set: Variance,
    /// Non-empty tuple of scalar sorts carried across the cut seam.
    pub wire_fields: Vec<FieldSort>,
    /// Non-zero operations owned by this cut, in canonical `OpKind` order.
    pub ops: Vec<CutOpCount>,
}

/// Canonical Ashenhurst–Curtis spatial factorization carried on a [`Contract`].
///
/// Holds at most one [`FactorCut`] per strict spatial bound set in canonical
/// order (`CONST < X < Y`). Empty for constant kernels, pure single-axis
/// kernels with no uniform subexpressions, and kernels with no hoistable cuts.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Factorization {
    /// Canonical cuts sorted by `bound_set` (`CONST`, then `X`, then `Y`).
    pub cuts: Vec<FactorCut>,
}
```

Add `pub factorization: Factorization` to `Contract`:

```rust
pub struct Contract {
    pub portable_key: PortableKey,
    pub signature: KernelSignature,
    pub dependencies: DependencySummary,
    pub cost_matrix: Option<CostMatrix>,
    pub factorization: Factorization,
    pub assumptions: AlgebraicAssumptions,
}
```

#### Core Methods on `Factorization` and `Contract`

```rust
impl Factorization {
    /// Empty factorization (zero cuts; all work lives in the residual).
    #[must_use]
    pub const fn empty() -> Self {
        Self { cuts: Vec::new() }
    }

    /// True when no hoistable cuts are exposed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cuts.is_empty()
    }

    /// Look up the cut for a specific strict spatial `bound_set`.
    #[must_use]
    pub fn cut(&self, bound_set: Variance) -> Option<&FactorCut>;

    /// Pull back all cuts through a coordinate warp `[wx, wy]` into a caller
    /// whose output scope is `caller_scope`.
    ///
    /// Each cut `c` maps to `b' = c.bound_set.pullback(warp)`. Cuts where `b'`
    /// is still a strict spatial subset of `caller_scope` (`b' != caller_scope`,
    /// `b' != Variance::COORDS`, `!b'.depends_on_binder()`) are retained and
    /// merged by `b'`; all others collapse into the caller's residual.
    #[must_use]
    pub fn pullback(&self, warp: [Variance; 2], caller_scope: Variance) -> Self;

    /// Merge two factorizations pointwise by `bound_set` (concatenating wire
    /// records and summing operation counts), preserving canonical order.
    #[must_use]
    pub fn compose(&self, other: &Self) -> Self;

    /// Extract the AC factorization of `term`, recursively deriving child
    /// contracts for nested `Ref`/`Apply` nodes.
    #[must_use]
    pub fn from_term(term: Term<'_>) -> Self;

    /// Extract the AC factorization of `term` using `child_contract` to supply
    /// each callee's [`Contract`] across `Ref`/`Apply` **without inlining**.
    ///
    /// `trips` assigns fold trip counts (defaulting to `DEFAULT_UNKNOWN_TRIPS`
    /// in [`Self::from_term`]).
    #[must_use]
    pub fn from_term_with_contracts(
        term: Term<'_>,
        child_contract: impl FnMut(&crate::ir::KernelRef) -> Option<Contract>,
        trips: impl FnMut(FoldHeader) -> u64,
    ) -> Self;
}
```

And on `Contract`:

```rust
impl Contract {
    /// Derive a complete [`Contract`] from `term`, resolving nested `Ref`/`Apply`
    /// callees through `child_contract` without inlining their bodies.
    #[must_use]
    pub fn from_term_with_contracts(
        term: Term<'_>,
        child_contract: impl FnMut(&crate::ir::KernelRef) -> Option<Contract>,
    ) -> Self;
}
```

`Contract::from_term(term)` delegates to `from_term_with_contracts` with `|r| Some(Self::from_kernel(r.kernel()))`, and `Contract::from_term_with_ref_key` computes `factorization` via `Factorization::from_term(term)`.

#### Extraction & No-Inlining Composition Algorithm (`Factorization::from_term_with_contracts`)

1. **Guard:** Compute `scopes = variance::table(dag)` and `out = scopes[root]`. If `term.has_precision()`, `root.free_index().is_some()`, `!out.without(Variance::COORDS).is_const()`, or `out == Variance::CONST`, return `Factorization::empty()`.
2. **Top-down liveness & local boundary discovery** (single reverse pass over `dag`, generalizing `Factors::of` in `pixelflow/src/ir/store.rs`):
   - `live[root] = true`.
   - For each live node `n`:
     - Skip children of empty `Reduce` folds (`KnownRange::is_empty`).
     - For `Apply(k)`, consult `child_contract(k)`'s `dependencies.cofactors` (falling back to `k.variance()`) and skip unused warp arguments.
     - For each live child `c` of `n`: mark `live[c] = true`. If `scopes[c] != scopes[n]`, `scopes[c] != out`, `!scopes[c].depends_on_binder()`, `scopes[c].without(Variance::COORDS).is_const()`, `c.free_index().is_none()`, and `(!c.is_leaf() || matches!(c.get(), ExprData::Ref(_)))`, mark `boundary[c] = true`.
3. **Accumulate cuts by `bound_set` (`CONST`, `X`, `Y`)**:
   - **Local boundary nodes:** For each `c` with `boundary[c] == true`, append its inferred `FieldSort`(s) (via `Sorts::range`) to `wire_fields[scopes[c]]`.
   - **Local operations:** For each live node `n` with `v = scopes[n]`:
     - If `n` is a non-`Ref`, non-`Apply` node (including `Reduce` folds whose own ops are weighted by `trips`), and `v` has a cut (`v != out && v != Variance::COORDS && !v.depends_on_binder()`) and `n` feeds at least one boundary at `v`, add `n`'s op count to `ops[v]`.
   - **Nested `Ref(k)` and `Apply(k, wx, wy)` without inlining:**
     - Let `warp = [Variance::X, Variance::Y]` for `Ref(k)`, or `[scopes[wx], scopes[wy]]` for `Apply(k)`.
     - Let `call_scope = scopes[n]`.
     - Look up `child = child_contract(k)`. If present:
       1. Pull back `child.factorization` through `warp` against `call_scope`: every surviving pulled-back cut `c'` has `c'.bound_set < call_scope <= out`, so merge `c'` into parent's cut at `c'.bound_set`.
       2. If `boundary[n]` is true (meaning `call_scope < out`, e.g., a pure `X`-only child called in an `XY` parent): compute `child`'s residual ops (its `cost_matrix` pulled back through `warp` minus the ops of the cuts hoisted in step 1) and add them to parent's cut at `call_scope`! (The wire field(s) for `n` were already added as a local boundary node.)
       3. If `boundary[n]` is false (`call_scope == out`): `child`'s residual stays in parent's residual, while `child`'s hoisted cuts from step 1 live in parent's `cuts`!
4. **Canonicalize:** Drop any bucket with empty `wire_fields`, sort each cut's `ops` by `OpKind` order, and emit `cuts` in `CONST < X < Y` order.

### 3.2 `pixelflow/src/codegen/linker/object.rs` (Wire Codec & Validation)

In `encode_metadata_with_version`, immediately after `Option<CostMatrix>` (and before `Option<entry_name>`):

```text
factorization:
  cut_count: u64 (LE, must be <= 3)
  repeat cut_count times:
    bound_set:        u64 (LE, Variance bits; must be strictly in {CONST, X, Y}, strictly ascending)
    wire_field_count: u64 (LE, must be >= 1)
    wire_fields:      [u8; wire_field_count]  (0 = Real, 1 = Int, 2 = Mask)
    op_count:         u64 (LE)
    ops:              repeat op_count times:
                        op_code: u8  (OpKind::marshal)
                        count:   u128 (LE, must be > 0, no overflow)
```

In `decode_metadata`, validate strictly (returning `LinkerError::InvalidWireIr` on any violation, never panicking):

1. `cut_count <= 3`.
2. Each `bound_set` has no bits outside `Variance::COORDS`, is not `Variance::COORDS`, is strictly narrower than `dependencies.variance` (`bound_set != dependencies.variance && bound_set.without(dependencies.variance).is_const()`), and is strictly greater than the previous cut's `bound_set` in canonical order (`CONST < X < Y`).
3. `wire_field_count >= 1` (capped sensibly before `Vec::with_capacity` to prevent OOM on untrusted bytes) and every tag is in `0..=2`.
4. Every `op_code` unmarshals to a valid `OpKind`, `count > 0`, and summing into a validation `OpMap<u128>` does not overflow.
5. If `cost_matrix` is `Some(cm)`, validate that for every cut `c` and `(op, count)` in `c.ops`, `count <= cm_matrix.row(c.bound_set)[op]` (enforcing Law L5 on untrusted wire bytes).

In `emit_object`, set `flags |= FLAG_HAS_FACTORIZATION` iff `!unit.contract.factorization.is_empty()`.
In `loader.rs` and `dynamic_link.rs`, check `(flags & FLAG_HAS_FACTORIZATION != 0) == !contract.factorization.is_empty()`, matching `FLAG_HAS_IR_BODY` and `FLAG_HAS_COST_MATRIX`.

### 3.3 `pixelflow/src/search/runtime/tiles/invocation.rs`, `dynamic_link.rs`, and `applications.rs`

To preserve the crate layering (`search` does not import `codegen`), `invocation.rs` carries a lightweight `RefFactorization`:

```rust
/// One hoisted spatial cut on a [`RefContract`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefCut {
    /// Strict spatial bound set (`CONST`, `X`, or `Y`).
    pub bound_set: Variance,
    /// Number of scalar wire fields crossing this cut's seam (`>= 1`).
    pub wire_width: u64,
    /// Operations lifted into this cut.
    pub ops: crate::ir::kind::OpMap<u128>,
}

/// Spatial factorization carried on a [`RefContract`] for O(1) hoisted call pricing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RefFactorization {
    /// Canonical cuts in `CONST < X < Y` order.
    pub cuts: Vec<RefCut>,
}
```

Add `pub factorization: RefFactorization` to `RefContract`, with:

- `RefFactorization::pullback(&self, actual: [Variance; 2], scope: Variance) -> RefFactorization`
- `RefContract::factored_work(&self, actual: [Variance; 2], shape: LatticeShape, costs: &CostModel) -> u128`:
  1. Compute `scope = self.pullback_variance(actual)` and `pulled = self.factorization.pullback(actual, scope)`.
  2. Subtract each surviving `cut` (before pullback, or via original cut attribution) from `self.operations` to obtain residual ops `residual_ops` (clamped at 0 via `saturating_sub`).
  3. Price `residual_ops` at `shape.evals(scope)`.
  4. For each surviving `cut` in `pulled.cuts`, add:
     - `shape.evals(cut.bound_set) * sum(cut.ops[op] * costs.cost(op))`, plus
     - `u128::from(cut.wire_width) * (u128::from(shape.evals(cut.bound_set)) + u128::from(shape.evals(scope)))` (wire write at cut frequency + wire read at residual frequency).
  5. Return the total work.

In `dynamic_link.rs`'s `impl LinkOracle for LinkRegistry`:
- Populate `RefContract::factorization` directly from `unit.contract.factorization` in O(cuts + ops), with zero IR body walks.

In `applications.rs` (around line 1471, where `call.contract` is priced):
- Replace `Frequencies::rows(shape).price(&ops, &prices.base)` with `contract.factored_work(actual, shape, &prices.base)` plus pulled-back warp argument ops!
- Result: an **unfactored** opaque child pays `shape.evals(scope)` for all of its ops (honest pricing), while a **factored** child (including a parent that transitively composed a grandchild's cuts) gets exact hoisting credit for every surviving pulled-back cut minus its wire-transfer cost — without inlining!

---

## Stage 1 vs. Stage 2 Boundary

| Concern | Stage 1 (This PR) | Stage 2 (Follow-up) |
|---|---|---|
| ABI schema & version | `FactorCut`, `Factorization`, `CutOpCount` on `Contract`; `ABI_VERSION = v1alpha5`; `FLAG_HAS_FACTORIZATION` | Unchanged; adds optional `SeamLayout` / per-cut entry descriptors when codegen emits them |
| Extraction & composition | `Factorization::from_term` & `from_term_with_contracts` across nested `Ref`/`Apply` without inlining | Reuses Stage 1 `Factorization` to partition codegen scopes into per-cut bodies |
| Binary wire codec | `.pixelflow` encode/decode + strict validation in `object.rs`; flag checks in `loader.rs` & `dynamic_link.rs` | Adds per-cut `CEntryPoint` / seam descriptors |
| Search & pricing reader | `RefFactorization` on `RefContract`; `LinkOracle` projection; `applications.rs` calls `factored_work` | Runtime `project` reads `Factorization` to decide fill-vs-inline per cut |
| Native codegen | Single `Collapse` entry point unchanged | Emits separate native entry points per cut + seam calling convention (strip/plane buffers) |
| Verification | Laws L1–L6 unit tests, 3-level nested no-inlining composition tests, wire round-trip & malformed-input tests, and perturbation tests for every ABI field | Differential bit-for-bit test running separated cut entries + residual against monolithic `Collapse` |

---

## Stage 1 Implementation Split (for Parallel Workers)

Stage 1 splits cleanly into three focused slices with disjoint file ownership:

1. **Slice A — ABI Types & Extraction (`v1alpha1.rs`)**:
   - Bump `ABI_VERSION` to `v1alpha5`, `MANIFEST_SYMBOL` to `pixelflow_manifest_v1alpha5`, add `FLAG_HAS_FACTORIZATION`.
   - Add `CutOpCount`, `FactorCut`, `Factorization` and `Contract::factorization`.
   - Implement `Factorization::pullback`, `compose`, `from_term`, `from_term_with_contracts`, and `Contract::from_term_with_contracts`.
   - Unit tests for Laws L2, L3 (including 3-level `grandparent -> parent -> child` without inlining under identity, transpose `(y, x)`, constant `(u, y)`, and coupled `(x + y, y)` warps), L4 (degenerate/empty), and L5 (op conservation).
2. **Slice B — Wire Codec & Manifest Validation (`object.rs`, `loader.rs`, `dynamic_link.rs`, `resident/native.rs`, `linker_object_roundtrip.rs`)**:
   - Encode/decode `Factorization` in `.pixelflow` metadata with full validation (bounds, canonical order, non-empty `wire_fields`, `OpKind`, L5 op bound).
   - Wire `FLAG_HAS_FACTORIZATION` through `object.rs`, `loader.rs`, `dynamic_link.rs`, and `resident/native.rs`.
   - Round-trip, version-mismatch (`v1alpha4` rejected), malformed-metadata, and flag-disagreement tests.
3. **Slice C — `LinkOracle` / `RefContract` Pricing & Perturbation Tests (`invocation.rs`, `dynamic_link.rs`, `applications.rs`, `cost.rs`, `linker_lto_integration.rs`)**:
   - Add `RefCut`, `RefFactorization`, `RefContract::factorization`, and `RefContract::factored_work`.
   - Wire `LinkOracle::contract` in `dynamic_link.rs` to project `Contract::factorization` → `RefFactorization`.
   - Update `applications.rs` contracted call pricing to call `factored_work`.
   - Perturbation tests proving that altering `bound_set`, `wire_fields`, `ops`, or clearing `factorization` changes `factored_work` and `applications.rs` call pricing exactly as Law L6 predicts.
