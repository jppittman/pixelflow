# Rule families from algebraic normal forms

**Status:** `Designed, not built` (**no rule families in production yet**).
The production optimizer compiles each paired template declaration into two
per-rule port index vectors (`Projection { fixed, output }` in
`pixelflow/src/search/egraph/graph/matrices.rs`). There are no rule families,
no matrix operations on expressions, and no algebraic normal form in the
production compiler.

**Created:** 2027-01-01

**Verified against:** `8a1b626973c65e36a5b606db9a09f75ae69f1d81`

**Question:** *"How on earth does rules as matrix families work without
algebraic normal forms?"* (JP, 2026-12-26).

**Short answer:** **It does not.** Without an algebraic normal form — a fixed
basis over an exact carrier algebra in which expressions have coordinate
vectors — there is no shared vector space or module for a matrix family to act
on. A template pair yields per-rule port index vectors (`P = DS`, `RS`) that
check repeated bindings and gather outputs for one syntactic shape. That is a
point rule with sparse port routing, not a rule family.

**Builds on:**
[Arithmetic is finite](../language/2026-12-22-arithmetic-is-finite.md) ·
[Rewrite rules are kernels](2026-12-23-rewrite-rules-are-kernels.md) ·
[Rewrite declarations as sparse GF(2) matrices](2026-12-23-rewrite-declarations-as-matrices.md) ·
[DENOTATION §8](../DENOTATION.md#8-the-optimizer-and-the-as-if-contract)

---

## 1. The problem in plain English (Abbott)

An optimizer transforms expressions over exact finite algebras — Boolean
networks over $\mathbb{F}_2$, byte fields $\mathrm{GF}(2^8)$, modular integer
rings $\mathbb{Z}/2^n\mathbb{Z}$, the Boolean reachability semiring, and
saturating unsigned cost semirings — alongside `f32` expressions governed by
the [as-if contract](../DENOTATION.md#8-the-optimizer-and-the-as-if-contract).

Today, every rewrite is a **point rule**: one fixed left-hand tree pattern with
named holes, an optional guard, and one fixed right-hand replacement tree.
Matching checks that the operators agree and that repeated holes bind the same
subexpression; instantiating wires those bound subexpressions into the
replacement tree. Every distinct shape — factoring two products versus three,
grouping four sums one way versus another, or re-factoring a linear layer of
bytes — requires its own separate point rule.

A **rule family** is a single parameterized collection of algebraically valid
rewrites that differ only by a matrix or affine parameter: changing basis in a
linear network, factoring a linear map $C = L R$ into $(L U)(U^{-1} R)$, adding
any linear combination of known zero identities to a polynomial, or pulling a
polynomial back through an invertible change of variables. Applying a member of
a family is matrix arithmetic, and composing two members is matrix
multiplication.

Matrix arithmetic requires coordinates. An expression can only be multiplied by
a matrix after it is written as a **coefficient vector** over a fixed **basis**
of generators in a named **carrier algebra** — that is, in a **normal form**.
Without a normal form, two equivalent expressions are arbitrary DAGs of
different shapes, depths, and port counts; they do not live in a common space,
so no matrix operator can act uniformly across them.

### Glossary

| Noun / Verb | Category | Plain meaning |
|---|---|---|
| Carrier algebra ($A$) | Sort | The exact algebra named by the expression's type ($\mathbb{F}_2$, $\mathrm{GF}(2^8)$, $\mathbb{Z}/2^n\mathbb{Z}$, Boolean semiring, saturating semiring). |
| Atoms ($X$) | Finite ordered set | Opaque subexpressions (e-classes) treated as indeterminates at the boundary of the fragment. |
| Basis ($B$) | Finite ordered set | Canonical generator terms built from $X$ (e.g., multilinear monomials over $\mathbb{F}_2$, bounded-degree monomials over a ring, or bit-plane unit vectors). |
| Normal form ($v \in A^B$) | Value | A coefficient vector assigning one element of $A$ to each basis element in $B$. |
| Normalize ($\nu$) | Partial operation | Maps an expression in the exact fragment to its normal form $v \in A^B$, or declines if outside the fragment or degree bound. |
| Realize ($\rho$) | Operation | Materializes a normal form (or a factored normal form) as a concrete DAG; extraction chooses among realizations by cost. |
| Equivalence ideal / nullspace ($N$) | Subspace / relation | Coefficient vectors that denote zero in $A$ (from algebra laws or proven e-graph equalities). |
| Rule family ($\mathcal{F}$) | Parameterized operator set | A set of linear or affine maps $\{T_\theta\}_{\theta \in \Theta}$ acting on normal-form coefficient vectors (or factorizations of them). |
| Point rule | Syntactic rewrite | One template pair $(L, R)$ with a guard, whose port wiring is a pair of fixed index vectors $(P, RS)$. |

**Invariants:**
1. Every member of a rule family preserves denotation in the carrier algebra $A$.
2. Applying a family member to a normal form produces a normal form, so family
   members compose by matrix-affine composition.
3. Subexpressions outside the carrier algebra or above the basis bound stay
   opaque atoms; nothing is silently coerced or approximated into a normal form.
4. No family uses an algebraic operation that $A$ lacks (no division outside a
   field, no subtraction in a semiring, no XOR-cancellation in reachability, no
   reassociation of `f32` outside the as-if contract).

---

## 2. Denotation and laws (Elliott)

### 2.1 Normal forms

Fix a carrier algebra $A$ from
[Arithmetic is finite §2](../language/2026-12-22-arithmetic-is-finite.md#2-the-algebras)
with addition $\oplus$ and multiplication $\odot$, a finite ordered set of
atoms $X = (x_1, \dots, x_k)$, and a finite ordered basis $B$ of canonical
terms over $X$.

Three concrete normal-form bases matter for PixelFlow:

| Fragment | Carrier $A$ | Basis $B$ | Exactness |
|---|---|---|---|
| Boolean ANF (Zhegalkin) | $\mathbb{F}_2$ (XOR, AND) | Multilinear monomials $\prod_{i \in S} x_i$, $|S| \le d$ (modulo $x_i^2 = x_i$) | Unique for $d = k$; partial for $d < k$. |
| Bit-matrix / byte-linear | $\mathbb{F}_2$ (8-bit planes) or $\mathrm{GF}(2^8)$ | Affine basis $\{1, x_1, \dots, x_k\}$ | Exact for all linear/affine bit and byte maps; an $8 \times 8$ bit matrix `(m₀, m₁)` is a linear map on the 8-element bit basis. |
| Ring / semiring polynomial | $\mathbb{Z}/2^n\mathbb{Z}$ or $(\mathbb{N}_{\text{sat}}, +, \cdot)$ or $(\mathbb{N}_{\text{sat}}, \min, +)$ | Monomials $x^\alpha$ with $|\alpha| \le d$ | Exact within degree $d$; preserves ring/semiring laws only. |

The **denotation** of a normal form $v \in A^B$ is the function it evaluates to
on assignments $\sigma : X \to A$:

$$\mu_{\mathrm{NF}} : A^B \to (A^X \to A), \qquad
\mu_{\mathrm{NF}}(v)(\sigma) = \bigoplus_{m \in B} v_m \odot \llbracket m \rrbracket(\sigma).$$

Normalization $\nu : \mathrm{Expr}_A(X) \rightharpoonup A^B$ and realization
$\rho : A^B \to \mathrm{Expr}_A(X)$ satisfy three laws:

- **NF-1 (Soundness of normalization).** Whenever $\nu(e) = \mathrm{Some}(v)$,
  $\llbracket e \rrbracket = \mu_{\mathrm{NF}}(v)$.
- **NF-2 (Round-trip of realization).** For every $v \in A^B$,
  $\nu(\rho(v)) = \mathrm{Some}(v)$ and $\llbracket \rho(v) \rrbracket = \mu_{\mathrm{NF}}(v)$.
- **NF-3 (Canonicity on the fragment).** For $e_1, e_2$ in the exact fragment
  covered by $B$, $\nu(e_1) = \nu(e_2) \implies \llbracket e_1 \rrbracket = \llbracket e_2 \rrbracket$.
  For full Boolean ANF ($A = \mathbb{F}_2$, $d = k$), the converse also holds:
  $\llbracket e_1 \rrbracket = \llbracket e_2 \rrbracket \iff \nu(e_1) = \nu(e_2)$.

### 2.2 Rule families

A **rule family** over $(A, B \to B')$ is a parameterized set of linear or
affine operators on normal-form coefficient vectors:

$$\mathcal{F} = \big\{ T_\theta : A^B \to A^{B'} \;\big|\; \theta \in \Theta \big\},
\qquad
T_\theta(v) = M(\theta)\,v \oplus b(\theta)$$

where $M(\theta) \in A^{B' \times B}$ and $b(\theta) \in A^{B'}$ (linear when
$b(\theta) = 0$). A family is **not** a single template-pair index vector; it
is a matrix-valued map over $\Theta$ acting on coordinates in $A^B$.

Three canonical kinds of rule families arise from this definition:

1. **Quotient / nullspace families** (additive shift by proven zeros).
   Let $N \in A^{B \times q}$ be a matrix whose columns lie in
   $\ker \mu_{\mathrm{NF}}$ (algebraic identities or proven e-graph equalities,
   as in $\ker Q \subseteq \ker D$ in
   [Rewrite rules are kernels](2026-12-23-rewrite-rules-are-kernels.md#known-equalities-give-sparse-coordinates)).
   Over any ring or field $A$, the affine family
   $$T_\alpha(v) = v \oplus N\alpha \qquad (\alpha \in A^q)$$
   generates every equivalent normal form reachable from $v$ by those
   identities.
2. **Factorization / change-of-basis families** (same normal form, different
   factored DAG).
   When a multi-output linear map $C \in A^{m \times k}$ is factored as
   $C = L R$ with $L \in A^{m \times r}$, $R \in A^{r \times k}$, then over any
   **field** $A \in \{\mathbb{F}_2, \mathrm{GF}(2^8)\}$ the invertible group
   $\Theta = \mathrm{GL}(r, A)$ acts by
   $$T_U(L, R) = (L U,\; U^{-1} R).$$
   Every $U \in \mathrm{GL}(r, A)$ preserves the normal form $L R$ while
   changing the intermediate shared wires and circuit cost.
3. **Coordinate-substitution families** (linear pullback on $A^B$).
   An invertible affine map $\phi_\theta(x) = P_\theta x \oplus c_\theta$ on
   atoms induces an algebra homomorphism $M(\theta) : A^B \to A^B$ on
   coefficient vectors (variable permutations, bit-plane shears, polynomial
   basis changes).

### 2.3 Algebraic laws

- **RF-1 (Soundness).** Every member $T_\theta \in \mathcal{F}$ preserves
  denotation in $A$:
  - for quotient and factorization families, $\mu_{\mathrm{NF}'}(T_\theta(v)) = \mu_{\mathrm{NF}}(v)$;
  - for coordinate-substitution families, $\mu_{\mathrm{NF}'}(T_\theta(v)) \circ \phi_\theta = \mu_{\mathrm{NF}}(v)$.
- **RF-2 (Closure under composition).** If $\mathcal{F}_1 : A^{B_0} \to A^{B_1}$
  and $\mathcal{F}_2 : A^{B_1} \to A^{B_2}$ are rule families over the same
  carrier $A$, their composition is a rule family given by matrix-affine
  multiplication:
  $$(T_{\theta_2} \circ T_{\theta_1})(v) =
  \big(M_2(\theta_2) M_1(\theta_1)\big)\,v
  \oplus \big(M_2(\theta_2) b_1(\theta_1) \oplus b_2(\theta_2)\big).$$
  Composition happens on matrices without materializing intermediate DAGs.
- **RF-3 (Algebra discipline).** Every operation in $M(\theta)$ and $b(\theta)$
  must exist in $A$:
  - $U^{-1}$ is legal only in a field ($\mathbb{F}_2$, $\mathrm{GF}(2^8)$),
    never in $\mathbb{Z}/2^n\mathbb{Z}$ (where even integers have no inverse)
    or a semiring.
  - Additive cancellation $v \oplus N\alpha$ requires a ring or field, never
    the Boolean OR/AND semiring or saturating unsigned `Cost`.
  - `f32` is not a ring; no matrix family may reassociate or distribute `f32`
    expressions without an explicit rounding / as-if boundary.
- **RF-4 (Family vs. point rule).**
  A rewrite belongs to a **rule family** if and only if there is an exact
  carrier $A$ and basis $B$ in which it acts as a parameterized linear/affine
  operator $M(\theta)\,v \oplus b(\theta)$ (or factorization action
  $(L U, U^{-1} R)$).
  A rewrite is a **point rule** when it crosses algebras (`floor`,
  `TruncToInt`), introduces a non-algebraic or approximate primitive (`sin`,
  `exp`, `Recip`, `Rsqrt`, `f32` FMA fusion), or depends on a non-linear guard
  (literal exponent parity, domain enclosure $|x| < 2^{20}$). Point rules stay
  template pairs or computed actions.

### 2.4 Why template-pair index vectors cannot express families without normal forms

In production today (`pixelflow/src/search/egraph/graph/matrices.rs`,
documented in
[Rewrite declarations as sparse GF(2) matrices](2026-12-23-rewrite-declarations-as-matrices.md)),
each paired template rule $(L, R)$ compiles to one `Projection { fixed, output }`
encoding $P = D S$ (repeated-variable equality test, $P W = W$) and $R S$
(output port gather, $W_{\mathrm{out}} = R S W$).

Those index vectors **cannot** express rule families without a normal form, for
four structural reasons:

1. **No shared vector space.** Each template $L$ defines its own private port
   list of length $|L_{\text{vars}}|$. The $P$ and $R S$ of `factor` (4 inputs,
   3 outputs) and `distribute` (3 inputs, 4 outputs) act on incompatible
   template-local port lists, not on a common basis $A^B$.
2. **Wiring is syntax, not semantics.** A wiring matrix $W$ records only which
   e-class occupies which port of one AST shape. It carries neither operators
   nor coefficients: $a + b$ and $a \cdot b$ have the same wiring $W = I_2$.
   All algebraic content remains hardcoded in each rule's `Side` tree.
3. **No parameterization across arity or basis.** Generalizing 2-term
   factoring ($ab + ac \to a(b+c)$) to $n$-term factoring, or varying an
   invertible basis change $U \in \mathrm{GL}(r, \mathbb{F}_2)$, requires a
   parameter $\theta$ acting on $A^B$. Index vectors have no $\theta$: every
   arity and shape requires a separate template pair.
4. **Composition is tree overlap, not matrix multiplication.** In
   `pixelflow/src/search/egraph/graph/matrices/production/pullback.rs`, the
   internal `FAMILIES` table does not store matrix rule families; it
   precomputes static pairwise template overlaps `(first, site, second)` via
   tree matching (`Side::overlap` and `TemplateRewrite::compose`) to emit
   ranking hint atoms.

In short: **index vectors route bindings inside one template; matrix families
transform coefficients inside one normal form.** Without a normal form, there
are no matrix rule families — only point rules with sparse port tables.

### 2.5 What is not a concept

- **A "matrix rule family" without a named carrier algebra $A$ and basis $B$.**
  If there is no normal form, say "point rule" or "port projection", never
  "family".
- **Whole-program dense ANF expansion of `f32` kernels.** `f32` is not a ring,
  and dense ANF over 32-bit words grows combinatorially with degree. Any future
  normal form is fragment-scoped and degree-bounded, leaving outside subterms
  as opaque atoms $X$.
- **A learned scorer's weight matrix as a rule family.** A scorer's bit
  matrices $A_b$ ([Rewrite rules are kernels](2026-12-23-rewrite-rules-are-kernels.md))
  rank legal moves; they never establish algebraic equivalence
  ([DENOTATION §8](../DENOTATION.md#8-the-optimizer-and-the-as-if-contract),
  Law 4).

---

## 3. Code shape and build gate (Pike)

**Nothing in this section is built.** Do not implement a normal form or rule
family until a concrete optimization pass is bottlenecked by enumerating point
rules over an exact fragment (the first plausible candidates are
$\mathbb{F}_2$/$\mathrm{GF}(2^8)$ bit-matrix re-factorization and multi-term
ring polynomial factoring).

When that consumer arrives, keep the algebra invisible in code:

- **One concrete normal-form struct per exact fragment** — no generic
  `AlgebraicFamily<A, B>` trait hierarchy until a second fragment actually
  needs to share code. For example, a linear fragment over $\mathbb{F}_2$ or
  $\mathrm{GF}(2^8)$ is simply a pair of `(atoms: Vec<EClassId>, matrix: BitMatrix)`
  with `normalize(graph, root) -> Option<LinearForm>` and
  `realize(graph, form) -> EClassId`.
- **One concrete family step** — e.g. applying an invertible $U$ to a
  factorization `(L, R)` or shifting by a nullspace vector `N * alpha`,
  returning a concrete replacement plan validated by the e-graph's existing
  union/provenance path.
- **The laws are the tests:**
  - `normalize_preserves_denotation` (NF-1)
  - `realize_then_normalize_is_identity` (NF-2)
  - `family_step_preserves_denotation` (RF-1)
  - `family_composition_equals_matrix_product` (RF-2)
  - `point_rules_stay_outside_normal_form` (RF-4)

Until a concrete consumer earns that code, production has **no rule families**:
every paired rule in `pixelflow/src/search/egraph/graph/matrices.rs` is a point
rule compiled to port index vectors, and documentation must say so plainly.
