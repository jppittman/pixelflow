# Numeric Contract & Verification Guide

PixelFlow exists for high-throughput algebraic compute. Its contract is
deliberately hardware-native: **the language gives you the instruction.**
Edge-case IEEE-754 conformance is not purchased at the expense of hot-path
instructions.

> **Precision is on the table; range is not.**

Accuracy may vary in the last bits across targets or optimizations, but an
operation must **never** return an out-of-range lie. Where an operation has a
finite domain, out-of-domain inputs yield `NaN` — never a silent clamp.

---

## 1. Guaranteed Across Every Target

| Operation | Contract |
|---|---|
| `Lt`, `Le` (`<`, `<=`) | Ordered — `false` for `NaN` |
| `Eq`, `Ne` (`==`, `!=`) | Exact — `NaN` never equal, always unequal |
| Comparison result (`bool`) | All-ones bit pattern (`0xffff_ffff`) for true, all-zeros (`0x0000_0000`) for false — **never `1.0`** |
| `exp`, `exp2` | Saturate smoothly past ±126 exponents instead of overflowing to `inf` |
| `sin`, `cos`, `tan` | Defined for `\|x\| < 2²⁰` (`TRIG_DOMAIN`); **`NaN` outside** |
| `asin`, `acos` | Defined for `\|x\| <= 1`; **`NaN` outside** |
| `MulAdd` (`mul_add`) | Single rounding on the native tiers (`vfmadd231ps` on x86-64 FMA3, `FMLA` on AArch64 NEON). On WebAssembly it may round twice (`f32x4.mul` + `f32x4.add`), within tolerance. |
| Fold bounds (counts) | Exact integers in `0..=2²⁴` (`16_777_216`). Host `usize` entry & `Args` panic past `2²⁴`; raw out-of-domain uniform bounds yield `NaN` on Real monoids (`SUM`/`PRODUCT`/`MIN`/`MAX`) and never hang. |

---

## 2. Target-Specific Edge Behaviors (Do Not Depend On These)

Portable kernels must not rely on any single row's answer:

| Op | x86-64 (AVX2 / AVX-512) | AArch64 (NEON) | Authoring Takeaway |
|---|---|---|---|
| `min`, `max` with `NaN` | Returns **second** operand | Propagates `NaN` | Sanitize or guard `NaN` inputs before `min`/`max`; optimizer also commutes `min`/`max`. |
| `min`, `max` on `-0.0` vs `+0.0` | Returns **second** operand | `FMIN → -0.0`, `FMAX → +0.0` | Don't divide by `min(x, 0.0)` expecting a specific zero sign. |
| `Gt`, `Ge` (`>`, `>=`) with `NaN` | Unordered (**true** for `NaN`) | Ordered (**false** for `NaN`) | If a value could be `NaN`, test with `<` / `<=` (ordered everywhere) or keep inputs finite. |
| `round` at exact `.5` tie | Nearest-**even** (`round(2.5) == 2`) | Ties-**away** (`round(2.5) == 3`) | Don't depend on half-integer tie breaking across architectures. |
| `recip`, `rsqrt` | Hardware division: `vdivps` with numerator one (after `vsqrtps` for `rsqrt`) | Estimate: `FRECPE` + 1 `FRECPS` step | Close on every target, equal on none: never assert bit equality, and compare with a relative tolerance (the optimizer may also lower a `/` through `Recip`). The table of record is `AGENTS.md`, "Floating point at the edges". |
| `trunc_to_int` on `NaN` or `>= 2³¹` | `i32::MIN` (`0x8000_0000`) | Saturates (`0` for `NaN`, `i32::MAX` for overflow) | Always `.clamp(0.0, 255.0)` (or valid `i32` bounds) before `.trunc_to_int()`. |
| `<<` shift count | Count must be literal in `0..32` | Enforced by `kernel!` parser | Always use integer literals in `0..32`. |

### Guarding Inactive Lanes in `if`

Remember how `if m { a } else { b }` runs on a **mixed** SIMD batch (some lanes
true, some false):
- Both `a` and `b` run on the full vector before `select(m, a, b)` discards
  inactive lanes.
- Arithmetic on inactive-lane garbage may produce `NaN` or `inf`, which `select`
  cleanly discards — **as long as** that expression is exclusive to the arm and
  not shared with code outside the `if`.
- When dividing by a denominator that can be zero on an inactive lane *outside*
  the exclusive arm (e.g., parallel ray intersection `t = -z / dz`), guard the
  divisor first (`let denom = if parallel { 1.0 } else { dz };`), then select
  away the parallel result.

### Never Hand-Roll Worse Instructions
- Use `.round()`, `.floor()`, `.ceil()`, `.abs()`, `.sqrt()`, `.hypot()`,
  `.min()`, `.max()` directly — never write `(x + 0.5).floor()` for `round`
  (slower *and* wrong on negative numbers).
- Do not manually write FMA chains unless benchmarking with `kernel_raw!` —
  `kernel!`'s e-graph fuses `a * b + c` automatically.
- Keep trig arguments bounded: for continuous time or scrolling coordinates,
  wrap the phase with `start.time() % period` (for audio) or `(phase - phase.floor()) * TAU`
  before calling `.sin()` / `.cos()` so long sessions never cross `|x| = 2²⁰`.

---

## 3. Testing Kernels (The As-If Contract)

PixelFlow guarantees **observable output behavior**, not a specific instruction
sequence or bit-for-bit equality across ISA tiers.

### What to Assert
1. **Values against an independent scalar oracle** (`f64` or clean reference
   Rust function that shares no constants or code with the kernel):
   - Use domain-appropriate tolerances (`1e-4` for trig/sqrt chains,
     `1.0 / 2048.0` relative for divisions that may lower through `Recip`,
     or `±1` channel LSB for 8-bit packed pixels).
2. **Hard range invariants (zero tolerance):**
   - Coverage strictly in `[0.0, 1.0]` and finite everywhere.
   - Audio samples finite and within expected headroom (`[-1.0, 1.0]`).
   - Exact tie winners on `<=` / `<` decision boundaries (including `t.next_down()`,
     `t`, `t.next_up()`).
3. **Mixed SIMD batches & remainders:**
   - Test on non-power-of-two widths (e.g., `11×7`, `19×9`, `17×3`) so SIMD
     batches straddle shape edges, mask transitions, and row tails.
   - Test all-true, all-false, and mixed batches for guarded `if` arms.
4. **Rebinding & composition laws:**
   - Compile once, rebind via `<Entry>Args::write_into(&mut block)` across
     multiple states, and assert exact agreement with freshly baked calls.
   - For guarded scenes (`Point::surface` + `.select`), verify rendered pixels
     match the unguarded scene across bounding-box edges.
   - For scenes targeting CPU and Metal, run CPU/Metal surface parity on macOS.
   - On x86-64 with AVX-512, test narrower tiers with `PIXELFLOW_ISA=avx2` if
     checking cross-tier tolerance.

### What NOT to Assert
- Do not assert exact bit equality on floating-point expressions containing
  divisions, reciprocals, or transcendentals across machines or between
  `kernel!` and `kernel_raw!`.
- Do not assert internal instruction counts, register choices, or whether a
  specific subexpression was hoisted.
