# Reference data of `minimize::linesearch::zoom`

SciPy 1.16.3 runs of `scalar_search_wolfe2` (and `line_search_wolfe2`, which calls it), recorded for
the replay, driver and property tests (`../../zoom_replay.rs`, `zoom_outcome.rs`,
`zoom_divergences.rs`, `zoom_driver.rs`, `zoom_properties.rs`, `zoom_termination.rs` and the unit
tests of `src/linesearch/zoom/interp.rs`).

| File | Contents |
|---|---|
| `cases.csv` | one row per run (98): inputs, options, SciPy's return and warning, the expected Rust `reason`, counts at the boundary, `parity` |
| `requests.csv` | every call at the `scalar_search_wolfe2` boundary, in order: kind `f` (φ), `g` (φ'), `x` (`extra_condition`), phase `d`/`b`/`z`, the zoom state |
| `lines.csv` | `x`, `p`, `gfk`, `old_fval`, `old_old_fval` of the line runs |
| `interp.csv` | every `_cubicmin`/`_quadmin` call of the runs (375 rows, with edge rows), SciPy's result and the proposed rule of the Rust port |
| `divergences.csv` | the runs where the Rust port stops with `NonFiniteValue` and SciPy does not (10) |
| `bfgs42_inputs.csv` | **committed input, not output**: the frozen `line_search_wolfe2` arguments of the BFGS fallback calls (11) |

The generator pins `mpmath==1.3.0` only because #42's problem module (`gen_minimize_bfgs_reference.py`, imported for its problems) imports it; the zoom data uses none of mpmath.

Generate with `uv run scripts/gen_minimize_zoom_reference.py` from the repository root; regenerating is a
separate commit. `bfgs42_inputs.csv` is written only by `--capture-bfgs42`, once (its own commit); normal
regeneration and `--check` read it and never re-run BFGS.

Produced on macOS arm64, Python 3.12.11, SciPy 1.16.3, NumPy 2.3.5 (Accelerate BLAS, Apple libm). CI checks
the same data on ubuntu-24.04 x86_64 with `uv run scripts/gen_minimize_zoom_reference.py --check`, which
regenerates in memory, compares and writes nothing.

## The SciPy calls

SciPy v1.16.3 (b9105ccc2237f57acb1060202cd77f6dd264fb34), `scipy/optimize/_linesearch.py`
(`scalar_search_wolfe2`, `_zoom`, `_cubicmin`, `_quadmin`, `line_search_wolfe2`); SciPy's tests are
imported from `scipy/optimize/tests/test_linesearch.py` (`TestLineSearch`, driven through `setup_method`,
so the seed 1234, the draw of `A` and then the three `old_phi0` draws of every scalar function happen in
SciPy's order). The arguments are the very objects SciPy's tests pass (`old_phi0` is a NumPy `float64`).

| Group | Runs | Exact call |
|---|---|---|
| `scipy_scalar` | 9 | `scalar_search_wolfe2(phi, derphi, phi(0), old_phi0, derphi(0))`, φ the three scalar functions of the test class (NumPy), three `old_phi0` each (`test_scalar_search_wolfe2`) |
| `scipy_line` | 18 | `line_search_wolfe2(f, fprime, x, p, g0, f0, old_f, amax=512)` on `line_iter()` (`RandomState(1234)`, two functions × nine descent directions; `test_line_search_wolfe2`); `x`, `p` in `lines.csv` |
| `scipy_specific` | 6 | `low_amax` (`scalar_search_wolfe2(phi, derphi, amax=0.001)` on (α−5)²), `regression_12157` (gh-12157, φ(0), φ'(0) not given), `bounds_7475_amax30`, `_amax29`, `_maxiter5` (gh-7475: `line_search_wolfe2(f, fp, x, p, amax=30, c2=0.5)` and variants), `wolfe_terminate` (`scalar_search_wolfe2(phi, derphi, phi(0), None, derphi(0))`) |
| `mt` | 36 | Moré–Thuente functions mt1–mt6 in closed form, `scalar_search_wolfe2(phi, dphi, phi0, old_phi0, dphi0, c1, c2)` with `old_phi0 = φ0 − α₁φ'0/2.02` for α₁ ∈ {1e-3, 1e-1, 1} and (c1, c2) ∈ {(1e-4, 0.9), (1e-3, 0.1)}. `wolfe2` caps α₁ at 1, so the paper's starts 10 and 1000 are not reachable; the α₁ SciPy used is recorded in `alpha1` |
| `edge` | 18 | closed-form φ through `scalar_search_wolfe2`; see the ids in `cases.csv` (`note` says what each exercises) |
| `bfgs42` | 11 | `line_search_wolfe2(f, fprime, x, p, gfk, old_fval, old_old_fval, c1=1e-4, c2=0.9, amax=1e100)` on the rows of `bfgs42_inputs.csv` (the call `_line_search_wolfe12` makes at its fallback) |

`bfgs42_inputs.csv` holds the **first** fallback call of `w2_unbounded`, `w2_neggrad`, `w2_l1`, `w2_noisy`,
`w2_pert` and **every** fallback call of `inf_region` (5) and `nan_region` (1) of #42's BFGS runs
(`scripts/gen_minimize_bfgs_reference.py`, problems imported from there). The objective and gradient of a
row are #42's problem named in `source_run`.

## The hook

`scalar_search_wolfe2` of SciPy's module is replaced by a wrapper that hands wrapped `phi`, `derphi` and
`extra_condition` to SciPy's function and logs each call `(kind, α, value)`. `line_search_wolfe2` finds the
wrapper through its module globals, so the line runs are logged at the same boundary (its own counters `fc`,
`gc` agree with the number of `f` and `g` rows outside the driver rows). `_cubicmin` and `_quadmin` are wrapped
too. Nothing SciPy computes is changed. The phase of a call is read from the caller's frame:

- `d`: the driver's own φ(0)/φ'(0) (only when `phi0`/`dphi0` were not given); they are rows of
  `requests.csv`, so `nf`, `ng` equal the row counts, and a replay skips the `d` rows;
- `b`: the bracketing loop (including the φ(α₁) before the loop);
- `z`: `_zoom`, with `zi` (SciPy's `i`, from 0), `zlo`, `zhi` (`a_lo`, `a_hi` before the trial) and `zsrc`, the
  interpolant that produced the trial. `zsrc` is reconstructed from the `_cubicmin`/`_quadmin` calls of that
  iteration and the signed safeguard, and asserted bitwise equal to SciPy's trial.

`x` rows are the consults of `extra_condition` (value 1 = accepted). They are not requests of the probe table
of the generator (`PROBES`), which lists φ and φ' calls only.

## Columns that need a word

- `reason`: the **expected Rust `Reason`** (`Converged`, `MaxIterLastTrial`, `ZoomMaxIter`, `RoundingErrors`),
  derived from SciPy's return and warning: a step with no warning is `Converged`; a step with the "did not
  converge" warning is `MaxIterLastTrial` (the last trial, never tested); `None` with no warning is `ZoomMaxIter`
  (`_zoom` returns `None` after 11 trials and `scalar_search_wolfe2` does not warn); the rounding warning is
  `RoundingErrors`. For `parity = divergence` it is `NonFiniteValue` (the Rust port, not SciPy). For
  `parity = refused` it is `cfg_InvalidAmax` (SciPy's amax warning; the Rust configuration is refused).
- `scipy_alpha, scipy_phi, scipy_phi0, scipy_dphi`: SciPy's four return values. On the rounding exit the third
  is `old_phi0` (`none` when not given), not φ(0): recorded as an upstream oddity.
- `alpha1`: the first trial after the amax cap (the first non-driver `f` request). `rounding_phi0_eq_old` starts
  at `-0.0`.
- `zoom_out`, `zoom_near`: zoom trials outside the current bracket `[min(a_lo, a_hi), max(a_lo, a_hi)]`; trials
  inside it but closer than the nominal safeguard distance to an end (0.2·|a_hi − a_lo| after a cubic trial,
  0.1·|a_hi − a_lo| after a quadratic one, none after bisection). SciPy's safeguards use the **signed**
  `dalpha = a_hi − a_lo`, so for `dalpha < 0` they accept points slightly outside the bracket and near its ends.
  **Totals in this data: `zoom_out` = 0, `zoom_near` = 12.** A search of 1800 runs (mt1–mt6, `wt`, `reg12157`
  × α₁ ∈ {1e-3 … 1} × 25 (c1, c2) pairs) found no run with a trial outside the bracket, so there is no
  `zoom_outside` case; the tests do not assume it never happens.
- `parity`: `exact` (the request sequence is replayed), `outcome` (reason and returned α only; the
  request sequence is platform dependent), `divergence` (the Rust port stops with `NonFiniteValue`, see
  `divergences.csv`), `refused` (the Rust configuration is rejected). Counts: exact 87, divergence 10,
  refused 1, outcome 0. **No run is `outcome` yet**: the data was generated on macOS and has not been checked on Linux (no Linux
  machine was available); a run whose request sequence differs there moves to `outcome`, with the reason in `note`.

## What `--check` compares

| Field | Rule | Why |
|---|---|---|
| ids, group, source, kind, fn, options (`c1`, `c2`, `amax`, `maxiter`, `extra`), `*_given`, `warning`, `reason`, `parity`, `nf`, `ng`, `nx`, `zoom_out`, `zoom_near`, request kinds, phases, `zi`, `zsrc`, `x` verdicts, None-ness of every column, interpolation `operand_types` and `rule` | exact | they pin the path of every search |
| α, φ, `phi0`, `dphi0`, `alpha1`, SciPy's return values, vectors of `lines.csv`, `zlo`/`zhi`, interpolation inputs and results | within `SCIPY_REPRO_RTOL = 1e-12` relative (or exactly equal, including both ±0, both inf, both NaN) | libm (`exp`, `sin`, `cos`) and BLAS (`np.dot`) differ in the last bits by platform |
| φ' of the line runs (`requests.csv` `value` of `g` rows with a `dphi_scale`) | within `max(1e-12·\|φ'\|, 4·n·ε·dphi_scale)` | the dot-product error bound, below |
| runs with `parity = outcome` | only `reason`, `warning`, `scipy_alpha` and the options; their `requests.csv`, `lines.csv` and `interp.csv` rows are skipped | the request sequence is platform dependent |
| `bfgs42_inputs.csv` | read, never regenerated | it is an input |

`SCIPY_REPRO_RTOL = 1e-12` is **calibrated**, not derived: it is the replay tolerance of the linesearch data and
of `STEP_TOL` in the Rust tests (the recorded α are platform values of an `exp`/`sin`/`cos` chain, and last-bit
differences feed the next step). The observed maximum on macOS arm64 against its own committed data is 0
(bitwise identical); the generator prints the observed maximum per column on every `--check`, so the first
Linux run records it here. It is never loosened.

`dphi_scale` is Σ|terms| of φ' at that request and `dphi_n` the number of terms and operations (Higham,
*Accuracy and Stability of Numerical Algorithms*, 2nd ed., §3.1: the dot product is computed to within
γₙΣ|terms|, γₙ = nε/(1 − nε); the check allows 4× that). It is:

- `scipy_line`: |p|ᵀ|M|(|x| + |α||p|) with M = 2I or A + Aᵀ, n = 42 (matrix-vector product, dot, formation of y);
- `bounds_7475_*` and `bfgs42`: Σ|gᵢpᵢ| with g the gradient at x + αp, n = dimension. The gradient is
  elementwise IEEE arithmetic (no libm, no reordering), identical on every platform; only the dot product is
  reordered by BLAS;
- closed-form scalar φ: the sum of the absolute terms the code adds (sf1: 3, sf2/wt/asc/mt2/mt3: 2, mt1: 4,
  mt4–mt6: 2 terms with square roots); where φ' is a single term, |φ'|. Non-finite φ' rows have scale `inf`/`nan`
  and are compared exactly.

## The facts the generator asserts

It fails loudly (no data is written) if SciPy disagrees with any of these, which the tests rely on:

1. The probe table: for ten runs the return value, the number of φ and φ' calls, the exact sequence of φ/φ'
   requests including the driver's, and the warning (`PROBES` in the generator: `low_amax`, `unbounded_linear`,
   `maxiter0`, `rounding_phi0_eq_old`, `rounding_amax0`, `negative_amax`, `ascent`, `nonfinite_inf`,
   `nonfinite_nan`, `extra_always_false`).
2. Every run that ends in `ZoomMaxIter` made exactly 11 zoom φ trials.
3. SciPy's `alpha0 > amax` branch (the amax warning) never fires for `amax ≥ 0` or `None`, and fires for `negative_amax`.
4. Every φ' request outside the driver rows follows a φ request at the same α.
5. `cubic_fallback_quad` has a zoom iteration in which the cubic trial was finite and failed the 0.2 check and the
   quadratic trial was used; `quad_fallback_bisect` one in which the quadratic trial failed the 0.1 check and the
   midpoint was used. Both are found by a deterministic search (mt1–mt6, `wt`, `sq0p3`, `sq0p8`, `reg12157` × α₁ ×
   (c1, c2); `--find-candidates` prints the first hits) and **frozen** in the generator (`FOUND`), so the data does not depend on which
   candidate a platform's last bits would pick first; the generator asserts each still exercises its safeguard, and the candidates are in `note`.
6. `extra_reject_bracketing` is rejected in the bracketing phase (then zoom is entered through φ' ≥ 0 and the search
   converges); `extra_reject_zoom` is rejected at its first consult in zoom and a later zoom point is accepted;
   `zoom_reversed` enters zoom with `a_hi < a_lo` at `zi = 0`.
7. The proposed `None` rule of the Rust `cubicmin`/`quadmin` (`interp.csv`, below).

## `interp.csv` and the proposed `None` rule

SciPy's `_cubicmin`/`_quadmin` return `None` on a floating-point exception under `np.errstate(divide, over, invalid =
'raise')` or on a non-finite result. The Rust functions return `None` if any intermediate is non-finite, a division
has a zero denominator, the radical is negative or `A = 0`, with the 2×2 `np.dot` written out in NumPy's order.
`rule_result` is that rule evaluated in Python on plain floats; `rule` says whether it agrees with SciPy (None-ness exact, value
within 1e-12 relative).

- `operand_types`: `numpy` if any operand was a NumPy scalar (then `errstate` applies), else `python`. Both occur in the
  recorded calls (cubic: 112 numpy, 59 python; quad: 95 numpy, 75 python).
- **34 rows are `rule_differs`, all `quad` calls whose `fb` is +inf** (the `nonfinite_inf*` runs, the `inf_region` runs and
  two edge rows, python and numpy operands alike): `B = (inf − …)/db²` is `inf` without any exception, and `a − C/(2B)`
  evaluates to `a − (−0.0) = a`, a finite value. SciPy returns `a_lo`, the proposed rule returns `None`. The Rust port
  never reaches this call on such a run (`NonFiniteValue` stops it at the +inf φ), and both results lead to the same
  trial (`a_lo` fails the quadratic check and the search bisects). The Rust unit test compares with `rule_result`.
  Every other recorded call and every other edge row (db = 0, dc = 0, db = dc, radical < 0, A = 0, collinear, overflow,
  NaN) agrees.

## `divergences.csv`

Runs where SciPy does not inspect values and the Rust port stops (#38): the Rust test feeds the recorded values until
the first non-finite one and expects `NonFiniteValue` there, with `best` equal to the last finite best. Columns:
SciPy's outcome, the Rust reason, the first non-finite request.

- `nonfinite_inf`, `nonfinite_inf_late`, `bfgs42_inf_region_*`: a +inf φ. SciPy treats it as "Armijo fails" and succeeds or ends in zoom.
- `nonfinite_nan`, `nonfinite_nan_late`, `bfgs42_nan_region_14`: NaN passes every `>` test as
  false, so SciPy asks for φ' and returns a NaN-valued step after the bracketing loop is exhausted.
