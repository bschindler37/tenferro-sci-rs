//! Unconstrained BFGS in ask/tell form: the port of SciPy's `minimize(method="BFGS")`.
//!
//! Semantics derived from reading SciPy `scipy/optimize/_optimize.py` (`_minimize_bfgs`, `_line_search_wolfe12`) and
//! `_linesearch.py` (`scalar_search_wolfe1`), v1.16.3 (commit b9105ccc2237f57acb1060202cd77f6dd264fb34); the Rust is not a
//! translation. The line search is [`crate::linesearch`]; the update is written independently from the textbook
//! formula, see [`inverse_update`]. SciPy is BSD-3-Clause (`LICENSE-BSD-3-Clause-scipy`). The dense inverse Hessian approximation is an [`InverseHessian`] (a `colmat` matrix behind a `minimize`-owned type).
//!
//! # SciPy mapping
//!
//! | `scipy.optimize` | `minimize::bfgs` | Agreement |
//! |---|---|---|
//! | `_minimize_bfgs` (options `gtol`, `xrtol`, `c1`, `c2`, `maxiter`; `norm = inf`, `hess_inv0 = None`) | [`BfgsState`], [`minimize`], [`BfgsConfig`] | Evaluation points within the stated tolerance, evaluation and iteration counts equal, termination equal, **on runs where SciPy's `wolfe2` fallback never fires** |
//! | `_line_search_wolfe12` → `line_search_wolfe1` | [`crate::linesearch::MoreThuente`] | as the line search |
//! | `_line_search_wolfe12` → `line_search_wolfe2` (fallback) | not ported | [`Termination::LineSearchFailed`], no step |
//!
//! **Parity is claimed only where the fallback never fires.** SciPy calls `wolfe2` (the zoom search
//! of Nocedal & Wright, `scalar_search_wolfe2`) when `wolfe1` returns `None`; this crate has no
//! zoom search yet, so there the run stops with [`Termination::LineSearchFailed`] and takes no step,
//! where SciPy would try `wolfe2`. In the recorded cases `wolfe2` fails as well on noisy, nonsmooth
//! and inconsistent objectives (SciPy ends with status 2, after more evaluations), but it **returns
//! a step** on an objective that is unbounded below (its last trial after `maxiter`, with a
//! `LineSearchWarning` that SciPy silences, so not a Wolfe step; SciPy takes it and goes on): there the
//! runs diverge for good, and the recorded case `w2_unbounded` pins where. The data in
//! `tests/data/bfgs/README.md` records, per run, whether the fallback fired.
//!
//! # Deliberate differences from SciPy, each with its test
//!
//! - `maxiter = 0` is refused ([`ConfigError::ZeroMaxIter`]); SciPy accepts it. Test:
//!   `bfgs_config_errors::departure_zero_maxiter_is_refused`.
//! - `BfgsConfig::scipy_default(0)` has `maxiter = 200`, where SciPy raises `ValueError` on an empty `x0`; an empty `x0` ends with
//!   `GradTol` after one evaluation, so the value is never used. Tests: `bfgs_config_errors::scipy_default_of_zero_is_the_one_coordinate_default`,
//!   `bfgs_config_errors::an_empty_x0_ends_with_grad_tol_after_one_evaluation`.
//! - A NaN or infinite `gtol`, `xrtol`, `c1` or `c2` is refused ([`ConfigError::NonFinite`]); SciPy compares them as "not
//!   negative". Test: `bfgs_config_errors::departure_non_finite_tolerances_are_refused`.
//! - A negative `gtol` or `xrtol` is refused; SciPy runs with it. Test:
//!   `bfgs_config_errors::departure_negative_tolerances_are_refused`.
//! - A non-finite `f` or gradient ends the run with [`Termination::NonFiniteValue`] at the last finite iterate (the #38
//!   rule); SciPy keeps iterating. Tests: `bfgs_termination::non_finite_*`.
//! - No `wolfe2` fallback: [`Termination::LineSearchFailed`], see above. Test:
//!   `bfgs_termination::line_search_failed_replays_scipy_fallback_case`.
//!
//! - `yᵀs == 0` is not turned into SciPy's `ρ = 1000`: [`inverse_update`] returns [`UpdateError::NonPositiveCurvature`] for
//!   `yᵀs <= 0` and leaves `H` unchanged (a boundary note, not a `tell` path: strong Wolfe steps have `yᵀs > 0`; SciPy reaches
//!   its branch only after a `wolfe2` step). Test: `bfgs_properties::non_positive_curvature_is_refused_not_turned_into_rho_1000`.
//!
//! # Order-sensitive decisions
//!
//! After an accepted step SciPy tests, in this order: `‖g‖∞ <= gtol` ([`Termination::GradTol`]), then
//! `α‖p‖₂ <= xrtol (xrtol + ‖x‖₂)` ([`Termination::StepTol`]), then a non-finite `f`; then it applies the update; and only after
//! the update does it test `k >= maxiter`. So **[`Termination::MaxIter`] wins over `GradTol` and `StepTol` on the last allowed
//! iteration** (a run that converges on iteration `maxiter` reports "maximum iterations"), and the update of the last allowed
//! iteration is applied unless a break came first. Pinned by `bfgs_termination::max_iter_wins_over_grad_tol_on_the_last_allowed_iteration`
//! and the recorded run `rosen2_maxiter_eq_nit`. The line search's own order (the 100-trial limit counts the start as an
//! iteration; the hundredth trial is evaluated but not told) is pinned by `w2_unbounded`.
//!
//! The algorithm is selected by the configuration type: `minimize::minimize(f, x0, &BfgsConfig, ctx)` runs this module's
//! [`minimize`] (see [`crate::Optimizer`]).

mod config;
mod driver;
mod inverse_hessian;
mod state;
mod update;

pub use config::{BfgsConfig, ConfigError};
pub use driver::{minimize, Report};
pub use inverse_hessian::InverseHessian;
pub use state::{BfgsState, Step, Termination};
pub use update::{inverse_update, search_direction, UpdateError};
