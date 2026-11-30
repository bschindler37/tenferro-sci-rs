//! The BFGS state machine in ask/tell form.
//!
//! Semantics derived from reading SciPy v1.16.3 (commit b9105ccc2237f57acb1060202cd77f6dd264fb34)
//! `scipy/optimize/_optimize.py::_minimize_bfgs` and `_line_search_wolfe12` (the `wolfe1` branch),
//! with the line search of [`crate::linesearch`]; the update is written independently, see
//! [`inverse_update`](crate::bfgs::inverse_update). Optim.jl and LineSearches.jl are references
//! only; nothing is ported from them.
//!
//! # Order of work in `tell`
//!
//! 1. the first evaluation (at `x0`) must be finite, else the run ends with [`Termination::NonFiniteValue`]; then
//!    `‖g‖∞ <= gtol` is [`Termination::GradTol`] and otherwise the first search starts with `p = −g`
//!    (`H = I`), the old value `f₀ + ‖g‖₂/2` and SciPy's first trial step;
//! 2. later evaluations go to the line search (φ = f, φ' = gᵀp) through the trial counting of `wolfe1`
//!    ([`crate::linesearch`]); a non-finite φ or φ' ends the run, and every other end without a converged step
//!    (a warning, the 100-trial limit, a start refused) is [`Termination::LineSearchFailed`], where SciPy would call `wolfe2`;
//! 3. an accepted step `s = α p`, `y = g₊ − g`, then SciPy's order: `‖g‖∞ <= gtol`, `α‖p‖₂ <= xrtol (xrtol + ‖x‖₂)`,
//!    (a non-finite `f` cannot get here: the search refuses it), the update, and only then `k >= maxiter`; a
//!    break on the first two tests and the `maxiter` test both end the run, and `MaxIter` wins on the last allowed iteration.

use super::config::BfgsConfig;
use super::inverse_hessian::InverseHessian;
use super::update::{inverse_update, neg_apply};
use crate::linesearch::zoom::Zoom;
use crate::linesearch::{
    initial_step, MoreThuente, Reason, Step as LsStep, Wolfe1Next, Wolfe1Trials, WOLFE1_MAXITER,
};
use crate::Vector;

/// Why the iteration ended.
///
/// # Examples
///
/// ```
/// use minimize::bfgs::Termination;
///
/// assert_ne!(Termination::GradTol, Termination::StepTol);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Termination {
    /// `‖g‖∞ <= gtol`.
    GradTol,
    /// The last step satisfied `α‖p‖₂ <= xrtol (xrtol + ‖x‖₂)`.
    StepTol,
    /// `maxiter` iterations were done. As in SciPy this wins over [`Termination::GradTol`] when the
    /// last allowed iteration is the converging one.
    MaxIter,
    /// The line search found no step. SciPy would try `wolfe2` here (decision 3 on #40); no step
    /// is taken and `x` is the last accepted iterate.
    LineSearchFailed,
    /// `f` or `g` was NaN or infinite at a trial point (#38, option (b)), or `gᵀp` was (a finite `f` and gradient
    /// whose dot product overflows): the iteration stops at the last finite iterate, which is what `x`, `f` and `g`
    /// hold. (A release build also reports it for a [`BfgsState::tell`] whose gradient has the wrong length, a
    /// programming error that debug builds assert.)
    NonFiniteValue,
}

/// What the caller does next.
///
/// # Examples
///
/// ```
/// use minimize::bfgs::{BfgsConfig, BfgsState, Step};
///
/// let cfg = BfgsConfig::scipy_default(2);
/// let state = BfgsState::new(&cfg, &mut (), vec![1.0, -1.0]);
/// match state.ask() {
///     Step::Evaluate { x } => assert_eq!(x, &vec![1.0, -1.0]),
///     Step::Converged(t) => panic!("nothing is evaluated yet, got {t:?}"),
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step<'a, V> {
    /// Compute `f(x)` and its gradient, then call [`BfgsState::tell`].
    Evaluate {
        /// The point to evaluate, borrowed from the state.
        x: &'a V,
    },
    /// The iteration is over.
    Converged(Termination),
}

/// The line search in progress: none, `wolfe1` (Moré–Thuente with its trial counting) or the `wolfe2` fallback (zoom).
#[derive(Clone, Debug)]
enum Search {
    None,
    Wolfe1 {
        ls: MoreThuente,
        trials: Wolfe1Trials,
    },
    // constructed by the fallback of the next commit
    #[allow(dead_code)]
    Wolfe2 {
        ls: Zoom,
    },
}

/// The state of a BFGS run: iterate, gradient, direction and the dense inverse Hessian
/// approximation ([`InverseHessian`], host memory).
///
/// **Dense BFGS is host-only because its state is dense.** `V` must therefore expose its entries (`AsRef<[f64]>`,
/// `AsMut<[f64]>`) because the dense matrix product `H g` needs them; this is a bound of this state alone, not of
/// [`Vector`] and not of [`Optimizer`](crate::Optimizer) (decision on #42: `AsRef<[f64]>` is a host-memory promise that
/// every future device `Vector` would have to fake; revisit when `tenferro-optimize` needs a device BFGS).
///
/// # Examples
///
/// ```
/// use minimize::bfgs::{BfgsConfig, BfgsState};
///
/// let cfg = BfgsConfig::scipy_default(2);
/// let state = BfgsState::new(&cfg, &mut (), vec![1.0, -1.0]);
/// assert_eq!(state.x(), &vec![1.0, -1.0]);
/// assert_eq!((state.iterations(), state.evaluations()), (0, 0));
/// assert_eq!(state.inverse_hessian().dim(), 2);
/// ```
#[derive(Clone, Debug)]
pub struct BfgsState<V> {
    x: V,
    f: f64,
    g: V,
    p: V,
    h: InverseHessian,
    // Workspace, allocated in `new` (cloned from `x0`).
    x_trial: V,
    s: V,
    y: V,
    // The search in progress (plain data, no allocation), its `φ'(0) = gᵀp`, and SciPy's `old_old_fval` (the value at the
    // previous iterate, or `f₀ + ‖g₀‖₂/2` for the first search).
    search: Search,
    #[allow(dead_code)] // read by the fallback of the next commit
    gd0: f64,
    f_old: f64,
    iterations: usize,
    nfev: usize,
    njev: usize,
    terminated: Option<Termination>,
}

impl<V: Vector + AsRef<[f64]> + AsMut<[f64]>> BfgsState<V> {
    /// A state at `x0` with `H = I`; nothing is evaluated yet. The workspace is allocated here
    /// by cloning `x0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use minimize::bfgs::{BfgsConfig, BfgsState};
    ///
    /// let cfg = BfgsConfig::scipy_default(3);
    /// let state = BfgsState::new(&cfg, &mut (), vec![0.0; 3]);
    /// assert_eq!(state.inverse_hessian().dim(), 3);
    /// ```
    pub fn new(_cfg: &BfgsConfig, _ctx: &mut V::Ctx, x0: V) -> Self {
        let n = x0.as_ref().len();
        Self {
            g: x0.clone(),
            p: x0.clone(),
            x_trial: x0.clone(),
            s: x0.clone(),
            y: x0.clone(),
            x: x0,
            f: f64::NAN,
            h: InverseHessian::identity(n),
            search: Search::None,
            gd0: f64::NAN,
            f_old: f64::NAN,
            iterations: 0,
            nfev: 0,
            njev: 0,
            terminated: None,
        }
    }

    /// What to do next: evaluate a point, or the run is over.
    ///
    /// # Examples
    ///
    /// ```
    /// use minimize::bfgs::{BfgsConfig, BfgsState, Step};
    ///
    /// let cfg = BfgsConfig::scipy_default(1);
    /// let state = BfgsState::new(&cfg, &mut (), vec![2.0]);
    /// assert!(matches!(state.ask(), Step::Evaluate { .. }));
    /// ```
    pub fn ask(&self) -> Step<'_, V> {
        match self.terminated {
            Some(t) => Step::Converged(t),
            None => Step::Evaluate { x: &self.x_trial },
        }
    }

    /// Passes `f` and the gradient at the point last asked; the next [`ask`](Self::ask) says what is next. Calling it
    /// after [`Step::Converged`] does nothing.
    ///
    /// `tell` follows [`ask`](Self::ask): the values are those of the point that call returned, and `grad` must have the
    /// length of `x0`. A length mismatch is a programming error: it is caught by a `debug_assert!`, and a release build
    /// ends the run with [`Termination::NonFiniteValue`] instead of reading past a slice.
    ///
    /// # Examples
    ///
    /// ```
    /// use minimize::bfgs::{BfgsConfig, BfgsState, Step};
    ///
    /// let cfg = BfgsConfig::scipy_default(1);
    /// let mut state = BfgsState::new(&cfg, &mut (), vec![2.0]);
    /// // f(x) = x^2 / 2 at x = 2: f = 2, g = 2
    /// state.tell(&cfg, &mut (), 2.0, &vec![2.0]);
    /// assert!(matches!(state.ask(), Step::Evaluate { x } if x[0] != 2.0));
    /// ```
    pub fn tell(&mut self, cfg: &BfgsConfig, ctx: &mut V::Ctx, f: f64, grad: &V) {
        if self.terminated.is_some() {
            return;
        }
        let ok = grad.as_ref().len() == self.x.as_ref().len();
        debug_assert!(ok, "tell: grad must have the length of x0");
        if !ok {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        self.nfev += 1;
        self.njev += 1;
        if self.nfev == 1 {
            self.tell_start(cfg, ctx, f, grad);
        } else {
            self.tell_trial(cfg, ctx, f, grad);
        }
    }

    /// The last accepted iterate (`x0` before the first iteration).
    ///
    /// # Examples
    ///
    /// ```
    /// # use minimize::bfgs::{BfgsConfig, BfgsState};
    /// let state = BfgsState::new(&BfgsConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.x(), &vec![3.0]);
    /// ```
    pub fn x(&self) -> &V {
        &self.x
    }

    /// `f` at [`x`](Self::x); NaN before the first `tell`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use minimize::bfgs::{BfgsConfig, BfgsState};
    /// let state = BfgsState::new(&BfgsConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert!(state.f().is_nan());
    /// ```
    pub fn f(&self) -> f64 {
        self.f
    }

    /// The gradient at [`x`](Self::x).
    ///
    /// # Examples
    ///
    /// ```
    /// # use minimize::bfgs::{BfgsConfig, BfgsState};
    /// let state = BfgsState::new(&BfgsConfig::scipy_default(2), &mut (), vec![3.0, 4.0]);
    /// assert_eq!(state.grad().len(), 2);
    /// ```
    pub fn grad(&self) -> &V {
        &self.g
    }

    /// The search direction `p = −H g` of the current iteration.
    ///
    /// # Examples
    ///
    /// ```
    /// # use minimize::bfgs::{BfgsConfig, BfgsState};
    /// let state = BfgsState::new(&BfgsConfig::scipy_default(2), &mut (), vec![3.0, 4.0]);
    /// assert_eq!(state.direction().len(), 2);
    /// ```
    pub fn direction(&self) -> &V {
        &self.p
    }

    /// Accepted iterations (SciPy's `nit`).
    ///
    /// # Examples
    ///
    /// ```
    /// # use minimize::bfgs::{BfgsConfig, BfgsState};
    /// let state = BfgsState::new(&BfgsConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.iterations(), 0);
    /// ```
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Evaluations passed to [`tell`](Self::tell) so far (SciPy's `nfev`).
    ///
    /// # Examples
    ///
    /// ```
    /// # use minimize::bfgs::{BfgsConfig, BfgsState};
    /// let state = BfgsState::new(&BfgsConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.evaluations(), 0);
    /// ```
    pub fn evaluations(&self) -> usize {
        self.nfev
    }

    /// Gradient evaluations SciPy would count (its `njev`): the start, every `wolfe1` trial, every gradient request of the
    /// `wolfe2` search and the gradient fetched for a step of `wolfe2` that is its last trial, and never a point answered from the
    /// cache of the last evaluation. The ask/tell caller computes a gradient on every [`tell`](Self::tell) anyway, so this is a
    /// parity counter with SciPy's `njev`, not a cost: [`evaluations`](Self::evaluations) is the number of tells.
    ///
    /// # Examples
    ///
    /// ```
    /// # use minimize::bfgs::{BfgsConfig, BfgsState};
    /// let state = BfgsState::new(&BfgsConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.gradient_requests(), 0);
    /// ```
    pub fn gradient_requests(&self) -> usize {
        self.njev
    }

    /// Why the run ended, `None` while it is running.
    ///
    /// # Examples
    ///
    /// ```
    /// # use minimize::bfgs::{BfgsConfig, BfgsState};
    /// let state = BfgsState::new(&BfgsConfig::scipy_default(1), &mut (), vec![3.0]);
    /// assert_eq!(state.termination(), None);
    /// ```
    pub fn termination(&self) -> Option<super::Termination> {
        self.terminated
    }

    /// The current inverse Hessian approximation `H` (`H = I` before the first update).
    ///
    /// # Examples
    ///
    /// ```
    /// # use minimize::bfgs::{BfgsConfig, BfgsState};
    /// let state = BfgsState::new(&BfgsConfig::scipy_default(2), &mut (), vec![3.0, 4.0]);
    /// let h = state.inverse_hessian();
    /// assert_eq!((h.get(0, 0), h.get(0, 1), h.get(1, 1)), (Some(1.0), Some(0.0), Some(1.0)));
    /// ```
    pub fn inverse_hessian(&self) -> &InverseHessian {
        &self.h
    }
}

impl<V: Vector + AsRef<[f64]> + AsMut<[f64]>> BfgsState<V> {
    /// The evaluation at `x0`: finiteness, gradient test, first search.
    fn tell_start(&mut self, cfg: &BfgsConfig, ctx: &mut V::Ctx, f: f64, grad: &V) {
        // `norm_inf` is NaN for a NaN entry and infinite for an infinite one.
        let gnorm = grad.norm_inf(ctx);
        if !(f.is_finite() && gnorm.is_finite()) {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        self.f = f;
        self.g.clone_from(grad);
        if gnorm <= cfg.gtol() {
            self.terminated = Some(Termination::GradTol);
            return;
        }
        // SciPy: `old_old_fval = old_fval + norm(gfk) / 2`
        self.f_old = f + grad.norm(ctx) / 2.0;
        self.start_search(cfg, ctx);
    }

    /// An evaluation at a trial point of the search in progress.
    fn tell_trial(&mut self, cfg: &BfgsConfig, ctx: &mut V::Ctx, f: f64, grad: &V) {
        let dphi = grad.dot(ctx, &self.p);
        let next = match &mut self.search {
            Search::Wolfe1 { ls, trials } => trials.tell(ls, cfg.line_search(), f, dphi),
            Search::Wolfe2 { .. } | Search::None => return,
        };
        match next {
            Wolfe1Next::Evaluate { alpha } => self.set_trial(ctx, alpha),
            // `wolfe1` returned `None` (limit of trials): SciPy would call `wolfe2`
            Wolfe1Next::MaxIter => self.search_failed(),
            Wolfe1Next::Done(t) => match t.reason {
                Reason::NonFiniteValue => self.terminated = Some(Termination::NonFiniteValue),
                r if r.is_converged() => self.accept(cfg, ctx, f, grad, t.alpha),
                _ => self.search_failed(),
            },
        }
    }

    /// `x_trial = x + α p`.
    fn set_trial(&mut self, ctx: &mut V::Ctx, alpha: f64) {
        self.x_trial.clone_from(&self.x);
        self.x_trial.axpy(ctx, alpha, &self.p);
    }

    /// Takes the converged trial `(x_trial, f, grad)` as the iterate and runs SciPy's tests and the update in its order.
    fn accept(&mut self, cfg: &BfgsConfig, ctx: &mut V::Ctx, f: f64, grad: &V, alpha: f64) {
        // s = α p, y = g₊ − g (before g is overwritten)
        self.s.clone_from(&self.p);
        self.s.scale(ctx, alpha);
        self.y.clone_from(grad);
        self.y.axpy(ctx, -1.0, &self.g);
        // SciPy: `old_old_fval` is the value at the start of the search, `old_fval` the new one
        self.f_old = self.f;
        self.x.clone_from(&self.x_trial);
        self.g.clone_from(grad);
        self.f = f;
        self.search = Search::None;
        self.iterations += 1;
        let done = self.iterations >= cfg.maxiter();

        let finish = |t: Termination| if done { Termination::MaxIter } else { t };
        if self.g.norm_inf(ctx) <= cfg.gtol() {
            self.terminated = Some(finish(Termination::GradTol));
            return;
        }
        let xr = cfg.xrtol();
        if alpha * self.p.norm(ctx) <= xr * (xr + self.x.norm(ctx)) {
            self.terminated = Some(finish(Termination::StepTol));
            return;
        }
        // A non-finite `f` cannot reach this point (the search refuses it), SciPy's test of it has no counterpart.
        // `yᵀs <= 0` is not reachable with strong Wolfe steps; if rounding gets here anyway the pair is skipped
        // (`H` unchanged, so it stays positive definite) rather than turned into SciPy's `ρ = 1000`.
        let _ = inverse_update(&mut self.h, self.s.as_ref(), self.y.as_ref());
        if done {
            self.terminated = Some(Termination::MaxIter);
            return;
        }
        self.start_search(cfg, ctx);
    }

    /// `p = −H g`, then the first trial of a new search with SciPy's initial step.
    fn start_search(&mut self, cfg: &BfgsConfig, ctx: &mut V::Ctx) {
        if neg_apply(&self.h, self.g.as_ref(), self.p.as_mut()).is_err() {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        let gd0 = self.g.dot(ctx, &self.p);
        if !gd0.is_finite() {
            self.terminated = Some(Termination::NonFiniteValue);
            return;
        }
        // the first-trial formula of `scalar_search_wolfe1`, at every iteration
        let alpha0 = initial_step(self.f, Some(self.f_old), gd0);
        self.gd0 = gd0;
        // `MoreThuente::start` always answers `Evaluate` (the search cannot be done before its first trial), so only the
        // `Err` case (an invalid start: a non-descent direction or a bad step) needs a second branch.
        if let Ok((ls, LsStep::Evaluate { alpha })) =
            MoreThuente::start(cfg.line_search(), self.f, gd0, alpha0)
        {
            self.search = Search::Wolfe1 {
                ls,
                trials: Wolfe1Trials::new(WOLFE1_MAXITER),
            };
            self.set_trial(ctx, alpha);
        } else {
            self.search_failed();
        }
    }

    /// `wolfe1` returned `None`: SciPy would call `wolfe2`, this port stops; the iterate was never overwritten.
    fn search_failed(&mut self) {
        self.search = Search::None;
        self.terminated = Some(Termination::LineSearchFailed);
    }
}
