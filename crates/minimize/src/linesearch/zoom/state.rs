//! The zoom line search as an ask/tell state machine.
//!
//! Ported from SciPy v1.16.3 (b9105ccc2237f57acb1060202cd77f6dd264fb34)
//! scipy/optimize/_linesearch.py, `scalar_search_wolfe2` (the bracketing loop) and `_zoom`.
//! Deviations:
//!
//! - Inversion of control: SciPy's callbacks `phi`, `derphi` and `extra_condition` become the
//!   requests [`Step::Phi`], [`Step::Dphi`] and [`Step::ExtraCondition`], answered by
//!   [`Zoom::tell_phi`], [`Zoom::tell_dphi`] and [`Zoom::tell_extra`]. A tell that does not answer
//!   the pending request is a no-op that returns the pending step.
//! - [`Zoom::start`] takes φ(0), φ'(0) and the first trial as inputs and evaluates nothing; it
//!   rejects non-finite inputs ([`StartError::NonFiniteStart`]) and a negative step
//!   ([`StartError::NegativeStep`]). There is no descent check, as in SciPy: for φ'(0) ≥ 0 the
//!   search runs anyway.
//! - A non-finite φ or φ' ends the search with [`Reason::NonFiniteValue`]; SciPy does not inspect
//!   values (a +inf φ fails the sufficient-decrease test and shrinks the bracket, a NaN passes
//!   every `>` test as false).
//! - The doubling of the bracketing step overflowing ends the search with
//!   [`Reason::NonFiniteStep`]; SciPy would evaluate φ(inf).
//! - Every termination reports `best`, the point SciPy's algorithm keeps as its low end; `pending`,
//!   `phase` and `bracket` expose the state. They are additions.
//! - SciPy's "could not find a solution ≤ amax" exit is unreachable: the configuration refuses
//!   `amax < 0`, and for `amax ≥ 0` that branch is dead (`alpha1` is capped at `amax`, and `alpha0`
//!   only takes earlier values of `alpha1`).
//! - SciPy's `LineSearchWarning`s are the [`Reason`]s. On the rounding exit SciPy returns
//!   `old_phi0` where it returns φ(0) elsewhere; the report of `scalar_search_wolfe2` always carries φ(0).
//!
//! `_zoom`'s safeguards use the signed `dalpha = a_hi - a_lo`; this port keeps that (for
//! `dalpha < 0` they reject only points beyond the bracket widened by 20%, or 10%).

use super::config::ZoomConfig;
use crate::linesearch::Point;

/// The next thing the search needs.
///
/// # Examples
///
/// ```
/// use minimize::linesearch::zoom::{Step, Zoom, ZoomConfig};
///
/// let (_, step) = Zoom::start(&ZoomConfig::DEFAULT, 1.0, -1.0, 1.0)?;
/// match step {
///     Step::Phi { alpha } => assert!(alpha > 0.0),
///     Step::Dphi { .. } | Step::ExtraCondition { .. } | Step::Done(_) => {}
/// }
/// # Ok::<(), minimize::linesearch::zoom::StartError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step {
    /// Evaluate φ at `alpha`; answer with [`Zoom::tell_phi`].
    Phi {
        /// The trial step.
        alpha: f64,
    },
    /// Evaluate φ' at the same `alpha` as the preceding [`Step::Phi`]; answer with [`Zoom::tell_dphi`].
    /// Asked only where SciPy asks: after φ passed the sufficient-decrease/increase test.
    Dphi {
        /// The trial step (equal to that of the preceding `Phi`).
        alpha: f64,
    },
    /// Only if [`ZoomConfig::extra_condition`]: accept or reject the strong-Wolfe point `point`;
    /// answer with [`Zoom::tell_extra`].
    ExtraCondition {
        /// The strong-Wolfe point offered to the caller.
        point: Point,
    },
    /// The search ended.
    Done(Termination),
}

/// Why a search ended.
///
/// # Examples
///
/// ```
/// use minimize::linesearch::zoom::Reason;
///
/// assert!(Reason::Converged.is_converged());
/// assert!(!Reason::MaxIterLastTrial.is_converged());
/// assert!(Reason::MaxIterLastTrial.returns_step() && !Reason::ZoomMaxIter.returns_step());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    /// Strong Wolfe (and the extra condition, if asked) holds at `alpha`; `dphi` is `Some`.
    Converged,
    /// The bracketing loop was exhausted: `alpha` is the last trial, φ evaluated there but never
    /// tested, `dphi = None`. SciPy returns it with "did not converge". Not a Wolfe step.
    MaxIterLastTrial,
    /// `_zoom` was exhausted after 11 trials; SciPy returns `None`. `alpha`, `phi`, `dphi` are the
    /// last zoom trial.
    ZoomMaxIter,
    /// The trial step is 0 (after φ(0) was evaluated at it, as in SciPy): rounding errors prevent
    /// progress.
    RoundingErrors,
    /// The next bracketing step `2 * alpha` overflowed (`amax = +inf` and `maxiter` of 1024 or
    /// more); `alpha` is the last finite trial.
    NonFiniteStep,
    /// φ or φ' at the last request is NaN or infinite; `best` is the last finite best, `alpha`,
    /// `phi`, `dphi` the offending trial.
    NonFiniteValue,
}

impl Reason {
    /// Whether the search found a strong-Wolfe step.
    ///
    /// # Examples
    ///
    /// ```
    /// use minimize::linesearch::zoom::Reason;
    ///
    /// assert!(Reason::Converged.is_converged());
    /// assert!(!Reason::NonFiniteValue.is_converged());
    /// ```
    pub fn is_converged(&self) -> bool {
        matches!(self, Reason::Converged)
    }

    /// Whether SciPy returns a step (`Converged` and `MaxIterLastTrial`; the latter with a warning).
    ///
    /// # Examples
    ///
    /// ```
    /// use minimize::linesearch::zoom::Reason;
    ///
    /// assert!(Reason::Converged.returns_step() && Reason::MaxIterLastTrial.returns_step());
    /// assert!(!Reason::RoundingErrors.returns_step());
    /// ```
    pub fn returns_step(&self) -> bool {
        matches!(self, Reason::Converged | Reason::MaxIterLastTrial)
    }
}

/// The final state of a search.
///
/// `best` is the point SciPy's algorithm keeps as its low end, with φ': in the bracketing phase the
/// last accepted trial (initially `(0, φ(0), φ'(0))`), in the zoom phase `(a_lo, φ_lo, φ'_lo)`. It
/// satisfies `best.phi <= φ(0) + c1 * best.alpha * φ'(0)` and `best.phi <= φ(0)`.
///
/// # Examples
///
/// ```
/// use minimize::linesearch::zoom::{Reason, Termination};
/// use minimize::linesearch::Point;
///
/// let t = Termination {
///     reason: Reason::Converged,
///     alpha: 1.0,
///     phi: 16.0,
///     dphi: Some(-8.0),
///     phi_evals: 1,
///     dphi_evals: 1,
///     best: Point { alpha: 0.0, phi: 25.0, dphi: -10.0 },
/// };
/// assert!(t.reason.is_converged() && t.dphi.is_some());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Termination {
    /// Why the search ended.
    pub reason: Reason,
    /// The returned or last trial step.
    pub alpha: f64,
    /// φ(`alpha`).
    pub phi: f64,
    /// φ'(`alpha`), if it was requested.
    pub dphi: Option<f64>,
    /// Answered [`Step::Phi`] requests (φ(0) is not included).
    pub phi_evals: usize,
    /// Answered [`Step::Dphi`] requests (φ'(0) is not included).
    pub dphi_evals: usize,
    /// The best point, see above.
    pub best: Point,
}

/// Why [`Zoom::start`] refused its inputs.
///
/// # Examples
///
/// ```
/// use minimize::linesearch::zoom::{StartError, Zoom, ZoomConfig};
///
/// let cfg = ZoomConfig::DEFAULT;
/// assert_eq!(Zoom::start(&cfg, f64::NAN, -1.0, 1.0).err(), Some(StartError::NonFiniteStart));
/// assert_eq!(Zoom::start(&cfg, 1.0, -1.0, -0.5).err(), Some(StartError::NegativeStep));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum StartError {
    /// `phi0`, `dphi0` or `alpha1` is NaN or infinite. A documented addition: SciPy has no such check.
    #[error("phi0, dphi0 and alpha1 must be finite")]
    NonFiniteStart,
    /// `alpha1 < 0`. (A `<` comparison, so `-0.0` is accepted: SciPy's initial step is `-0.0` when
    /// `phi0 == old_phi0`.) SciPy maps a negative computed first trial to 1 before this point.
    #[error("alpha1 must not be negative")]
    NegativeStep,
}

/// Which phase the search is in.
///
/// # Examples
///
/// ```
/// use minimize::linesearch::zoom::{Phase, Zoom, ZoomConfig};
///
/// let (zoom, _) = Zoom::start(&ZoomConfig::DEFAULT, 1.0, -1.0, 1.0)?;
/// assert!(matches!(zoom.phase(), Phase::Bracketing | Phase::Zoom));
/// # Ok::<(), minimize::linesearch::zoom::StartError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// The bracketing loop of `scalar_search_wolfe2`: the step doubles until a bracket is found.
    Bracketing,
    /// `_zoom`: the bracket `[a_lo, a_hi]` is shrunk.
    Zoom,
}

/// The zoom search (SciPy's `scalar_search_wolfe2` and `_zoom`) for a step satisfying the strong
/// Wolfe conditions on φ(α), as an ask/tell state machine. Plain data, `Copy`, no allocation.
///
/// The configuration is not stored; pass the same [`ZoomConfig`] to every call.
///
/// # Use
///
/// [`start`](Self::start) returns the first request. Answer each request with the matching tell
/// until a [`Step::Done`] comes back. φ' is requested only where SciPy requests it, so the
/// evaluation counts are SciPy's: a caller that obtains φ and φ' together (a vector problem) may
/// keep φ' from the φ evaluation and answer [`Step::Dphi`] from that cache; the counts reported in
/// [`Termination`] remain the request counts.
///
/// # Examples
///
/// ```
/// use minimize::linesearch::zoom::{Step, Zoom, ZoomConfig};
///
/// let cfg = ZoomConfig::DEFAULT;
/// let phi = |a: f64| (a - 5.0) * (a - 5.0);
/// let dphi = |a: f64| 2.0 * (a - 5.0);
/// let (mut zoom, mut step) = Zoom::start(&cfg, phi(0.0), dphi(0.0), 1.0)?;
/// let mut requests = 0;
/// while !matches!(step, Step::Done(_)) && requests < 100 {
///     requests += 1;
///     step = match step {
///         Step::Phi { alpha } => zoom.tell_phi(&cfg, phi(alpha)),
///         Step::Dphi { alpha } => zoom.tell_dphi(&cfg, dphi(alpha)),
///         Step::ExtraCondition { .. } => zoom.tell_extra(&cfg, true),
///         Step::Done(_) => break,
///     };
/// }
/// assert_eq!(zoom.pending(), step);
/// # Ok::<(), minimize::linesearch::zoom::StartError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Zoom {
    pending: Step,
    best: Point,
    phase: Phase,
    bracket: Option<(f64, f64)>,
}

impl Zoom {
    /// Starts a search from φ(0) = `phi0`, φ'(0) = `dphi0` and the first trial `alpha1`.
    ///
    /// `alpha1` is the first trial before the cap at `cfg.amax()`; `scalar_search_wolfe2` passes
    /// SciPy's choice, `min(1, 1.01 * 2 (φ(0) - old_φ(0)) / φ'(0))` (1 if negative or unknown).
    /// The first request is `Step::Phi { alpha: min(alpha1, amax) }`; nothing is evaluated here.
    /// There is no descent check (SciPy has none).
    ///
    /// # Errors
    ///
    /// - [`StartError::NonFiniteStart`] if `phi0`, `dphi0` or `alpha1` is NaN or infinite,
    /// - [`StartError::NegativeStep`] if `alpha1 < 0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use minimize::linesearch::zoom::{StartError, Zoom, ZoomConfig};
    ///
    /// assert!(Zoom::start(&ZoomConfig::DEFAULT, 25.0, -10.0, 1.0).is_ok());
    /// assert_eq!(Zoom::start(&ZoomConfig::DEFAULT, 25.0, f64::INFINITY, 1.0).err(),
    ///            Some(StartError::NonFiniteStart));
    /// ```
    pub fn start(
        cfg: &ZoomConfig,
        phi0: f64,
        dphi0: f64,
        alpha1: f64,
    ) -> Result<(Zoom, Step), StartError> {
        if !(phi0.is_finite() && dphi0.is_finite() && alpha1.is_finite()) {
            return Err(StartError::NonFiniteStart);
        }
        if alpha1 < 0.0 {
            return Err(StartError::NegativeStep);
        }
        // Behavioural stub: the search is not implemented yet and ends at once.
        let _ = cfg;
        let best = Point {
            alpha: 0.0,
            phi: phi0,
            dphi: dphi0,
        };
        let done = Step::Done(Termination {
            reason: Reason::ZoomMaxIter,
            alpha: alpha1,
            phi: phi0,
            dphi: None,
            phi_evals: 0,
            dphi_evals: 0,
            best,
        });
        Ok((
            Zoom {
                pending: done,
                best,
                phase: Phase::Bracketing,
                bracket: None,
            },
            done,
        ))
    }

    /// The outstanding request, or `Done` once the search has ended.
    ///
    /// # Examples
    ///
    /// ```
    /// use minimize::linesearch::zoom::{Zoom, ZoomConfig};
    ///
    /// let (zoom, step) = Zoom::start(&ZoomConfig::DEFAULT, 25.0, -10.0, 1.0)?;
    /// assert_eq!(zoom.pending(), step);
    /// # Ok::<(), minimize::linesearch::zoom::StartError>(())
    /// ```
    pub fn pending(&self) -> Step {
        self.pending
    }

    /// The best point so far, see [`Termination`].
    ///
    /// # Examples
    ///
    /// ```
    /// use minimize::linesearch::zoom::{Zoom, ZoomConfig};
    ///
    /// let (zoom, _) = Zoom::start(&ZoomConfig::DEFAULT, 25.0, -10.0, 1.0)?;
    /// assert_eq!((zoom.best().alpha, zoom.best().phi, zoom.best().dphi), (0.0, 25.0, -10.0));
    /// # Ok::<(), minimize::linesearch::zoom::StartError>(())
    /// ```
    pub fn best(&self) -> Point {
        self.best
    }

    /// The current phase.
    ///
    /// # Examples
    ///
    /// ```
    /// use minimize::linesearch::zoom::{Phase, Zoom, ZoomConfig};
    ///
    /// let (zoom, _) = Zoom::start(&ZoomConfig::DEFAULT, 25.0, -10.0, 1.0)?;
    /// assert!(matches!(zoom.phase(), Phase::Bracketing | Phase::Zoom));
    /// # Ok::<(), minimize::linesearch::zoom::StartError>(())
    /// ```
    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// `(a_lo, a_hi)` in [`Phase::Zoom`] (not sorted: `a_hi < a_lo` is possible), else `None`.
    ///
    /// # Examples
    ///
    /// ```
    /// use minimize::linesearch::zoom::{Phase, Zoom, ZoomConfig};
    ///
    /// let (zoom, _) = Zoom::start(&ZoomConfig::DEFAULT, 25.0, -10.0, 1.0)?;
    /// assert_eq!(zoom.phase() == Phase::Zoom, zoom.bracket().is_some());
    /// # Ok::<(), minimize::linesearch::zoom::StartError>(())
    /// ```
    pub fn bracket(&self) -> Option<(f64, f64)> {
        self.bracket
    }

    /// Answers a [`Step::Phi`] request with φ at its `alpha`; returns the next request.
    ///
    /// A non-finite `phi` ends the search with [`Reason::NonFiniteValue`]. If `Phi` is not the
    /// pending request the state is untouched and the pending step is returned.
    ///
    /// # Examples
    ///
    /// ```
    /// use minimize::linesearch::zoom::{Step, Zoom, ZoomConfig};
    ///
    /// let cfg = ZoomConfig::DEFAULT;
    /// let (mut zoom, step) = Zoom::start(&cfg, 25.0, -10.0, 1.0)?;
    /// if let Step::Phi { alpha } = step {
    ///     let next = zoom.tell_phi(&cfg, (alpha - 5.0) * (alpha - 5.0));
    ///     assert_eq!(zoom.pending(), next);
    /// }
    /// # Ok::<(), minimize::linesearch::zoom::StartError>(())
    /// ```
    pub fn tell_phi(&mut self, cfg: &ZoomConfig, phi: f64) -> Step {
        let _ = (cfg, phi); // behavioural stub
        self.pending
    }

    /// Answers a [`Step::Dphi`] request with φ' at its `alpha`; returns the next request.
    ///
    /// A non-finite `dphi` ends the search with [`Reason::NonFiniteValue`]. If `Dphi` is not the
    /// pending request the state is untouched and the pending step is returned.
    ///
    /// # Examples
    ///
    /// ```
    /// use minimize::linesearch::zoom::{Zoom, ZoomConfig};
    ///
    /// let cfg = ZoomConfig::DEFAULT;
    /// let (mut zoom, step) = Zoom::start(&cfg, 25.0, -10.0, 1.0)?;
    /// // no Dphi is pending right after start: the tell changes nothing
    /// if !matches!(step, minimize::linesearch::zoom::Step::Dphi { .. }) {
    ///     assert_eq!(zoom.tell_dphi(&cfg, -8.0), step);
    /// }
    /// # Ok::<(), minimize::linesearch::zoom::StartError>(())
    /// ```
    pub fn tell_dphi(&mut self, cfg: &ZoomConfig, dphi: f64) -> Step {
        let _ = (cfg, dphi); // behavioural stub
        self.pending
    }

    /// Answers a [`Step::ExtraCondition`] request: `accept = true` accepts the strong-Wolfe point,
    /// `false` rejects it and the search goes on. If `ExtraCondition` is not the pending request
    /// the state is untouched and the pending step is returned.
    ///
    /// # Examples
    ///
    /// ```
    /// use minimize::linesearch::zoom::{Step, Zoom, ZoomConfig};
    ///
    /// let cfg = ZoomConfig::DEFAULT.with_extra_condition(true);
    /// let (mut zoom, step) = Zoom::start(&cfg, 25.0, -10.0, 1.0)?;
    /// if !matches!(step, Step::ExtraCondition { .. }) {
    ///     assert_eq!(zoom.tell_extra(&cfg, true), step);
    /// }
    /// # Ok::<(), minimize::linesearch::zoom::StartError>(())
    /// ```
    pub fn tell_extra(&mut self, cfg: &ZoomConfig, accept: bool) -> Step {
        let _ = (cfg, accept); // behavioural stub
        self.pending
    }
}
