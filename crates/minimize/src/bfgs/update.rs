//! The BFGS update of the inverse Hessian approximation.
//!
//! Written independently from the formula `H' = (I − ρ s yᵀ) H (I − ρ y sᵀ) + ρ s sᵀ`,
//! `ρ = 1/(yᵀs)` (Nocedal & Wright, *Numerical Optimization*, the BFGS inverse update; SciPy's
//! `_minimize_bfgs` evaluates the same expression). Dense products go through `colmat`, behind [`InverseHessian`] (no `colmat` type is public).
//!
//! **Red stage:** [`inverse_update`] checks its arguments and leaves `H` unchanged.

use super::inverse_hessian::InverseHessian;

/// Why [`inverse_update`] refused a pair.
///
/// # Examples
///
/// ```
/// use super::inverse_hessian::InverseHessian;
/// use minimize::bfgs::{inverse_update, UpdateError};
///
/// let mut h = Mat::<f64>::identity(2, 2);
/// assert_eq!(inverse_update(&mut h, &[1.0], &[1.0, 2.0]), Err(UpdateError::DimensionMismatch));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum UpdateError {
    /// `h` is not square of the dimension of `s` and `y`, or `s` and `y` differ in length.
    #[error("h must be n x n and s, y of length n")]
    DimensionMismatch,
    /// `yᵀs <= 0`: the update needs `ρ = 1/(yᵀs) > 0` to keep `H` positive definite. SciPy applies `ρ = 1000` at exactly 0 and
    /// the formula as it stands for a negative `yᵀs`; this crate does not (decision on #42): the pair is refused and `H` is
    /// left unchanged. A boundary note, not a `tell` path: strong Wolfe steps have `yᵀs > 0`.
    #[error("the curvature yᵀs must be positive")]
    NonPositiveCurvature,
}

/// Applies the BFGS update to the inverse Hessian approximation `h` in place.
///
/// For `yᵀs > 0` and a symmetric positive definite `h` the result is symmetric positive definite
/// and satisfies the secant equation `h' y = s`.
///
/// # Errors
///
/// - [`UpdateError::DimensionMismatch`] if `h` is not `n × n` for `s.len() == y.len() == n`,
/// - [`UpdateError::NonPositiveCurvature`] if `yᵀs <= 0`.
///
/// # Examples
///
/// ```
/// use super::inverse_hessian::InverseHessian;
/// use minimize::bfgs::inverse_update;
///
/// let mut h = Mat::<f64>::identity(2, 2);
/// let (s, y) = ([1.0, 0.0], [2.0, 0.0]);
/// inverse_update(&mut h, &s, &y)?;
/// // secant equation: h y = s
/// let hv = h.to_row_major();
/// assert!((hv[0] * y[0] + hv[1] * y[1] - s[0]).abs() < 1e-15);
/// assert!((hv[2] * y[0] + hv[3] * y[1] - s[1]).abs() < 1e-15);
/// # Ok::<(), minimize::bfgs::UpdateError>(())
/// ```
pub fn inverse_update(h: &mut InverseHessian, s: &[f64], y: &[f64]) -> Result<(), UpdateError> {
    let n = s.len();
    if y.len() != n || h.dim() != n {
        return Err(UpdateError::DimensionMismatch);
    }
    Ok(())
}

/// The search direction `p = −H g` of the BFGS iteration, for the inverse Hessian approximation `h`.
///
/// **Red stage:** the stub returns zeros.
///
/// # Errors
///
/// [`UpdateError::DimensionMismatch`] if `h` is not `n × n` for `g.len() == n`.
///
/// # Examples
///
/// ```
/// use super::inverse_hessian::InverseHessian;
/// use minimize::bfgs::search_direction;
///
/// let h = Mat::<f64>::identity(2, 2);
/// assert_eq!(search_direction(&h, &[3.0, -4.0])?, vec![-3.0, 4.0]);
/// # Ok::<(), minimize::bfgs::UpdateError>(())
/// ```
pub fn search_direction(h: &InverseHessian, g: &[f64]) -> Result<Vec<f64>, UpdateError> {
    let n = g.len();
    if h.dim() != n {
        return Err(UpdateError::DimensionMismatch);
    }
    Ok(vec![0.0; n])
}
