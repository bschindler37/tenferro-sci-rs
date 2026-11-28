//! The exponential integrals E₁ and Ei and the scaled E₁ for real `x`, for `f64`.
//!
//! Ported from xsf `include/xsf/expint.h` (`exp1`, `expi`, `scaled_exp1` and its
//! helper `detail::expint1_factor_cont_frac`; the real-argument overloads only)
//! at commit `31177fd9a458539cf05c04d215341245d0245e53`. `exp1` and `expi` are
//! xsf's translations of the Fortran routines `E1XB` and `EIXZ` of Zhang and Jin,
//! "Computation of Special Functions" (Wiley, 1996); see
//! `LICENSE-NOTICE-zhang-jin-specfun`. `scaled_exp1` was written for SciPy
//! (xsf, BSD-3-Clause, `LICENSE-BSD-3-Clause-xsf`).
//!
//! The Cephes constants `MAXLOG` and `SCIPY_EULER` come from `xsf::consts`.

use super::consts::{MAXLOG, SCIPY_EULER};

/// E₁(x) for real `x`: `+∞` at 0, NaN for `x < 0`.
pub(crate) fn exp1(x: f64) -> f64 {
    const GA: f64 = SCIPY_EULER;

    if x == 0.0 {
        return f64::INFINITY;
    }
    if x <= 1.0 {
        let mut e1 = 1.0;
        let mut r = 1.0;
        for k in 1..26 {
            let k = f64::from(k);
            r = -r * k * x / (k + 1.0).powi(2);
            e1 += r;
            if r.abs() <= e1.abs() * 1e-15 {
                break;
            }
        }
        return -GA - x.ln() + x * e1;
    }
    // `(int)(80.0 / x)`; for NaN, C++ is undefined here and Rust gives 0.
    let m = 20 + (80.0 / x) as i32;
    let mut t0 = 0.0;
    for k in (1..=m).rev() {
        let k = f64::from(k);
        t0 = k / (1.0 + k / (x + t0));
    }
    let t = 1.0 / (x + t0);
    (-x).exp() * t
}

/// Ei(x) for real `x`: `-∞` at 0, `-E₁(-x)` for `x < 0`.
pub(crate) fn expi(x: f64) -> f64 {
    const GA: f64 = SCIPY_EULER;

    if x == 0.0 {
        f64::NEG_INFINITY
    } else if x < 0.0 {
        -exp1(-x)
    } else if x.abs() <= 40.0 {
        // Power series around x=0
        let mut ei = 1.0;
        let mut r = 1.0;
        for k in 1..=100 {
            let k = f64::from(k);
            r = r * k * x / ((k + 1.0) * (k + 1.0));
            ei += r;
            if (r / ei).abs() <= 1.0e-15 {
                break;
            }
        }
        GA + x.ln() + x * ei
    } else if x.is_infinite() {
        // Special use-case needed because exp(inf) / inf is undefined/NaN
        f64::INFINITY
    } else {
        // Asymptotic expansion (the series is not convergent)
        let mut ei = 1.0;
        let mut r = 1.0;
        for k in 1..=20 {
            r = r * f64::from(k) / x;
            ei += r;
        }
        if x > MAXLOG {
            // exp(x) overflows before Ei does, so apply it in two halves
            let h = (x / 2.0).exp();
            h * (h / x * ei)
        } else {
            x.exp() / x * ei
        }
    }
}

/// The factor `F(x)` of `E₁(x) = exp(-x)/x F(x)` from the continued fraction
/// 5.1.22 of Abramowitz & Stegun, for moderate `x`.
fn expint1_factor_cont_frac(x: f64) -> f64 {
    // The number of terms to use in the truncated continued fraction
    // depends on x.  Larger values of x require fewer terms.
    let m = 20 + (80.0 / x) as i32;
    let mut t0 = 0.0;
    for k in (1..=m).rev() {
        let k = f64::from(k);
        t0 = k / (x + k / (1.0 + t0));
    }
    1.0 / (1.0 + t0)
}

/// `x exp(x) E₁(x)`: 0 at 0, NaN for `x < 0`, increasing to 1.
pub(crate) fn scaled_exp1(x: f64) -> f64 {
    if x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    if x <= 1.0 {
        // For small x, the naive implementation is sufficiently accurate.
        return x * x.exp() * exp1(x);
    }
    if x <= 1250.0 {
        // For moderate x, use the continued fraction expansion.
        return expint1_factor_cont_frac(x);
    }
    // For large x, use the asymptotic expansion.  This is equation 5.1.51
    // from Abramowitz & Stegun, "Handbook of Mathematical Functions".
    1.0 + (-1.0 + (2.0 + (-6.0 + (24.0 - 120.0 / x) / x) / x) / x) / x
}
