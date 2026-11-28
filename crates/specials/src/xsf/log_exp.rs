//! The logistic sigmoid, its inverse and its logarithm, and `exprel`, for `f64`.
//!
//! Ported from xsf `include/xsf/log_exp.h` (`expit`, `logit`, `log_expit`,
//! `exprel`) at commit `31177fd9a458539cf05c04d215341245d0245e53`.
//! xsf calls `std::log1p` and `std::expm1`; this port calls `f64::ln_1p` and
//! `f64::exp_m1`.

/// 1/(1 + e^-x).
pub(crate) fn expit(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// ln(x/(1 - x)).
pub(crate) fn logit(x: f64) -> f64 {
    // The standard formula is log(x/(1 - x)), but this expression loses
    // precision near x = 0.5, as does log(x) - log1p(-x). Use the standard
    // formula away from 0.5, and log1p(2(x - 0.5)) - log1p(-2(x - 0.5)) around
    // it, which provides very good precision in this interval.
    if !(0.3..=0.65).contains(&x) {
        (x / (1.0 - x)).ln()
    } else {
        let s = 2.0 * (x - 0.5);
        s.ln_1p() - (-s).ln_1p()
    }
}

/// ln(1/(1 + e^-x)): `x - log1p(e^x)` for `x < 0`, `-log1p(e^-x)` otherwise.
pub(crate) fn log_expit(x: f64) -> f64 {
    if x < 0.0 {
        return x - x.exp().ln_1p();
    }
    -(-x).exp().ln_1p()
}

/// (exp(x) - 1)/x: 1 for `|x| < eps`, `+inf` above 717 (near log(DBL_MAX)).
pub(crate) fn exprel(x: f64) -> f64 {
    if x.abs() < f64::EPSILON {
        return 1.0;
    }

    if x > 717.0 {
        // near log(DBL_MAX)
        return f64::INFINITY;
    }

    x.exp_m1() / x
}
