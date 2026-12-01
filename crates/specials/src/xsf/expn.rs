//! The generalized exponential integral Eₙ(x) of integer order for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/expn.h` (`expn`, `detail::expn_large_n`,
//! `detail::expn_mul_exp`) at commit `31177fd9a458539cf05c04d215341245d0245e53`.
//! Cephes Math Library Release 1.1, Copyright 1985 by Stephen L. Moshier; C++
//! translation by SciPy developers (2024); the asymptotic expansion for large
//! `n` (DLMF 8.20(ii)) and the subnormal handling are SciPy changes.
//!
//! Deviation (bug fix): the large-`n` expansion (`n > 50`, DLMF 8.20(ii)) no longer stops
//! on a single small term, because `A_2(1/2) = 0` ended the sum before its real terms at
//! `x = n/2`; SciPy 1.16.3 and xsf have the error (see `expn_large_n` and
//! `docs/upstream-issues.md`).
//!
//! Deviation: `n` is an `i64` (the `int` of xsf's kernel), which only matters
//! for `n > i32::MAX`; the loops over `n` of the power series run for `n <= 50`
//! only, so no loop depends on the size of `n`.

use super::consts::{MACHEP, MAXLOG, MINLOG, SCIPY_EULER};
use super::expint::exp1;
use super::gamma::rgamma;
use super::polevl::polevl;

const EXPN_NA: usize = 13;
const EXPN_A0: [f64; 1] = [1.00000000000000000];
const EXPN_A1: [f64; 1] = [1.00000000000000000];
const EXPN_A2: [f64; 2] = [-2.00000000000000000, 1.00000000000000000];
const EXPN_A3: [f64; 3] = [
    6.00000000000000000,
    -8.00000000000000000,
    1.00000000000000000,
];
const EXPN_A4: [f64; 4] = [
    -24.0000000000000000,
    58.0000000000000000,
    -22.0000000000000000,
    1.00000000000000000,
];
const EXPN_A5: [f64; 5] = [
    120.000000000000000,
    -444.000000000000000,
    328.000000000000000,
    -52.0000000000000000,
    1.00000000000000000,
];
const EXPN_A6: [f64; 6] = [
    -720.000000000000000,
    3708.00000000000000,
    -4400.00000000000000,
    1452.00000000000000,
    -114.000000000000000,
    1.00000000000000000,
];
const EXPN_A7: [f64; 7] = [
    5040.00000000000000,
    -33984.0000000000000,
    58140.0000000000000,
    -32120.0000000000000,
    5610.00000000000000,
    -240.000000000000000,
    1.00000000000000000,
];
const EXPN_A8: [f64; 8] = [
    -40320.0000000000000,
    341136.000000000000,
    -785304.000000000000,
    644020.000000000000,
    -195800.000000000000,
    19950.0000000000000,
    -494.000000000000000,
    1.00000000000000000,
];
const EXPN_A9: [f64; 9] = [
    362880.000000000000,
    -3733920.00000000000,
    11026296.0000000000,
    -12440064.0000000000,
    5765500.00000000000,
    -1062500.00000000000,
    67260.0000000000000,
    -1004.00000000000000,
    1.00000000000000000,
];
const EXPN_A10: [f64; 10] = [
    -3628800.00000000000,
    44339040.0000000000,
    -162186912.000000000,
    238904904.000000000,
    -155357384.000000000,
    44765000.0000000000,
    -5326160.00000000000,
    218848.000000000000,
    -2026.00000000000000,
    1.00000000000000000,
];
const EXPN_A11: [f64; 11] = [
    39916800.0000000000,
    -568356480.000000000,
    2507481216.00000000,
    -4642163952.00000000,
    4002695088.00000000,
    -1648384304.00000000,
    314369720.000000000,
    -25243904.0000000000,
    695038.000000000000,
    -4072.00000000000000,
    1.00000000000000000,
];
const EXPN_A12: [f64; 12] = [
    -479001600.000000000,
    7827719040.00000000,
    -40788301824.0000000,
    92199790224.0000000,
    -101180433024.000000,
    56041398784.0000000,
    -15548960784.0000000,
    2051482776.00000000,
    -114876376.000000000,
    2170626.00000000000,
    -8166.00000000000000,
    1.00000000000000000,
];
const EXPN_A: [&[f64]; EXPN_NA] = [
    &EXPN_A0, &EXPN_A1, &EXPN_A2, &EXPN_A3, &EXPN_A4, &EXPN_A5, &EXPN_A6, &EXPN_A7, &EXPN_A8,
    &EXPN_A9, &EXPN_A10, &EXPN_A11, &EXPN_A12,
];

/// `a * exp(b)` for `exp(b) < DBL_MIN`: rounding `exp(b)` alone can lose the subnormal result.
fn expn_mul_exp(a: f64, b: f64) -> f64 {
    let e = (0.5 * b).exp();
    (a * e) * e
}

/// Asymptotic expansion for large `n`, DLMF 8.20(ii).
fn expn_large_n(n: i64, x: f64) -> f64 {
    let p = n as f64;
    let lambda = x / p;
    let multiplier = 1.0 / p / (lambda + 1.0) / (lambda + 1.0);
    let mut fac = 1.0;
    let mut res = 1.0; // A[0] = 1

    // Do the k = 1 term outside the loop since A[1] = 1
    fac *= multiplier;
    res += fac;

    // Deviation: xsf stops at the first term below `MACHEP * |res|`. `A_2(lambda) = 1 - 2 lambda`
    // vanishes at `lambda = 1/2`, so there (and, with a term below `MACHEP`, in a window of a few
    // ulp around it) the k = 2 term is 0 and the loop ended before the real terms: relative
    // error 9.8e-7 at `expn(51, 25.5)`, 6.0e-7 at `(60, 30)`, 1.3e-7 at `(100, 50)`. A term
    // that is small only because `A_k(lambda)` is near a zero must not end the sum, so this port
    // stops after two consecutive small terms. See `docs/upstream-issues.md`.
    let mut previous_small = false;
    for a in &EXPN_A[2..] {
        fac *= multiplier;
        let term = fac * polevl(lambda, a);
        res += term;
        let small = term.abs() < MACHEP * res.abs();
        if small && previous_small {
            break;
        }
        previous_small = small;
    }

    if x > MAXLOG {
        return expn_mul_exp(res / (lambda + 1.0) / p, -x);
    }
    let expfac = (-lambda * p).exp() / (lambda + 1.0) / p;
    expfac * res
}

/// Eₙ(x): `+∞` at `x = 0` for `n < 2`, `0` where the result underflows, NaN for
/// `n < 0`, `x < 0` and NaN.
pub(crate) fn expn(n: i64, x: f64) -> f64 {
    const BIG: f64 = 1.44115188075855872E+17;

    if n == 1 {
        return exp1(x);
    }

    // NaN for NaN, then the domain error of xsf (n < 0 or x < 0; no global flag here).
    if x.is_nan() || n < 0 || x < 0.0 {
        return f64::NAN;
    }

    // E_n(x) ~ exp(-x) / x is subnormal for MAXLOG < x < -MINLOG
    if x > -MINLOG {
        return 0.0;
    }

    if x == 0.0 {
        if n < 2 {
            return f64::INFINITY;
        } else {
            return 1.0 / (n as f64 - 1.0);
        }
    }

    if n == 0 {
        if x > MAXLOG {
            return expn_mul_exp(1.0 / x, -x);
        }
        return (-x).exp() / x;
    }

    // Asymptotic expansion for large n, DLMF 8.20(ii)
    if n > 50 {
        return expn_large_n(n, x);
    }

    // Continued fraction, DLMF 8.19.17
    if x > 1.0 {
        let nf = n as f64;
        let mut k: i64 = 1;
        let mut pkm2 = 1.0;
        let mut qkm2 = x;
        let mut pkm1 = 1.0;
        let mut qkm1 = x + nf;
        let mut ans = pkm1 / qkm1;
        let mut t;

        loop {
            k += 1;
            let (yk, xk);
            if k & 1 != 0 {
                yk = 1.0;
                xk = (n + (k - 1) / 2) as f64;
            } else {
                yk = x;
                xk = (k / 2) as f64;
            }
            let pk = pkm1 * yk + pkm2 * xk;
            let qk = qkm1 * yk + qkm2 * xk;
            if qk != 0.0 {
                let r = pk / qk;
                t = ((ans - r) / r).abs();
                ans = r;
            } else {
                t = 1.0;
            }
            pkm2 = pkm1;
            pkm1 = pk;
            qkm2 = qkm1;
            qkm1 = qk;
            if pk.abs() > BIG {
                pkm2 /= BIG;
                pkm1 /= BIG;
                qkm2 /= BIG;
                qkm1 /= BIG;
            }
            // `while (t > MACHEP)` of the C++ loop: a NaN `t` ends it.
            let again = t > MACHEP;
            if !again {
                break;
            }
        }

        if x > MAXLOG {
            return expn_mul_exp(ans, -x);
        }
        ans *= (-x).exp();
        return ans;
    }

    // Power series expansion for 2 <= n <= 50, DLMF 8.19.8.
    let mut psi = -SCIPY_EULER - x.ln();
    for i in 1..n {
        psi += 1.0 / i as f64;
    }

    let z = -x;
    let mut xk = 0.0;
    let mut yk = 1.0;
    let mut pk = 1.0 - n as f64;
    let mut ans = 1.0 / pk;
    loop {
        xk += 1.0;
        yk *= z / xk;
        pk += 1.0;
        if pk != 0.0 {
            ans += yk / pk;
        }
        let t = if ans != 0.0 { (yk / ans).abs() } else { 1.0 };
        let again = t > MACHEP;
        if !again {
            break;
        }
    }
    let t = n as f64;
    let r = n as f64 - 1.0;
    z.powf(r) * psi * rgamma(t) - ans
}
