//! Bessel function Y_n of integer order for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/yn.h` (`yn`) at commit
//! `31177fd9a458539cf05c04d215341245d0245e53`.
//! Cephes Math Library Release 2.8: June, 2000. Copyright 1984, 1987,
//! 2000 by Stephen L. Moshier; C++ translation by SciPy developers (2024).
//!
//! Deviations from upstream:
//!
//! * NaN and infinities instead of `sf_error`; the order is an `i64`.
//! * xsf's step `r * anm1 / x - anm2` overflows to `-inf` before `Y_n(x)` does: the product
//!   `r * anm1` overflows for `x > 1` while the quotient by `x` is finite, and the quotient can
//!   round to `-inf` while the difference with `anm2` does not. `yn(200, 4.19)` was `-inf`, where
//!   `Y_200 = -7.4e307` (the window reaches 0.7 % above the overflow point of `Y_200`, 0.9 % for
//!   `n = 500` and 0.6 % for `n = 1000`; `docs/upstream-issues.md`). Where the step is infinite,
//!   this port repeats it on the values scaled by `2^-64`, which is exact (they are far above the
//!   subnormal range), and scales back: the result is that of the same operations without an
//!   exponent limit, `-inf` only where `Y_n(x)` itself overflows. Wherever xsf's step is finite
//!   the result is xsf's bit for bit.

use super::j0::y0;
use super::j1::y1;

/// `Y_n(x)` by the forward recurrence from `Y_0` and `Y_1`: `-inf` (with the
/// sign `(-1)^n` for negative `n`) at 0 and on overflow, NaN for `x < 0`.
///
/// The cost is linear in `|n|` until the recurrence overflows.
pub(crate) fn yn(n: i64, x: f64) -> f64 {
    let sign = if n < 0 && n.unsigned_abs() & 1 == 1 {
        -1.0
    } else {
        1.0
    };
    let n = n.unsigned_abs();

    if n == 0 {
        return sign * y0(x);
    }
    if n == 1 {
        return sign * y1(x);
    }

    // test for overflow
    if x == 0.0 {
        return f64::NEG_INFINITY * sign;
    } else if x < 0.0 {
        return f64::NAN;
    }

    // forward recurrence on n
    let mut anm2 = y0(x);
    let mut anm1 = y1(x);
    let mut k = 1_u64;
    let mut r = 2.0 * k as f64;
    let mut an;
    loop {
        an = r * anm1 / x - anm2;
        if an.is_infinite() {
            an = (r * TWO_M64 * anm1 / x - anm2 * TWO_M64) * TWO_P64;
        }
        anm2 = anm1;
        anm1 = an;
        r += 2.0;
        k += 1;
        if !(k < n && an.is_finite()) {
            break;
        }
    }

    sign * an
}

/// `2^-64` and `2^64`, for an exact rescaling of a step that overflows. The step overflows only
/// where `|r anm1| > 2^1023 x`, so the scaled product `r 2^-64 anm1` is above `2^959 x >= 2^-115`
/// and the scaled quotient above `2^959`: neither is subnormal, and with `r < 2^64` the product
/// is below `f64::MAX`. `anm2 2^-64` is inexact only for `|anm2| < 2^-958`, where it is
/// negligible against the quotient.
const TWO_M64: f64 = 5.421010862427522e-20;
const TWO_P64: f64 = 18446744073709551616.0;
