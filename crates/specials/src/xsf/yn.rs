//! Bessel function Y_n of integer order for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/yn.h` (`yn`) at commit
//! `31177fd9a458539cf05c04d215341245d0245e53`.
//! Cephes Math Library Release 2.8: June, 2000. Copyright 1984, 1987,
//! 2000 by Stephen L. Moshier; C++ translation by SciPy developers (2024).
//!
//! Deviation from upstream: NaN and infinities instead of `sf_error`; the
//! order is an `i64`.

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
