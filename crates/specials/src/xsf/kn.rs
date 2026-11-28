//! Modified Bessel function K_n of integer order for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/kn.h` (`kn`) at commit
//! `31177fd9a458539cf05c04d215341245d0245e53`.
//! Cephes Math Library Release 2.8: June, 2000. Copyright 1984, 1987, 1988,
//! 2000 by Stephen L. Moshier; C++ translation by SciPy developers (2024).
//!
//! Deviations from upstream:
//!
//! * NaN and infinities instead of `sf_error`.
//! * xsf's `kn` is inaccurate for `x > 2`: its power series loses digits
//!   (3e-13 at `kn(2, 5)`) and its asymptotic expansion, used above 9.55, is
//!   only accurate for `x > 18.4` (4e-10 at `kn(2, 9.6)`, 3e-12 at
//!   `kn(2, 12)`). It also returns `+inf` for every `|n| > 31` whatever `x`,
//!   although `K_n(x)` is finite and tiny for large `x` (`K_32(100) =
//!   7.3e-43`). `scipy.special.kn` does not call this function (it calls the
//!   real-order `cyl_bessel_k`). This port keeps xsf's power series for
//!   `x <= 2` and `|n| <= 31` and runs the upward recurrence
//!   `K_(j+1) = K_(j-1) + 2j/x K_j` (stable: every term is positive) on the
//!   scaled values of `k0e` and `k1e` for every other argument; the
//!   asymptotic expansion is not ported, as it would be unreachable
//!   (`docs/upstream-issues.md`).

use super::consts::{MACHEP, SCIPY_EULER};
use super::k0::k0e;
use super::k1::k1e;

const KN_MAXFAC: u64 = 31;

/// `K_n(x)`: `+inf` at 0 and on overflow, NaN for `x < 0`.
pub(crate) fn kn(nn: i64, x: f64) -> f64 {
    let n = nn.unsigned_abs();

    if n > KN_MAXFAC || x > 2.0 {
        return kn_recurrence(n, x);
    }
    let n = n as i32;

    if x <= 0.0 {
        if x < 0.0 {
            return f64::NAN;
        } else {
            return f64::INFINITY;
        }
    }

    let mut ans = 0.0;
    let z0 = 0.25 * x * x;
    let mut fn_ = 1.0;
    // -EUL: the start of psi(n) (xsf sets it in two places, `pn` and `pk`).
    let mut pn = -SCIPY_EULER;
    let mut zmn = 1.0;
    let tox = 2.0 / x;

    if n > 0 {
        // compute factorial of n and psi(n)
        let mut k = 1.0;
        for _ in 1..n {
            pn += 1.0 / k;
            k += 1.0;
            fn_ *= k;
        }

        zmn = tox;

        if n == 1 {
            ans = 1.0 / x;
        } else {
            let mut nk1f = fn_ / f64::from(n);
            let mut kf = 1.0;
            let mut s = nk1f;
            let z = -z0;
            let mut zn = 1.0;
            for i in 1..n {
                nk1f /= f64::from(n - i);
                kf *= f64::from(i);
                zn *= z;
                let t = nk1f * zn / kf;
                s += t;
                if (f64::MAX - t.abs()) < s.abs() {
                    return f64::INFINITY;
                }
                if (tox > 1.0) && ((f64::MAX / tox) < zmn) {
                    return f64::INFINITY;
                }
                zmn *= tox;
            }
            s *= 0.5;
            let t = s.abs();
            if (zmn > 1.0) && ((f64::MAX / zmn) < t) {
                return f64::INFINITY;
            }
            if (t > 1.0) && ((f64::MAX / t) < zmn) {
                return f64::INFINITY;
            }
            ans = s * zmn;
        }
    }

    let tlg = 2.0 * (0.5 * x).ln();
    let mut pk = -SCIPY_EULER;
    let mut t;
    if n == 0 {
        t = 1.0;
    } else {
        pn += 1.0 / f64::from(n);
        t = 1.0 / fn_;
    }
    let mut s = (pk + pn - tlg) * t;
    let mut k = 1.0;
    loop {
        t *= z0 / (k * (k + f64::from(n)));
        pk += 1.0 / k;
        pn += 1.0 / (k + f64::from(n));
        s += (pk + pn - tlg) * t;
        k += 1.0;
        // `while (fabs(t/s) > MACHEP)`: a NaN ends the loop.
        let go_on = (t / s).abs() > MACHEP;
        if !go_on {
            break;
        }
    }

    s = 0.5 * s / zmn;
    if n & 1 != 0 {
        s = -s;
    }
    ans += s;

    ans
}

/// `K_n(x)` by the upward recurrence (see the module documentation).
fn kn_recurrence(n: u64, x: f64) -> f64 {
    if x <= 0.0 {
        return if x < 0.0 { f64::NAN } else { f64::INFINITY };
    }
    if x.is_nan() {
        return x;
    }
    // exp(x) K_j(x), j = 0, 1, ..., n.
    let mut prev = k0e(x);
    if n == 0 {
        return unscale(prev, x);
    }
    let mut cur = k1e(x);
    let tox = 2.0 / x;
    for j in 1..n {
        let next = prev + tox * (j as f64) * cur;
        prev = cur;
        cur = next;
        if !cur.is_finite() {
            return f64::INFINITY;
        }
    }
    unscale(cur, x)
}

/// `exp(-x) v` in two halves: the product of the scaled value and `exp(-x/2)` is normal, so only
/// the last rounding reaches the subnormal range.
fn unscale(v: f64, x: f64) -> f64 {
    let e = (-0.5 * x).exp();
    v * e * e
}
