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
//! * The recurrence carries a binary exponent: where `exp(x) K_j(x)` would
//!   overflow, both terms are scaled by `2^-512` (exactly) and `exp(-x)` is
//!   applied at the end as `2^-q exp(-r)`, so `kn` is `+inf` only where `K_n(x)`
//!   overflows. Where the scaled values stay finite the result is bit for bit
//!   that of the plain recurrence. Where the rescaled value is within
//!   `exp(r) <= sqrt(2)` of `f64::MAX`, it is quartered (exactly) before the
//!   product with `exp(-r)`, which overflowed (`n >= 1200`: `kn(2000, 1212.86)`
//!   was `5.09e89` for `5.64e89`). The error bound (`1.25 n + 16` ulp) and its
//!   analysis are in the documentation of `crate::kn`.
//! * `ln(x/2)` is `k0::ln_half` (xsf's `log(0.5 * x)` rounds the half of an odd
//!   subnormal `x`, and is `-inf` at `2^-1074`, where `kn(0, x)` and `kn(1, x)`
//!   were NaN).
//! * Where xsf's series returns `+inf` from its overflow tests (which assume
//!   `(2/x)^n <= K_n(x)`, false for `n = 2`: `kn(2, 1.2e-154)` is
//!   `1.39e308`), this port runs the recurrence instead, which returns `+inf`
//!   only on a genuine overflow. Everywhere else the series is xsf's.

use super::consts::{MACHEP, SCIPY_EULER};
use super::k0::{k0e, ln_half};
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
                // xsf returns +inf here and below; `K_n` can still be finite (n = 2).
                if (f64::MAX - t.abs()) < s.abs() {
                    return kn_recurrence(n as u64, x);
                }
                if (tox > 1.0) && ((f64::MAX / tox) < zmn) {
                    return kn_recurrence(n as u64, x);
                }
                zmn *= tox;
            }
            s *= 0.5;
            let t = s.abs();
            if (zmn > 1.0) && ((f64::MAX / zmn) < t) {
                return kn_recurrence(n as u64, x);
            }
            if (t > 1.0) && ((f64::MAX / t) < zmn) {
                return kn_recurrence(n as u64, x);
            }
            ans = s * zmn;
        }
    }

    let tlg = 2.0 * ln_half(x);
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
///
/// `exp(x) K_j(x) = cur 2^e`. The scaled values only grow with `j` (`K_j(x)` increases with `j`),
/// so the loop ends with `+inf` as soon as the unscaled value is certainly above `f64::MAX`; its
/// cost is linear in `n` until then.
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
    let mut e: i64 = 0;
    for j in 1..n {
        let mut next = prev + tox * (j as f64) * cur;
        if !next.is_finite() {
            // Scale both terms by 2^-512 (exact: they are far above the subnormal range, or
            // negligible) and carry the exponent.
            prev *= RESCALE;
            cur *= RESCALE;
            e += 512;
            next = prev + tox * (j as f64) * cur;
            if !next.is_finite() {
                // `2j/x > 2^512`: then `x < 2^-448`, `exp(-x) = 1`, and `K_(j+1)(x)` is above
                // `2^1024`.
                return f64::INFINITY;
            }
        }
        prev = cur;
        cur = next;
        if e > 0 && cur.log2() + e as f64 - x * core::f64::consts::LOG2_E > 1026.0 {
            return f64::INFINITY;
        }
    }
    if e == 0 {
        unscale(cur, x)
    } else {
        unscale_exp(cur, e, x)
    }
}

/// `2^-512`.
const RESCALE: f64 = 7.458340731200207e-155;

/// `exp(-x) v` in two halves: the product of the scaled value and `exp(-x/2)` is normal, so only
/// the last rounding reaches the subnormal range.
fn unscale(v: f64, x: f64) -> f64 {
    let e = (-0.5 * x).exp();
    v * e * e
}

/// `v 2^e exp(-x)` for a positive normal `v` and `e > 0`: `x = q ln 2 + r` with `abs(r) <= ln 2 / 2`
/// (`ln 2` in two words, the first product exact by `mul_add`), so that the result is
/// `(v exp(-r)) 2^(e - q)` with one rounding into the subnormal range.
fn unscale_exp(v: f64, e: i64, x: f64) -> f64 {
    // ln 2 = LN2_HI + LN2_LO + O(2^-107).
    const LN2_HI: f64 = core::f64::consts::LN_2;
    const LN2_LO: f64 = 2.3190468138462996e-17;
    let q = (x * core::f64::consts::LOG2_E).round();
    let r = (-q).mul_add(LN2_HI, x) - q * LN2_LO;
    let p = v * (-r).exp();
    if p.is_infinite() {
        // `v` is within a factor `exp(r) <= sqrt(2)` of `f64::MAX` (the recurrence rescales only
        // when the next term overflows): quarter it, which is exact, so that `ldexp` does not
        // read the bits of `inf` (`kn(2000, 1212.86)` was 5.09e89 for 5.64e89, `Df64` `+inf`).
        ldexp(v * 0.25 * (-r).exp(), e - q as i64 + 2)
    } else {
        ldexp(p, e - q as i64)
    }
}

/// `v 2^k` for a positive normal `v`, rounded once.
fn ldexp(v: f64, k: i64) -> f64 {
    let bits = v.to_bits();
    let ev = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let f = f64::from_bits((bits & !(0x7ff_u64 << 52)) | (1023_u64 << 52)); // in [1, 2)
    let t = ev + k;
    let pow2 = |t: i64| f64::from_bits(((t + 1023) as u64) << 52);
    if t > 1023 {
        f64::INFINITY
    } else if t >= -1022 {
        f * pow2(t)
    } else if t >= -1076 {
        // f 2^(t + 1074) is exact; the product with 2^-1074 is the one rounding.
        f * pow2(t + 1074) * f64::from_bits(1)
    } else {
        0.0
    }
}
