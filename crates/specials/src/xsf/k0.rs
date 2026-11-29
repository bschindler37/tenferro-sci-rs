//! Modified Bessel function K0 and its exponentially scaled form k0e for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/k0.h` (`k0`, `k0e`) at commit
//! `31177fd9a458539cf05c04d215341245d0245e53`. xsf's public wrappers
//! (`cyl_bessel_k0`, `cyl_bessel_k0e` in `include/xsf/cpu/bessel.h`) call these
//! functions directly.
//! Cephes Math Library Release 2.8: June, 2000. Copyright 1984, 1987,
//! 2000 by Stephen L. Moshier; C++ translation by SciPy developers (2024).
//!
//! Deviations from upstream:
//!
//! * NaN and infinities instead of `sf_error`.
//! * `ln(x/2)` is [`ln_half`]: xsf's `log(0.5 * x)` rounds the half where it is inexact (an odd
//!   subnormal `x`), which made `K_0(3 * 2^-1074)` `743.1697` instead of `743.4574` and
//!   `K_0(2^-1074)` `+inf` (`docs/upstream-issues.md`). Wherever the half is exact the result is
//!   xsf's bit for bit.

use super::i0::i0;
use super::polevl::chbevl;

// K0_A: Chebyshev coefficients for K0(x) + log(x/2) I0(x) in the interval
// [0,2]. The odd order coefficients are all zero; only the even order
// coefficients are listed.
//
// lim(x->0){ K0(x) + log(x/2) I0(x) } = -EUL.
//
// K0_B: Chebyshev coefficients for exp(x) sqrt(x) K0(x) in the inverted
// interval [2,infinity].
//
// lim(x->inf){ exp(x) sqrt(x) K0(x) } = sqrt(pi/2).

const K0_A: [f64; 10] = [
    1.37446543561352307156E-16,
    4.25981614279661018399E-14,
    1.03496952576338420167E-11,
    1.90451637722020886025E-9,
    2.53479107902614945675E-7,
    2.28621210311945178607E-5,
    1.26461541144692592338E-3,
    3.59799365153615016266E-2,
    3.44289899924628486886E-1,
    -5.35327393233902768720E-1,
];

const K0_B: [f64; 25] = [
    5.30043377268626276149E-18,
    -1.64758043015242134646E-17,
    5.21039150503902756861E-17,
    -1.67823109680541210385E-16,
    5.51205597852431940784E-16,
    -1.84859337734377901440E-15,
    6.34007647740507060557E-15,
    -2.22751332699166985548E-14,
    8.03289077536357521100E-14,
    -2.98009692317273043925E-13,
    1.14034058820847496303E-12,
    -4.51459788337394416547E-12,
    1.85594911495471785253E-11,
    -7.95748924447710747776E-11,
    3.57739728140030116597E-10,
    -1.69753450938905987466E-9,
    8.57403401741422608519E-9,
    -4.66048989768794782956E-8,
    2.76681363944501510342E-7,
    -1.83175552271911948767E-6,
    1.39498137188764993662E-5,
    -1.28495495816278026384E-4,
    1.56988388573005337491E-3,
    -3.14481013119645005427E-2,
    2.44030308206595545468E0,
];

/// `ln(x/2)` for `x > 0`: xsf's `log(0.5 * x)` where `0.5 * x` is exact, and `ln x - ln 2` where
/// it is not (an odd multiple of `2^-1074` below `2^-1021`; `0.5 * 2^-1074` rounds to 0). The
/// difference is one rounding of a number near `-745`, below one ulp of `K_0`, `K_1` there.
pub(super) fn ln_half(x: f64) -> f64 {
    let h = 0.5 * x;
    if h + h == x {
        h.ln()
    } else {
        x.ln() - core::f64::consts::LN_2
    }
}

/// K0(x): `+inf` at 0, NaN for `x < 0`.
pub(crate) fn k0(x: f64) -> f64 {
    if x == 0.0 {
        return f64::INFINITY;
    } else if x < 0.0 {
        return f64::NAN;
    }

    if x <= 2.0 {
        let y = x * x - 2.0;
        return chbevl(y, &K0_A) - ln_half(x) * i0(x);
    }
    let z = 8.0 / x - 2.0;
    (-x).exp() * chbevl(z, &K0_B) / x.sqrt()
}

/// exp(x) K0(x): `+inf` at 0, NaN for `x < 0`.
pub(crate) fn k0e(x: f64) -> f64 {
    if x == 0.0 {
        return f64::INFINITY;
    } else if x < 0.0 {
        return f64::NAN;
    }

    if x <= 2.0 {
        let y = x * x - 2.0;
        let y = chbevl(y, &K0_A) - ln_half(x) * i0(x);
        return y * x.exp();
    }

    chbevl(8.0 / x - 2.0, &K0_B) / x.sqrt()
}
