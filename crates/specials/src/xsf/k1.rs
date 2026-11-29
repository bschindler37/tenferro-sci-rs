//! Modified Bessel function K1 and its exponentially scaled form k1e for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/k1.h` (`k1`, `k1e`) at commit
//! `31177fd9a458539cf05c04d215341245d0245e53`. xsf's public wrappers
//! (`cyl_bessel_k1`, `cyl_bessel_k1e` in `include/xsf/cpu/bessel.h`) call these
//! functions directly.
//! Cephes Math Library Release 2.8: June, 2000. Copyright 1984, 1987,
//! 2000 by Stephen L. Moshier; C++ translation by SciPy developers (2024).
//!
//! Deviations from upstream:
//!
//! * NaN and infinities instead of `sf_error`.
//! * `ln(x/2)` is `k0::ln_half` (see `k0.rs`): xsf's `log(0.5 * x)` is `-inf` at `x = 2^-1074`,
//!   where `I_1(x)` is 0, and `-inf * 0` made `K_1(2^-1074)` NaN instead of `+inf`. Wherever
//!   `0.5 * x` is exact the result is xsf's bit for bit.

use super::i1::i1;
use super::k0::ln_half;
use super::polevl::chbevl;

// K1_A: Chebyshev coefficients for x(K1(x) - log(x/2) I1(x)) in the interval
// [0,2].
//
// lim(x->0){ x(K1(x) - log(x/2) I1(x)) } = 1.
//
// K1_B: Chebyshev coefficients for exp(x) sqrt(x) K1(x) in the inverted
// interval [2,infinity].
//
// lim(x->inf){ exp(x) sqrt(x) K1(x) } = sqrt(pi/2).

const K1_A: [f64; 11] = [
    -7.02386347938628759343E-18,
    -2.42744985051936593393E-15,
    -6.66690169419932900609E-13,
    -1.41148839263352776110E-10,
    -2.21338763073472585583E-8,
    -2.43340614156596823496E-6,
    -1.73028895751305206302E-4,
    -6.97572385963986435018E-3,
    -1.22611180822657148235E-1,
    -3.53155960776544875667E-1,
    1.52530022733894777053E0,
];

const K1_B: [f64; 25] = [
    -5.75674448366501715755E-18,
    1.79405087314755922667E-17,
    -5.68946255844285935196E-17,
    1.83809354436663880070E-16,
    -6.05704724837331885336E-16,
    2.03870316562433424052E-15,
    -7.01983709041831346144E-15,
    2.47715442448130437068E-14,
    -8.97670518232499435011E-14,
    3.34841966607842919884E-13,
    -1.28917396095102890680E-12,
    5.13963967348173025100E-12,
    -2.12996783842756842877E-11,
    9.21831518760500529508E-11,
    -4.19035475934189648750E-10,
    2.01504975519703286596E-9,
    -1.03457624656780970260E-8,
    5.74108412545004946722E-8,
    -3.50196060308781257119E-7,
    2.40648494783721712015E-6,
    -1.93619797416608296024E-5,
    1.95215518471351631108E-4,
    -2.85781685962277938680E-3,
    1.03923736576817238437E-1,
    2.72062619048444266945E0,
];

/// K1(x): `+inf` at 0, NaN for `x < 0`.
pub(crate) fn k1(x: f64) -> f64 {
    if x == 0.0 {
        return f64::INFINITY;
    } else if x < 0.0 {
        return f64::NAN;
    }

    if x <= 2.0 {
        let y = x * x - 2.0;
        return ln_half(x) * i1(x) + chbevl(y, &K1_A) / x;
    }

    (-x).exp() * chbevl(8.0 / x - 2.0, &K1_B) / x.sqrt()
}

/// exp(x) K1(x): `+inf` at 0, NaN for `x < 0`.
pub(crate) fn k1e(x: f64) -> f64 {
    if x == 0.0 {
        return f64::INFINITY;
    } else if x < 0.0 {
        return f64::NAN;
    }

    if x <= 2.0 {
        let y = x * x - 2.0;
        let y = ln_half(x) * i1(x) + chbevl(y, &K1_A) / x;
        return y * x.exp();
    }

    chbevl(8.0 / x - 2.0, &K1_B) / x.sqrt()
}
