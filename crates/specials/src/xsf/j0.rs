//! Bessel functions J0 and Y0 for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/j0.h` (`j0`, `y0`) at commit
//! `31177fd9a458539cf05c04d215341245d0245e53`. xsf's public wrappers
//! (`cyl_bessel_j0`, `cyl_bessel_y0` in `include/xsf/cpu/bessel.h`) call these
//! functions directly. xsf's changes to Cephes are kept: the `x < 3e-8` and
//! `x < 1e-5` branches of `j0` (gh-25199) and the limiting form of `y0` for
//! `x < 3e-8`.
//! Cephes Math Library Release 2.8: June, 2000. Copyright 1984, 1987, 1989,
//! 2000 by Stephen L. Moshier; C++ translation by SciPy developers (2024).
//!
//! Deviation from upstream: NaN and infinities instead of `sf_error`.
//!
//! Deviation (accuracy): for `x` in `[2.5, 5.5]`, `y0` evaluates an approximation
//! about its second zero, generated independently from DLMF 10.2.3 and 10.21 by
//! `scripts/gen_y0_f64.py`. Cephes' rational approximation there is designed for
//! an absolute error of about `1e-15` and loses the sign next to the zero; see
//! `docs/upstream-issues.md`.

use super::consts::{SQRT1OPI, SQRT2OPI};
use super::polevl::{p1evl, polevl};
use core::f64::consts::{FRAC_2_PI, FRAC_PI_4};

mod y0_coefficients;

// Note: all coefficients satisfy the relative error criterion except YP, YQ,
// which are designed for absolute error.

const J0_PP: [f64; 7] = [
    7.96936729297347051624E-4,
    8.28352392107440799803E-2,
    1.23953371646414299388E0,
    5.44725003058768775090E0,
    8.74716500199817011941E0,
    5.30324038235394892183E0,
    9.99999999999999997821E-1,
];

const J0_PQ: [f64; 7] = [
    9.24408810558863637013E-4,
    8.56288474354474431428E-2,
    1.25352743901058953537E0,
    5.47097740330417105182E0,
    8.76190883237069594232E0,
    5.30605288235394617618E0,
    1.00000000000000000218E0,
];

const J0_QP: [f64; 8] = [
    -1.13663838898469149931E-2,
    -1.28252718670509318512E0,
    -1.95539544257735972385E1,
    -9.32060152123768231369E1,
    -1.77681167980488050595E2,
    -1.47077505154951170175E2,
    -5.14105326766599330220E1,
    -6.05014350600728481186E0,
];

const J0_QQ: [f64; 7] = [
    6.43178256118178023184E1,
    8.56430025976980587198E2,
    3.88240183605401609683E3,
    7.24046774195652478189E3,
    5.93072701187316984827E3,
    2.06209331660327847417E3,
    2.42005740240291393179E2,
];

const J0_YP: [f64; 8] = [
    1.55924367855235737965E4,
    -1.46639295903971606143E7,
    5.43526477051876500413E9,
    -9.82136065717911466409E11,
    8.75906394395366999549E13,
    -3.46628303384729719441E15,
    4.42733268572569800351E16,
    -1.84950800436986690637E16,
];

const J0_YQ: [f64; 7] = [
    1.04128353664259848412E3,
    6.26107330137134956842E5,
    2.68919633393814121987E8,
    8.64002487103935000337E10,
    2.02979612750105546709E13,
    3.17157752842975028269E15,
    2.50596256172653059228E17,
];

const J0_RP: [f64; 4] = [
    -4.79443220978201773821E9,
    1.95617491946556577543E12,
    -2.49248344360967716204E14,
    9.70862251047306323952E15,
];

const J0_RQ: [f64; 8] = [
    4.99563147152651017219E2,
    1.73785401676374683123E5,
    4.84409658339962045305E7,
    1.11855537045356834862E10,
    2.11277520115489217587E12,
    3.10518229857422583814E14,
    3.18121955943204943306E16,
    1.71086294081043136091E18,
];

// 5.783185962946784521175995758455807035071
const J0_DR1: f64 = 5.78318596294678452118E0;

// 30.47126234366208639907816317502275584842
const J0_DR2: f64 = 3.04712623436620863991E1;

/// J0(x).
pub(crate) fn j0(mut x: f64) -> f64 {
    if x < 0.0 {
        x = -x;
    }

    if x <= 5.0 {
        if x < 3e-8 {
            // x^2/4 is below machine epsilon: 1 - x^2/4 rounds to 1.0.
            return 1.0;
        }
        if x < 1.0e-5 {
            let z = x * x;
            return 1.0 - z / 4.0;
        }
        let z = x * x;

        let p = (z - J0_DR1) * (z - J0_DR2);
        return p * polevl(z, &J0_RP) / p1evl(z, &J0_RQ);
    }

    let w = 5.0 / x;
    let q = 25.0 / (x * x);
    let p = polevl(q, &J0_PP) / polevl(q, &J0_PQ);
    let q = polevl(q, &J0_QP) / p1evl(q, &J0_QQ);
    if x < 10.0 {
        let xn = x - FRAC_PI_4;
        let p = p * xn.cos() - w * q * xn.sin();
        return p * SQRT2OPI / x.sqrt();
    }
    let p = (p + w * q) * x.cos() + (p - w * q) * x.sin();
    p * SQRT1OPI / x.sqrt()
}

/// Y0(x): `-inf` at 0, NaN for `x < 0`.
///
/// For `x <= 5` the rational approximation `YP / YQ` computes
/// `y0(x) - 2 log(x) j0(x) / pi`, whose value at 0 is
/// `2 (log(0.5) + EUL) / pi = 0.073804295108687225`.
pub(crate) fn y0(x: f64) -> f64 {
    // Nonnegative binary64 values are ordered by their bits, so one unsigned
    // comparison tests x in [2.5, 5.5]; negative x and NaN fall outside.
    const START: u64 = 2.5_f64.to_bits();
    const WIDTH: u64 = 5.5_f64.to_bits() - START;
    if x.to_bits().wrapping_sub(START) <= WIDTH {
        return y0_near_second_zero(x);
    }
    if x <= 5.0 {
        if x == 0.0 {
            return f64::NEG_INFINITY;
        } else if x < 0.0 {
            return f64::NAN;
        }
        if x < 3e-8 {
            // x*x/4 below machine epsilon: use the limiting form directly.
            let w = J0_YP[7] / J0_YQ[6];
            return w + FRAC_2_PI * x.ln();
        }
        let z = x * x;
        let w = polevl(z, &J0_YP) / p1evl(z, &J0_YQ);
        return w + FRAC_2_PI * x.ln() * j0(x);
    }

    let w = 5.0 / x;
    let z = 25.0 / (x * x);
    let p = polevl(z, &J0_PP) / polevl(z, &J0_PQ);
    let q = polevl(z, &J0_QP) / p1evl(z, &J0_QQ);
    if x < 10.0 {
        let xn = x - FRAC_PI_4;
        let p = p * xn.sin() + w * q * xn.cos();
        return p * SQRT2OPI / x.sqrt();
    }
    let p = (w * q - p) * x.cos() + (p + w * q) * x.sin();
    p * SQRT1OPI / x.sqrt()
}

/// Y0(x) for `x` in `[2.5, 5.5]`, as `d * (Y0(r + d) / d)` about the second zero
/// `r = 3.9576...` of Y0.
///
/// The two-word root keeps the sign and size of `d` next to `r`, and the
/// quotient is smooth and bounded away from zero on the interval (it is
/// `Y0'(r) = -Y1(r)` at `d = 0`). It stays out of line so that the other
/// branches of [`y0`] compile as before.
#[inline(never)]
fn y0_near_second_zero(x: f64) -> f64 {
    use y0_coefficients::{NEAR_ZERO, ZERO_HI, ZERO_LO};

    // x - ZERO_HI is exact on [2.5, 5.5] (Sterbenz: ZERO_HI / 2 <= x <= 2 ZERO_HI).
    let d = (x - ZERO_HI) - ZERO_LO;
    d * polevl(d, &NEAR_ZERO)
}
