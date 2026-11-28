//! Spence's function (the dilogarithm) for real `x >= 0`, for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/spence.h` (`spence`) and the real
//! overload `spence(double)` of `include/xsf/spence.h` (a NaN check before the
//! Cephes kernel; the complex overloads of that header are not ported) at
//! commit `31177fd9a458539cf05c04d215341245d0245e53`.
//! Cephes Math Library Release 2.1, Copyright 1985, 1987, 1989 by Stephen L.
//! Moshier; C++ translation by SciPy developers (2024).

use super::polevl::polevl;

const SPENCE_A: [f64; 8] = [
    4.65128586073990045278E-5,
    7.31589045238094711071E-3,
    1.33847639578309018650E-1,
    8.79691311754530315341E-1,
    2.71149851196553469920E0,
    4.25697156008121755724E0,
    3.29771340985225106936E0,
    1.00000000000000000126E0,
];

const SPENCE_B: [f64; 8] = [
    6.90990488912553276999E-4,
    2.54043763932544379113E-2,
    2.82974860602568089943E-1,
    1.41172597751831069617E0,
    3.63800533345137075418E0,
    5.03278880143316990390E0,
    3.54771340985225096217E0,
    9.99999999999999998740E-1,
];

/// `spence(x) = Li2(1 - x)`: NaN for `x < 0` and NaN.
pub(crate) fn spence(mut x: f64) -> f64 {
    use core::f64::consts::PI;

    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return f64::NAN;
    }

    if x == 1.0 {
        return 0.0;
    }

    if x == 0.0 {
        return PI * PI / 6.0;
    }

    let mut flag = 0;

    if x > 2.0 {
        x = 1.0 / x;
        flag |= 2;
    }

    let w;
    if x > 1.5 {
        w = (1.0 / x) - 1.0;
        flag |= 2;
    } else if x < 0.5 {
        w = -x;
        flag |= 1;
    } else {
        w = x - 1.0;
    }

    let mut y = -w * polevl(w, &SPENCE_A) / polevl(w, &SPENCE_B);

    if flag & 1 != 0 {
        y = (PI * PI) / 6.0 - x.ln() * (1.0 - x).ln() - y;
    }

    if flag & 2 != 0 {
        let z = x.ln();
        y = -0.5 * z * z - y;
    }

    y
}
