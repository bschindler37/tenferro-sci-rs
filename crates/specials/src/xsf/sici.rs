//! The sine and cosine integrals Si and Ci for real `x`, for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/sici.h` (`sici`) at commit
//! `31177fd9a458539cf05c04d215341245d0245e53`; xsf's public real overload
//! `sici(double, double&, double&)` of `include/xsf/sici.h` only calls it (the
//! complex overloads of that header are not ported).
//! Cephes Math Library Release 2.1, Copyright 1984, 1987, 1989 by Stephen L.
//! Moshier; C++ translation by SciPy developers (2024).
//!
//! Deviation from upstream: for `|x|` in `[0.5, 0.75]` and `[2, 4]`, about
//! Ci's first two positive zeros 0.6165 and 3.3842, Ci is evaluated as the
//! distance to the zero times a polynomial on each of four and eight pieces,
//! generated independently from DLMF 6.2.13 and 6.13 by `scripts/gen_ci_f64.py`.
//! xsf's `gamma + ln(x) + c` is accurate there in absolute terms only
//! (`docs/upstream-issues.md`). Si is xsf's everywhere.
//!
//! xsf's `x > 1e9` branch computes `si = pi/2 - cos(x)/x`, `ci = sin(x)/x` and
//! then continues into the `x > 4` branch, which overwrites both; this port
//! keeps the behavior (the dead computation is not reproduced), see
//! `docs/upstream-issues.md`.

use super::consts::SCIPY_EULER;
use super::polevl::{p1evl, polevl};

mod ci_coefficients;

const SICI_SN: [f64; 6] = [
    -8.39167827910303881427E-11,
    4.62591714427012837309E-8,
    -9.75759303843632795789E-6,
    9.76945438170435310816E-4,
    -4.13470316229406538752E-2,
    1.00000000000000000302E0,
];

const SICI_SD: [f64; 6] = [
    2.03269266195951942049E-12,
    1.27997891179943299903E-9,
    4.41827842801218905784E-7,
    9.96412122043875552487E-5,
    1.42085239326149893930E-2,
    9.99999999999999996984E-1,
];

const SICI_CN: [f64; 6] = [
    2.02524002389102268789E-11,
    -1.35249504915790756375E-8,
    3.59325051419993077021E-6,
    -4.74007206873407909465E-4,
    2.89159652607555242092E-2,
    -1.00000000000000000080E0,
];

const SICI_CD: [f64; 6] = [
    4.07746040061880559506E-12,
    3.06780997581887812692E-9,
    1.23210355685883423679E-6,
    3.17442024775032769882E-4,
    5.10028056236446052392E-2,
    4.00000000000000000080E0,
];

const SICI_FN4: [f64; 7] = [
    4.23612862892216586994E0,
    5.45937717161812843388E0,
    1.62083287701538329132E0,
    1.67006611831323023771E-1,
    6.81020132472518137426E-3,
    1.08936580650328664411E-4,
    5.48900223421373614008E-7,
];

const SICI_FD4: [f64; 7] = [
    8.16496634205391016773E0,
    7.30828822505564552187E0,
    1.86792257950184183883E0,
    1.78792052963149907262E-1,
    7.01710668322789753610E-3,
    1.10034357153915731354E-4,
    5.48900252756255700982E-7,
];

const SICI_FN8: [f64; 9] = [
    4.55880873470465315206E-1,
    7.13715274100146711374E-1,
    1.60300158222319456320E-1,
    1.16064229408124407915E-2,
    3.49556442447859055605E-4,
    4.86215430826454749482E-6,
    3.20092790091004902806E-8,
    9.41779576128512936592E-11,
    9.70507110881952024631E-14,
];

const SICI_FD8: [f64; 8] = [
    9.17463611873684053703E-1,
    1.78685545332074536321E-1,
    1.22253594771971293032E-2,
    3.58696481881851580297E-4,
    4.92435064317881464393E-6,
    3.21956939101046018377E-8,
    9.43720590350276732376E-11,
    9.70507110881952025725E-14,
];

const SICI_GN4: [f64; 8] = [
    8.71001698973114191777E-2,
    6.11379109952219284151E-1,
    3.97180296392337498885E-1,
    7.48527737628469092119E-2,
    5.38868681462177273157E-3,
    1.61999794598934024525E-4,
    1.97963874140963632189E-6,
    7.82579040744090311069E-9,
];

const SICI_GD4: [f64; 7] = [
    1.64402202413355338886E0,
    6.66296701268987968381E-1,
    9.88771761277688796203E-2,
    6.22396345441768420760E-3,
    1.73221081474177119497E-4,
    2.02659182086343991969E-6,
    7.82579218933534490868E-9,
];

const SICI_GN8: [f64; 9] = [
    6.97359953443276214934E-1,
    3.30410979305632063225E-1,
    3.84878767649974295920E-2,
    1.71718239052347903558E-3,
    3.48941165502279436777E-5,
    3.47131167084116673800E-7,
    1.70404452782044526189E-9,
    3.85945925430276600453E-12,
    3.14040098946363334640E-15,
];

const SICI_GD8: [f64; 9] = [
    1.68548898811011640017E0,
    4.87852258695304967486E-1,
    4.67913194259625806320E-2,
    1.90284426674399523638E-3,
    3.68475504442561108162E-5,
    3.57043223443740838771E-7,
    1.72693748966316146736E-9,
    3.87830166023954706752E-12,
    3.14040098946363335242E-15,
];

/// `(Si(x), Ci(x))`; for `x < 0` the second value is the real part `Ci(|x|)`.
pub(crate) fn sici(x: f64) -> (f64, f64) {
    use core::f64::consts::FRAC_PI_2;

    let (sign, x) = if x < 0.0 { (true, -x) } else { (false, x) };

    if x == 0.0 {
        return (0.0, f64::NEG_INFINITY);
    }

    if x > 1.0e9 && x.is_infinite() {
        return if sign {
            (-FRAC_PI_2, f64::NAN)
        } else {
            (FRAC_PI_2, 0.0)
        };
    }

    if x > 4.0 {
        // The auxiliary functions are:
        //
        // *si = *si - M_PI_2;
        // c = cos(x);
        // s = sin(x);
        //
        // t = *ci * s - *si * c;
        // a = *ci * c + *si * s;
        //
        // *si = t;
        // *ci = -a;
        let s = x.sin();
        let c = x.cos();
        let z = 1.0 / (x * x);
        let (f, g);
        if x < 8.0 {
            f = polevl(z, &SICI_FN4) / (x * p1evl(z, &SICI_FD4));
            g = z * polevl(z, &SICI_GN4) / p1evl(z, &SICI_GD4);
        } else {
            f = polevl(z, &SICI_FN8) / (x * p1evl(z, &SICI_FD8));
            g = z * polevl(z, &SICI_GN8) / p1evl(z, &SICI_GD8);
        }
        let si = FRAC_PI_2 - f * c - g * s;
        let si = if sign { -si } else { si };
        return (si, f * s - g * c);
    }

    let z = x * x;
    // Nonnegative binary64 values are ordered by their bits, so one unsigned
    // comparison tests x in [2, 4], one x in [0.5, 0.75].
    const SECOND_START: u64 = 2.0_f64.to_bits();
    const SECOND_WIDTH: u64 = 4.0_f64.to_bits() - SECOND_START;
    const FIRST_START: u64 = 0.5_f64.to_bits();
    const FIRST_WIDTH: u64 = 0.75_f64.to_bits() - FIRST_START;
    if x.to_bits().wrapping_sub(SECOND_START) <= SECOND_WIDTH {
        use ci_coefficients::{NEAR_SECOND_ZERO, SECOND_ZERO_HI, SECOND_ZERO_LO};
        let zero = (SECOND_ZERO_HI, SECOND_ZERO_LO);
        return sici_near_ci_zero(x, z, sign, zero, 2.0, &NEAR_SECOND_ZERO);
    }
    if x.to_bits().wrapping_sub(FIRST_START) <= FIRST_WIDTH {
        use ci_coefficients::{FIRST_ZERO_HI, FIRST_ZERO_LO, NEAR_FIRST_ZERO};
        let zero = (FIRST_ZERO_HI, FIRST_ZERO_LO);
        return sici_near_ci_zero(x, z, sign, zero, 0.5, &NEAR_FIRST_ZERO);
    }
    // The Si and Ci rational functions stay in one block, where the compiler
    // pairs their polynomial evaluations.
    let mut s = x * polevl(z, &SICI_SN) / polevl(z, &SICI_SD);
    let c = z * polevl(z, &SICI_CN) / polevl(z, &SICI_CD);

    if sign {
        s = -s;
    }
    // real part if x < 0
    (s, SCIPY_EULER + x.ln() + c)
}

/// `sici` for `|x|` in `[0.5, 0.75]` or `[2, 4]`, about the first or the second
/// positive zero `zero.0 + zero.1` of Ci. The interval starts at the power of
/// two `start` and is cut into pieces of width `start / 8`, one row of `pieces`
/// each.
///
/// `ln(x) + γ + correction` cancels to a few ULP of absolute error near a zero,
/// which flips the sign of the result next to it; the local approximation
/// factors out the distance to the zero instead. It stays out of line so that
/// the common path compiles to the same paired evaluation as before.
#[inline(never)]
fn sici_near_ci_zero<const N: usize, const M: usize>(
    x: f64,
    z: f64,
    sign: bool,
    zero: (f64, f64),
    start: f64,
    pieces: &[[f64; N]; M],
) -> (f64, f64) {
    let s = x * polevl(z, &SICI_SN) / polevl(z, &SICI_SD);
    // The subtraction of zero.0 is exact for x in [zero.0 / 2, 2 zero.0]
    // (Sterbenz), which contains both intervals: [0.31, 1.23] and [1.69, 6.77].
    let d = (x - zero.0) - zero.1;
    // In the binade of start, the three leading bits of the fraction number the
    // pieces, and setting the next bit gives the midpoint m; the upper end of
    // the interval belongs to the last piece. Integer operations keep this off
    // the path to the polynomial; t = x - m is exact (Sterbenz).
    const PIECE: u32 = f64::MANTISSA_DIGITS - 1 - 3;
    let first = start.to_bits();
    let k = ((x.to_bits() - first) >> PIECE).min(M as u64 - 1);
    let middle = f64::from_bits(first + (k << PIECE) + (1 << (PIECE - 1)));
    let t = x - middle;
    let c = d * even_odd(t, &pieces[k as usize]);
    (if sign { -s } else { s }, c)
}

/// The polynomial with the descending coefficients `coef`, as `E(u^2) + u O(u^2)`:
/// two Horner chains of half the length that run in parallel (`u` is at most
/// half a piece and the terms decrease, so the two parts do not cancel).
fn even_odd<const N: usize>(u: f64, coef: &[f64; N]) -> f64 {
    let v = u * u;
    // a holds the powers of the parity of N - 1, b the others.
    let (mut a, mut b) = (coef[0], coef[1]);
    let (pairs, rest) = coef[2..].as_chunks::<2>();
    for &[p, q] in pairs {
        a = a * v + p;
        b = b * v + q;
    }
    match rest {
        [c] => (a * v + c) + u * b,
        _ => b + u * a,
    }
}
