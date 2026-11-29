//! Bessel functions of integer order, precision-adaptive (#12).
//!
//! Written independently from the formulas of the NIST Digital Library of
//! Mathematical Functions (DLMF), chapter 10; nothing is translated from xsf
//! and no rational or Chebyshev approximation is used. Every series is
//! truncated at `Float::epsilon()` of the scalar type. The functions are
//! evaluated by:
//!
//! * **Power series** (DLMF 10.2.2, 10.8.1, 10.25.2, 10.31.1) for `J`, `Y`
//!   with `|x| <= 2` and for `K` with `x <= 1` (no cancellation there), and
//!   for `I` with `|x| <= 40` (all terms positive).
//! * **Miller's backward recurrence** for `J` with `2 < |x| <= 40` (DLMF
//!   §10.74), normalised by the identity `J_0 + 2 Σ J_2k = 1`, and
//!   Neumann's series for `Y_0` (Abramowitz & Stegun 9.1.88,
//!   `Y_0 = (2/π) {ln(x/2) + γ} J_0 - (4/π) Σ_{k≥1} (-1)^k J_2k / k`). The
//!   series for `Y_1` follows by differentiating it, `Y_1 = -Y_0'`, with
//!   `J_0' = -J_1` and `2 J_n' = J_(n-1) - J_(n+1)`; both were checked
//!   against mpmath:
//!   `Y_0 = (2/π) [(ln(x/2) + γ) J_0 + 2 Σ_{k≥1} (-1)^(k+1) J_2k / k]`,
//!   `Y_1 = (2/π) [-J_0/x + (ln(x/2) + γ - 1) J_1 - Σ_{k≥1} (-1)^k (1/k + 1/(k+1)) J_(2k+1)]`.
//!   The sums have terms of the size of the result and no cancellation beyond
//!   a factor of a few.
//! * **The trapezoidal rule** for `K_0` and `K_1` with `1 < x <= 40`, on
//!   DLMF 10.32.9, `e^x K_ν(x) = ∫_0^∞ exp(-x (cosh t - 1)) cosh(νt) dt`: the
//!   integrand is even, entire and positive, so the rule with step
//!   `h = π²/(x + 85)` converges geometrically (the error is `e^(-π²/h + x)`,
//!   below `1e-37`) and every term is positive.
//! * **Hankel's asymptotic expansions** (DLMF 10.17.3, 10.40.1, 10.40.2) for
//!   `x > 40`, where the smallest term, about `e^(-2x)`, is below `1e-34`. The
//!   phase `x - (ν/2 + 1/4) π` of `J` and `Y` is reduced modulo `2π` exactly
//!   (Payne–Hanek, from the bits of `1/(2π)` in `INV_2PI`), so the result is
//!   accurate for every finite `x`.
//! * **Recurrences in the order** (DLMF 10.6.1, 10.29.1): `K_n` upward from
//!   `K_0` and `K_1` (stable: all terms positive) and `Y_n` upward from `Y_0`
//!   and `Y_1` (stable: `Y_n` is the dominant solution). The `K_n` recurrence
//!   runs on `exp(x) K_j(x)` with a separate binary exponent and applies
//!   `exp(-x)` at the end as `2^-q exp(-r)`, so it neither overflows nor
//!   underflows while `K_n(x)` is in range.
//!
//! `ln(x/2)` is `ln x - ln 2` where the half of `x` is inexact (below
//! `2^-1021`), and `a/x` is scaled by `2^600` where `1/x` overflows the
//! double-double division (below `2^-1000`).
//!
//! Accuracy near the zeros of `J` and `Y` is absolute (about `1e-31` times the
//! amplitude `1/√x` of the oscillation), as in any evaluation that does not
//! expand about the zero.
//!
//! The case analysis of the special values (zeros, poles, infinities, the sign
//! of zero) follows xsf, so that both strategies return SciPy's values. The
//! overflowing quantities use the helpers `mul`, `div` and `add` of the parent
//! module (xprec returns NaN where a double-double product overflows).

use super::tables::EULER_GAMMA;
use super::{add, div, ln, mul, sqrt};
use crate::real::{c, k, Real};

/// `J` and `Y` use the power series up to this `|x|`.
const SERIES_JY: f64 = 2.0;
/// `K` uses the power series up to this `x`.
const SERIES_K: f64 = 1.0;
/// Hankel's expansions and the unscaled/scaled switch start above this `|x|`
/// (the power series of `I` and the Miller recurrence end here).
const ASYMPTOTIC: f64 = 40.0;
/// `I` overflows above this `x` (`I_0(713.9869...)` is the largest `f64`).
const I_OVERFLOW: f64 = 720.0;
/// `K` is below the smallest subnormal above this `x`.
const K_UNDERFLOW: f64 = 760.0;

/// `ln 2` in three words (mpmath, 400 bits): `q ln 2` is exact to `2^-155` in double-double for
/// an integer `q` below `2^53`, as each product of two `f64` is.
const LN2_PIECES: [f64; 3] = [
    core::f64::consts::LN_2,
    2.3190468138462996e-17,
    5.707708438416212e-34,
];

/// `1/(2π)` in binary, most significant word first: `INV_2PI[0]` holds the
/// bits `b_1 ... b_64` of `Σ b_i 2^-i`. Generated with mpmath (2000 bits).
const INV_2PI: [u64; 20] = [
    0x28be60db9391054a,
    0x7f09d5f47d4d3770,
    0x36d8a5664f10e410,
    0x7f9458eaf7aef158,
    0x6dc91b8e909374b8,
    0x01924bba82746487,
    0x3f877ac72c4a69cf,
    0xba208d7d4baed121,
    0x3a671c09ad17df90,
    0x4e64758e60d4ce7d,
    0x272117e2ef7e4a0e,
    0xc7fe25fff7816603,
    0xfbcbc462d6829b47,
    0xdb4d9fb3c9f2c26d,
    0xd3d18fd9a797fa8b,
    0x5d49eeb1faf97c5e,
    0xcf41ce7de294a4ba,
    0x9afed7ec47e35742,
    0x1580cc11bf1edaea,
    0xfc33ef0826bd0d87,
];

fn euler<T: Real>() -> T {
    c(EULER_GAMMA)
}

fn int<T: Real>(n: u64) -> T {
    k(n as f64)
}

/// `ln(x/2)` for `x > 0`. Below `2^-1021` the half of `x` can be inexact (its high word is
/// subnormal; `2^-1074` halves to 0), so it is `ln x - ln 2` there.
fn ln_half<T: Real>(x: T) -> T {
    if x.approx_f64() < 2.0_f64.powi(-1021) {
        ln(x) - T::LN_2()
    } else {
        ln(x * k(0.5))
    }
}

/// `a / x` for `x > 0`, also where `1/x` overflows the double-double division (`x` below
/// `2^-1000`, where it loses the low word or returns NaN): both scaled by `2^600`.
fn div_tiny<T: Real>(a: T, x: T) -> T {
    if x.approx_f64() < 2.0_f64.powi(-1000) {
        let s = k::<T>(2.0_f64.powi(600));
        mul(div(a, x * s), s)
    } else {
        div(a, x)
    }
}

// ---------------------------------------------------------------------------
// Exact reduction of a phase modulo 2π.
// ---------------------------------------------------------------------------

/// The 64 bits `b_start ... b_(start+63)` of `1/(2π)`; bits with an index
/// below 1 or beyond the table are zero.
fn inv_2pi_bits(start: i64) -> u64 {
    let word = |i: i64| -> u64 {
        if (0..INV_2PI.len() as i64).contains(&i) {
            INV_2PI[i as usize]
        } else {
            0
        }
    };
    let s = start - 1;
    if s <= -64 {
        0
    } else if s < 0 {
        word(0) >> (-s) as u32
    } else {
        let (w, off) = (s / 64, (s % 64) as u32);
        if off == 0 {
            word(w)
        } else {
            (word(w) << off) | (word(w + 1) >> (64 - off))
        }
    }
}

/// `v` modulo `2π`, in `[-π, π]`, for a finite `f64` `v`: the fraction of
/// `v/(2π)` from the bits of `1/(2π)` (Payne–Hanek), good to about `2^-128`
/// radians, then multiplied by `2π` in the type `T`.
fn reduce_f64<T: Real>(v: f64) -> T {
    if v == 0.0 {
        return T::zero();
    }
    let bits = v.abs().to_bits();
    let ef = ((bits >> 52) & 0x7ff) as i64;
    let (m, e) = if ef == 0 {
        (bits & ((1 << 52) - 1), -1074)
    } else {
        ((bits & ((1 << 52) - 1)) | (1 << 52), ef - 1075)
    };
    // v = ± m 2^e; the fractional part of m 2^e/(2π) = m Σ b_i 2^(e-i) only
    // involves the bits b_i with i > e. A 192-bit window gives 2^-139.
    let w0 = u128::from(inv_2pi_bits(e + 1));
    let w1 = u128::from(inv_2pi_bits(e + 65));
    let w2 = u128::from(inv_2pi_bits(e + 129));
    let m = u128::from(m);
    let t0 = m * w2;
    let t1 = m * w1 + (t0 >> 64);
    let t2 = m * w0 + (t1 >> 64);
    // The top 128 bits of the fraction, as a signed fraction in [-1/2, 1/2).
    let top = ((t2 as u64 as u128) << 64) | (t1 as u64 as u128);
    let mut s = top as i128;
    if v < 0.0 {
        s = s.wrapping_neg();
    }
    let hi = s as f64;
    let lo = s.wrapping_sub(hi as i128) as f64;
    let scale = 2.0_f64.powi(-128);
    let frac = T::from_dd(hi * scale, 0.0) + T::from_dd(lo * scale, 0.0);
    frac * (T::PI() + T::PI())
}

/// `x` modulo `2π` (in `[-2π, 2π]`, accurate to about `1e-37` absolute) for a
/// finite `x`; the two words of a double-double are reduced separately.
fn reduce_2pi<T: Real>(x: T) -> T {
    let hi = x.approx_f64();
    let lo = (x - T::from_dd(hi, 0.0)).approx_f64();
    let r = reduce_f64::<T>(hi);
    if lo == 0.0 {
        r
    } else {
        r + reduce_f64::<T>(lo)
    }
}

// ---------------------------------------------------------------------------
// Power series.
// ---------------------------------------------------------------------------

/// `Σ_k s^k z^k/(k!)²` (`s = ±1`) and `Σ_{k≥1} H_k s^k z^k/(k!)²` for
/// `z = x²/4`; `H_k` is the harmonic number.
fn series0<T: Real>(z: T, negative: bool, harmonic: bool) -> (T, T) {
    let eps = T::epsilon();
    let zs = if negative { -z } else { z };
    let mut term = T::one();
    let mut sum = T::one();
    let mut h = T::zero();
    let mut hsum = T::zero();
    for i in 1..400_u64 {
        let kf = int::<T>(i);
        term = term * zs / (kf * kf);
        sum = sum + term;
        if harmonic {
            h = h + kf.recip();
            hsum = hsum + h * term;
        }
        if term.abs() <= k::<T>(0.01) * eps * sum.abs() {
            break;
        }
    }
    (sum, hsum)
}

/// `Σ_k s^k z^k/(k!(k+1)!)` and `Σ_k (H_k + H_(k+1)) s^k z^k/(k!(k+1)!)`.
fn series1<T: Real>(z: T, negative: bool, harmonic: bool) -> (T, T) {
    let eps = T::epsilon();
    let zs = if negative { -z } else { z };
    let mut term = T::one();
    let mut sum = T::one();
    let mut h = T::zero(); // H_k
    let mut hsum = T::one(); // k = 0: H_0 + H_1 = 1
    for i in 1..400_u64 {
        let kf = int::<T>(i);
        term = term * zs / (kf * (kf + T::one()));
        sum = sum + term;
        if harmonic {
            h = h + kf.recip();
            hsum = hsum + (h + h + (kf + T::one()).recip()) * term;
        }
        if term.abs() <= k::<T>(0.01) * eps * sum.abs() {
            break;
        }
    }
    (sum, hsum)
}

/// `(J_0, J_1, Y_0, Y_1)` for `0 < x <= 2`.
fn jy_series<T: Real>(x: T, need_y: bool) -> (T, T, T, T) {
    let z = x * x * k(0.25);
    let half = x * k(0.5);
    let (s0, hs0) = series0(z, true, need_y);
    let (s1, hs1) = series1(z, true, need_y);
    let j0 = s0;
    let j1 = half * s1;
    if !need_y {
        return (j0, j1, T::zero(), T::zero());
    }
    let two_pi = T::FRAC_2_PI();
    let lx = ln_half(x);
    let y0 = two_pi * ((lx + euler()) * j0 - hs0);
    // -(2/(π x)) + (2/π) [ln(x/2) J_1 - (x/4) (Σ (H_k + H_(k+1)) u_k - 2γ Σ u_k)]
    let two_gamma = euler::<T>() + euler::<T>();
    let y1 = add(
        -div_tiny(two_pi, x),
        two_pi * (lx * j1 - x * k(0.25) * (hs1 - two_gamma * s1)),
    );
    (j0, j1, y0, y1)
}

// ---------------------------------------------------------------------------
// Miller's recurrence with Neumann's series.
// ---------------------------------------------------------------------------

/// `(J_0, J_1, Y_0, Y_1)` for `2 < x <= 40`.
fn jy_neumann<T: Real>(x: T, need_y: bool) -> (T, T, T, T) {
    let mut n = (2.0 * x.approx_f64()) as u64 + 40;
    n += n % 2;
    let inv = k::<T>(2.0) / x;
    // Unnormalised values J_(m+1), J_m, starting from J_n = 1 (DLMF 3.6(iv)).
    let mut jp = T::zero();
    let mut jc = T::one();
    let mut norm = T::zero();
    let mut even = T::zero(); // Σ_{k≥1} (-1)^(k+1) J_2k / k
    let mut odd = T::zero(); // Σ_{k≥1} (-1)^k (1/k + 1/(k+1)) J_(2k+1)
    let mut m = n;
    loop {
        if m == 0 {
            norm = norm + jc;
        } else if m.is_multiple_of(2) {
            norm = norm + jc + jc;
            if need_y {
                let kk = m / 2;
                let term = jc / int::<T>(kk);
                even = if kk % 2 == 1 {
                    even + term
                } else {
                    even - term
                };
            }
        } else if need_y && m >= 3 {
            let kk = (m - 1) / 2;
            let (a, b) = (int::<T>(kk).recip(), int::<T>(kk + 1).recip());
            let term = (a + b) * jc;
            odd = if kk % 2 == 1 { odd - term } else { odd + term };
        }
        if m == 0 {
            break;
        }
        let next = inv * int::<T>(m) * jc - jp;
        jp = jc;
        jc = next;
        m -= 1;
    }
    // jc = J_0, jp = J_1 (unnormalised).
    let j0 = jc / norm;
    let j1 = jp / norm;
    if !need_y {
        return (j0, j1, T::zero(), T::zero());
    }
    let two_pi = T::FRAC_2_PI();
    let l = ln(x * k(0.5)) + euler();
    let y0 = two_pi * (l * j0 + (even / norm) * k(2.0));
    let y1 = two_pi * (-(j0 / x) + (l - T::one()) * j1 - odd / norm);
    (j0, j1, y0, y1)
}

// ---------------------------------------------------------------------------
// Hankel's expansions.
// ---------------------------------------------------------------------------

/// Calls `f(k, t_k)` for the terms `t_k = a_k(ν)/x^k` of Hankel's expansions
/// (DLMF 10.17.1, `ν = 0` or `1`) until they stop decreasing or fall below
/// `epsilon/10`.
fn hankel_terms<T: Real>(nu: i64, x: T, mut f: impl FnMut(u64, T)) {
    let eps = T::epsilon();
    let mu = 4 * nu * nu;
    let mut t = T::one();
    f(0, t);
    let mut prev = T::one();
    for i in 1..500_u64 {
        let odd = (2 * i - 1) as i64;
        let num = k::<T>((mu - odd * odd) as f64);
        t = div(t * num, mul(int::<T>(8 * i), x));
        if t.abs() >= prev {
            break;
        }
        f(i, t);
        prev = t.abs();
        if prev <= k::<T>(0.1) * eps {
            break;
        }
    }
}

/// `(J_ν(x), Y_ν(x))` for `x > 40`, `ν = 0` or `1` (DLMF 10.17.3).
fn jy_hankel<T: Real>(nu: i64, x: T) -> (T, T) {
    let mut p = T::one();
    let mut q = T::zero();
    hankel_terms(nu, x, |i, t| match i % 4 {
        1 => q = q + t,
        2 => p = p - t,
        3 => q = q - t,
        0 if i > 0 => p = p + t,
        _ => {}
    });
    let chi = reduce_2pi(x) - k::<T>((2 * nu + 1) as f64) * T::FRAC_PI_4();
    let (s, co) = (chi.sin(), chi.cos());
    let amp = div(sqrt(T::FRAC_2_PI()), sqrt(x));
    (amp * (p * co - q * s), amp * (p * s + q * co))
}

/// `Σ (±1)^k t_k` of Hankel's expansion for `ν`: `+1` is the `K` series,
/// `-1` the `I` series.
fn hankel_sum<T: Real>(nu: i64, x: T, alternating: bool) -> T {
    let mut sum = T::zero();
    hankel_terms(nu, x, |i, t| {
        sum = if alternating && i % 2 == 1 {
            sum - t
        } else {
            sum + t
        };
    });
    sum
}

// ---------------------------------------------------------------------------
// I and K.
// ---------------------------------------------------------------------------

/// `e^(x/2) v e^(x/2)`, overflowing to `+inf`.
fn times_exp<T: Real>(v: T, x: T) -> T {
    let e = (x * k(0.5)).exp();
    mul(mul(v, e), e)
}

/// `exp(-x) I_ν(x)` for `x >= 0`, `ν = 0` or `1`.
fn i_scaled<T: Real>(nu: i64, x: T) -> T {
    if x.approx_f64() <= ASYMPTOTIC {
        let z = x * x * k(0.25);
        let v = if nu == 0 {
            series0(z, false, false).0
        } else {
            x * k(0.5) * series1(z, false, false).0
        };
        v * (-x).exp()
    } else {
        // exp(-x) I_ν(x) = S / sqrt(2π x), S = Σ (-1)^k a_k(ν)/x^k (DLMF 10.40.1).
        let s = hankel_sum(nu, x, true);
        div(s, sqrt(T::PI() + T::PI()) * sqrt(x))
    }
}

/// `I_ν(x)` for `x >= 0`, `ν = 0` or `1`.
fn i_plain<T: Real>(nu: i64, x: T) -> T {
    let xf = x.approx_f64();
    if xf <= ASYMPTOTIC {
        let z = x * x * k(0.25);
        if nu == 0 {
            series0(z, false, false).0
        } else {
            x * k(0.5) * series1(z, false, false).0
        }
    } else if xf > I_OVERFLOW {
        T::infinity()
    } else {
        times_exp(i_scaled(nu, x), x)
    }
}

/// `exp(x) K_ν(x)` for `x > 0`, `ν = 0` or `1`.
fn k_scaled<T: Real>(nu: i64, x: T) -> T {
    let xf = x.approx_f64();
    if xf <= SERIES_K {
        let z = x * x * k(0.25);
        let half = x * k(0.5);
        let lx = ln_half(x);
        let v = if nu == 0 {
            let (i0, hs) = series0(z, false, true);
            hs - (lx + euler()) * i0
        } else {
            let (s1, hs1) = series1(z, false, true);
            let two_gamma = euler::<T>() + euler::<T>();
            let i1 = half * s1;
            add(
                div_tiny(T::one(), x),
                lx * i1 - x * k(0.25) * (hs1 - two_gamma * s1),
            )
        };
        mul(v, x.exp())
    } else if xf <= ASYMPTOTIC {
        let (k0e, k1e) = k_trapezoid(x);
        if nu == 0 {
            k0e
        } else {
            k1e
        }
    } else {
        // exp(x) K_ν(x) = sqrt(π/2) S / sqrt(x), S = Σ a_k(ν)/x^k (DLMF 10.40.2).
        div(sqrt(T::FRAC_PI_2()) * hankel_sum(nu, x, false), sqrt(x))
    }
}

/// `(exp(x) K_0(x), exp(x) K_1(x))` for `1 < x <= 40` by the trapezoidal rule
/// on `∫_0^∞ exp(-x (cosh t - 1)) cosh(νt) dt` (DLMF 10.32.9), with
/// `cosh t - 1 = 2 sinh²(t/2)`.
fn k_trapezoid<T: Real>(x: T) -> (T, T) {
    let pi = T::PI();
    let h = pi * pi / (x + k(85.0));
    // sinh(jh/2) and cosh(jh/2) by the addition formulas.
    let (step_s, step_c) = {
        let hh = h * k(0.5);
        (hh.sinh(), hh.cosh())
    };
    let (mut sh, mut ch) = (T::zero(), T::one());
    let two_x = x + x;
    let mut s0 = k::<T>(0.5);
    let mut s1 = k::<T>(0.5);
    for _ in 0..1000 {
        let next_s = sh * step_c + ch * step_s;
        ch = ch * step_c + sh * step_s;
        sh = next_s;
        let sh2 = sh * sh;
        let u = two_x * sh2;
        // exp(-u) is below 1e-39 (cosh t <= 1 + u/x).
        if u.approx_f64() > 90.0 {
            break;
        }
        let f = (-u).exp();
        s0 = s0 + f;
        s1 = s1 + f * (T::one() + sh2 + sh2);
    }
    (h * s0, h * s1)
}

/// `K_ν(x)` from the scaled value, with `exp(-x)` in two halves.
fn k_unscale<T: Real>(v: T, x: T) -> T {
    if x.approx_f64() > K_UNDERFLOW {
        return T::zero();
    }
    let e = (-x * k(0.5)).exp();
    mul(mul(v, e), e)
}

// ---------------------------------------------------------------------------
// Public (crate) functions.
// ---------------------------------------------------------------------------

/// `J_0(x)`.
pub(crate) fn j0<T: Real>(x: T) -> T {
    let a = x.abs();
    let af = a.approx_f64();
    if af <= SERIES_JY {
        jy_series(a, false).0
    } else if af <= ASYMPTOTIC {
        jy_neumann(a, false).0
    } else {
        jy_hankel(0, a).0
    }
}

/// `J_1(x)`.
pub(crate) fn j1<T: Real>(x: T) -> T {
    if x == T::zero() {
        return x;
    }
    let a = x.abs();
    let af = a.approx_f64();
    let v = if af <= SERIES_JY {
        jy_series(a, false).1
    } else if af <= ASYMPTOTIC {
        jy_neumann(a, false).1
    } else {
        jy_hankel(1, a).0
    };
    if x < T::zero() {
        -v
    } else {
        v
    }
}

/// `Y_0(x)`: `-inf` at 0, NaN for `x < 0`.
pub(crate) fn y0<T: Real>(x: T) -> T {
    if x == T::zero() {
        return T::neg_infinity();
    }
    if x < T::zero() {
        return T::nan();
    }
    let xf = x.approx_f64();
    if xf <= SERIES_JY {
        jy_series(x, true).2
    } else if xf <= ASYMPTOTIC {
        jy_neumann(x, true).2
    } else {
        jy_hankel(0, x).1
    }
}

/// `Y_1(x)`: `-inf` at 0, NaN for `x < 0`.
pub(crate) fn y1<T: Real>(x: T) -> T {
    if x == T::zero() {
        return T::neg_infinity();
    }
    if x < T::zero() {
        return T::nan();
    }
    let xf = x.approx_f64();
    if xf <= SERIES_JY {
        jy_series(x, true).3
    } else if xf <= ASYMPTOTIC {
        jy_neumann(x, true).3
    } else {
        jy_hankel(1, x).1
    }
}

/// `I_0(x)`.
pub(crate) fn i0<T: Real>(x: T) -> T {
    i_plain(0, x.abs())
}

/// `exp(-|x|) I_0(x)`.
pub(crate) fn i0e<T: Real>(x: T) -> T {
    i_scaled(0, x.abs())
}

/// `I_1(x)`.
pub(crate) fn i1<T: Real>(x: T) -> T {
    if x == T::zero() {
        return T::zero();
    }
    let v = i_plain(1, x.abs());
    if x < T::zero() {
        -v
    } else {
        v
    }
}

/// `exp(-|x|) I_1(x)`.
pub(crate) fn i1e<T: Real>(x: T) -> T {
    if x == T::zero() {
        return T::zero();
    }
    let v = i_scaled(1, x.abs());
    if x < T::zero() {
        -v
    } else {
        v
    }
}

/// `K_ν(x)` or `exp(x) K_ν(x)` for `ν = 0` or `1`: `+inf` at 0, NaN for `x < 0`.
fn k01<T: Real>(nu: i64, x: T, scaled: bool) -> T {
    if x == T::zero() {
        return T::infinity();
    }
    if x < T::zero() {
        return T::nan();
    }
    let v = k_scaled(nu, x);
    if scaled {
        v
    } else {
        k_unscale(v, x)
    }
}

/// `K_0(x)`.
pub(crate) fn k0<T: Real>(x: T) -> T {
    k01(0, x, false)
}

/// `exp(x) K_0(x)`.
pub(crate) fn k0e<T: Real>(x: T) -> T {
    k01(0, x, true)
}

/// `K_1(x)`.
pub(crate) fn k1<T: Real>(x: T) -> T {
    k01(1, x, false)
}

/// `exp(x) K_1(x)`.
pub(crate) fn k1e<T: Real>(x: T) -> T {
    k01(1, x, true)
}

/// `K_n(x)` for any integer `n` (`K_(-n) = K_n`): `+inf` at 0 and on overflow,
/// NaN for `x < 0`. The cost is linear in `|n|` until the result overflows.
///
/// `exp(x) K_j(x) = cur 2^e`: where the scaled recurrence would overflow, both
/// terms are scaled by `2^-512` (exactly). The scaled values only grow with `j`,
/// so the loop ends with `+inf` as soon as `K_j(x)` is certainly above the
/// `f64` range.
pub(crate) fn kn<T: Real>(n: i64, x: T) -> T {
    if x == T::zero() {
        return T::infinity();
    }
    if x < T::zero() {
        return T::nan();
    }
    let n = n.unsigned_abs();
    let mut prev = k_scaled(0, x);
    if n == 0 {
        return k_unscale(prev, x);
    }
    let mut cur = k_scaled(1, x);
    let inv = div(k::<T>(2.0), x);
    let scale = k::<T>(2.0_f64.powi(-512));
    let mut e: i64 = 0;
    // exp(x) K_(j+1) = exp(x) K_(j-1) + (2j/x) exp(x) K_j.
    for j in 1..n {
        let step = |prev: T, cur: T| add(prev, mul(mul(inv, int::<T>(j)), cur));
        let mut next = step(prev, cur);
        if !next.is_finite() {
            prev = prev * scale;
            cur = cur * scale;
            e += 512;
            next = step(prev, cur);
            if !next.is_finite() {
                // `2j/x > 2^512`: then `x < 2^-448`, `exp(-x) = 1` and `K_(j+1)(x) > 2^1024`.
                return T::infinity();
            }
        }
        prev = cur;
        cur = next;
        if e > 0 && log2_scaled(cur, e, x) > 1026.0 {
            return T::infinity();
        }
    }
    if e == 0 && x.approx_f64() <= K_UNDERFLOW {
        k_unscale(cur, x)
    } else {
        unscale_exp(cur, e, x)
    }
}

/// `log2(v 2^e exp(-x))`, to about `1e-6`.
fn log2_scaled<T: Real>(v: T, e: i64, x: T) -> f64 {
    v.approx_f64().log2() + e as f64 - x.approx_f64() * core::f64::consts::LOG2_E
}

/// `v 2^e exp(-x)` for a positive `v`: `x = q ln 2 + r` with `abs(r) <= ln 2 / 2`
/// (`LN2_PIECES`), so the result is `(v exp(-r)) 2^(e - q)`.
fn unscale_exp<T: Real>(v: T, e: i64, x: T) -> T {
    let est = log2_scaled(v, e, x);
    if est < -1080.0 {
        return T::zero();
    }
    if est > 1026.0 {
        return T::infinity();
    }
    // Here q < e + 1100 + log2(v) < 2^53.
    let q = (x.approx_f64() * core::f64::consts::LOG2_E).round();
    let mut r = x;
    for p in LN2_PIECES {
        r = r - k::<T>(q) * k::<T>(p);
    }
    let shift = e - q as i64;
    super::ldexp(mul(v, (-r).exp()), shift.clamp(-4000, 4000) as i32)
}

/// `Y_n(x)` for any integer `n` (`Y_(-n) = (-1)^n Y_n`): `-inf` (times
/// `(-1)^n`) at 0 and on overflow, NaN for `x < 0`. The cost is linear in
/// `|n|` until the recurrence overflows.
pub(crate) fn yn<T: Real>(n: i64, x: T) -> T {
    let sign = if n < 0 && n.unsigned_abs() & 1 == 1 {
        -T::one()
    } else {
        T::one()
    };
    let n = n.unsigned_abs();
    if n == 0 {
        return mul(sign, y0(x));
    }
    if n == 1 {
        return mul(sign, y1(x));
    }
    if x == T::zero() {
        return mul(T::neg_infinity(), sign);
    }
    if x < T::zero() {
        return T::nan();
    }
    let mut anm2 = y0(x);
    let mut anm1 = y1(x);
    let inv = div(k::<T>(2.0), x);
    let mut an = anm1;
    for j in 1..n {
        an = add(mul(mul(inv, int::<T>(j)), anm1), -anm2);
        anm2 = anm1;
        anm1 = an;
        if !an.is_finite() {
            break;
        }
    }
    mul(sign, an)
}
