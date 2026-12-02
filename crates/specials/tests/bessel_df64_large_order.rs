//! Large-order double-double `K_n` and `Y_n` against direct mpmath values and independent
//! 600-bit evaluations of the DLMF Debye/Airy expansions. Rows include the `n=1000` dispatch,
//! the `n=16384` Airy switch, and orders through `i64::MIN`; the stated allowance is
//! `(4 |n| + 128) 2^-106` relative for K and times `M_n = sqrt(J_n^2 + Y_n^2)` for Y.

#![cfg(feature = "xprec")]

use specials::{kn, yn};
use xprec::Df64;

fn field_bits(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).unwrap())
}

#[test]
fn large_order_kn_yn_match_reference() {
    let mut count = 0;
    let mut worst = 0.0_f64;
    for line in include_str!("data/bessel_large_order_df64.csv")
        .lines()
        .filter(|line| !line.starts_with('#'))
    {
        let fields: Vec<_> = line.split(',').collect();
        let kind = fields[0];
        let n: i64 = fields[1].parse().unwrap();
        let x = Df64::new_full(field_bits(fields[2]), field_bits(fields[3]));
        let want = Df64::new_full(field_bits(fields[4]), field_bits(fields[5]));
        let scale = field_bits(fields[6]);
        let got = match kind {
            "K" => kn(n, x),
            "Y" => yn(n, x),
            _ => panic!("unknown Bessel kind {kind}"),
        };
        let error = (got - want).abs().hi();
        let allowance = (4.0 * n.unsigned_abs() as f64 + 128.0) * 2.0_f64.powi(-106) * scale;
        worst = worst.max(error / allowance);
        assert!(
            got.is_finite() && error <= allowance,
            "{kind}_{n}({x:?}) = {got:?}, want {want:?}; error {error:e}, allowance {allowance:e}"
        );
        count += 1;
    }
    assert!(count >= 60, "only checked {count} rows");
    assert!(worst <= 1.0, "worst normalized error: {worst:e}");
}

#[test]
fn extreme_orders_finish_with_the_expected_range_class() {
    let one = Df64::from(1.0);
    assert!(kn(i64::MAX, one).is_infinite());
    assert!(kn(i64::MIN, one).is_infinite());
    assert!(yn(i64::MAX, one).is_infinite() && yn(i64::MAX, one).hi().is_sign_negative());
    assert!(yn(i64::MIN, one).is_infinite() && yn(i64::MIN, one).hi().is_sign_negative());

    let huge = Df64::from(1.0e300);
    assert_eq!(kn(i64::MAX, huge), Df64::from(0.0));
    assert_eq!(kn(i64::MIN, huge), Df64::from(0.0));
}
