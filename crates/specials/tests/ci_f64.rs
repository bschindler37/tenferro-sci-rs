//! Check Ci at its second positive zero for both signs of the argument.

#[test]
fn ci_preserves_sign_near_its_second_positive_zero() {
    for row in include_str!("data/ci_zero_f64.csv")
        .lines()
        .filter(|line| !line.starts_with('#'))
    {
        let mut fields = row.split(',');
        let mut next = || f64::from_bits(u64::from_str_radix(fields.next().unwrap(), 16).unwrap());
        let (x, si_reference, ci_reference) = (next(), next(), next());
        for sign in [1.0, -1.0] {
            let (si, ci) = specials::sici(sign * x);
            assert!(
                ci.is_finite()
                    && ci != 0.0
                    && ci.is_sign_negative() == ci_reference.is_sign_negative(),
                "Ci({x:?}) = {ci:?}, want {ci_reference:?}"
            );
            let ci_ulps = ci.to_bits().abs_diff(ci_reference.to_bits());
            // The adjacent inputs on the old path have cancellation in the
            // sum of the logarithm and the rational correction.
            let accurate = if (3.25..=3.5).contains(&x) {
                ci_ulps <= 4
            } else {
                (ci - ci_reference).abs() <= 8e-16
            };
            assert!(
                accurate,
                "Ci({x:?}) = {ci:?}, want {ci_reference:?} ({ci_ulps} ULP)"
            );
            assert!(
                si.to_bits().abs_diff((sign * si_reference).to_bits()) <= 8,
                "Si({:?}) = {si:?}, want {:?}",
                sign * x,
                sign * si_reference
            );
        }
    }
}
