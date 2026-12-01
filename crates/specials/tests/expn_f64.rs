//! Binary64 regression tests for the generalized exponential integral.

fn check_quadrature(csv: &str, normal_bound: impl Fn(f64) -> u64) {
    let mut failures = Vec::new();
    for row in csv.lines() {
        if row.starts_with('#') {
            continue;
        }
        let fields: Vec<_> = row.split(',').collect();
        let n = fields[0].parse::<i64>().unwrap();
        let x = f64::from_bits(u64::from_str_radix(fields[1], 16).unwrap());
        let reference = f64::from_bits(u64::from_str_radix(fields[2], 16).unwrap());
        let got = specials::expn(n, x);
        let ulps = got.to_bits().abs_diff(reference.to_bits());
        let valid = if reference == 0.0 {
            got.to_bits() == 0
        } else if reference < f64::MIN_POSITIVE {
            got > 0.0 && ulps <= 1
        } else {
            ulps <= normal_bound(x)
        };
        if !valid {
            failures.push(format!(
                "E_{n}({x:?}) = {got:?}, want {reference:?} ({ulps} ULP)"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn large_order_matches_quadrature() {
    check_quadrature(include_str!("data/expn_f64.csv"), |_| 8);
}

#[test]
fn continued_fraction_matches_quadrature() {
    // The test also covers the power series on the other side of x = 1.
    check_quadrature(include_str!("data/expn_cf_f64.csv"), |x| {
        if x <= 1.0 {
            8
        } else {
            4
        }
    });
}
