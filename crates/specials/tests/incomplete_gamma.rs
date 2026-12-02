//! Public incomplete-gamma paths. Upstream regression cases are ported from
//! scipy/xsf tests/xsf_tests/test_gammainc.cpp at
//! 31177fd9a458539cf05c04d215341245d0245e53 (BSD-3-Clause, crate license files).
use specials::{gammainc, gammaincc, gammainccinv, gammaincinv, Real};

fn regressions<T: Real>() {
    for (a, x, p) in [
        (f64::MAX, 3., 0.),
        (4.4e306, 3.7e180, 0.),
        (2.54e305, 1e308, 1.),
    ] {
        assert_eq!(
            gammainc(T::from_dd(a, 0.), T::from_dd(x, 0.)).approx_f64(),
            p
        );
        assert_eq!(
            gammaincc(T::from_dd(a, 0.), T::from_dd(x, 0.)).approx_f64(),
            1. - p
        );
    }
    for (a, x, q) in [
        (1e-300, 0.5, 5.597735947761608e-301),
        (1e-300, 5., 1.1482955912753257e-303),
    ] {
        let out = gammaincc(T::from_dd(a, 0.), T::from_dd(x, 0.)).approx_f64();
        assert!(
            (out / q - 1.).abs() <= 2e-15,
            "a={a} x={x} got={out} expected={q}"
        );
    }
}
#[test]
fn xsf_regressions_f64() {
    regressions::<f64>();
}
#[cfg(feature = "xprec")]
#[test]
fn xsf_regressions_df64() {
    regressions::<xprec::Df64>();
}

#[test]
fn elementary_gamma_identities() {
    for x in [0.01_f64, 0.5, 1., 10.] {
        assert!((gammaincc(1., x) - (-x).exp()).abs() < 2e-15);
        assert!((gammainc(1., x) + (-x).exp() - 1.).abs() < 2e-15);
    }
    assert!((gammaincinv(1., 0.5) - 2_f64.ln()).abs() < 2e-15);
    assert!((gammainccinv(1., 0.5) - 2_f64.ln()).abs() < 2e-15);
}

#[path = "../src/refdata.rs"]
mod refdata;
const NAMES: [&str; 4] = ["gammainc", "gammaincc", "gammaincinv", "gammainccinv"];
fn eval<T: Real>(name: &str, a: T, x: T) -> T {
    match name {
        "gammainc" => gammainc(a, x),
        "gammaincc" => gammaincc(a, x),
        "gammaincinv" => gammaincinv(a, x),
        "gammainccinv" => gammainccinv(a, x),
        _ => unreachable!(),
    }
}
fn checked<T: Real>(name: &str, a: T, x: T, reference: (f64, f64), tol: f64) -> f64 {
    let got = eval(name, a, x);
    let want = T::from_dd(reference.0, reference.1);
    if !want.is_finite() {
        assert!(
            refdata::same(got, reference.0),
            "{name}({a:?},{x:?})={got:?}, expected {want:?}"
        );
        return 0.;
    }
    assert!(
        got.is_finite(),
        "{name}({a:?},{x:?})={got:?}, expected {want:?}"
    );
    let diff = (got - want).abs().approx_f64();
    let condition = if reference.0 != 0. && tol < 1e-20 && !name.ends_with("inv") {
        tol + 32. * 2_f64.powi(-106) * reference.0.abs().ln().abs()
    } else if reference.0 != 0. && !name.ends_with("inv") {
        tol + 16. * f64::EPSILON * reference.0.abs().ln().abs()
    } else {
        tol
    };
    let bound = condition * reference.0.abs() + 4. * f64::from_bits(1);
    assert!(
        diff <= bound,
        "{name}({a:?},{x:?})={got:?}, expected {want:?}; diff {diff:e}, bound {bound:e}"
    );
    if reference.0 == 0. {
        0.
    } else {
        diff / reference.0.abs()
    }
}
#[test]
fn f64_mpmath_and_scipy() {
    for name in NAMES {
        let mut count = 0;
        let mut worst = 0_f64;
        for r in refdata::rows(name).into_iter().filter(|r| r.is_f64()) {
            worst = worst.max(checked(name, r.args[0].0, r.args[1].0, r.reference, 2e-13));
            if let Some(s) = r.scipy {
                // SciPy 1.16.3 predates xsf gh-456 (subnormal shape P=0).
                if matches!(name, "gammainc" | "gammaincc")
                    && r.args[0].0 < f64::MIN_POSITIVE
                    && r.args[1].0 <= 1.1
                {
                    if name == "gammainc" {
                        assert_eq!(s, 0.);
                    }
                    continue;
                }
                let out = eval(name, r.args[0].0, r.args[1].0);
                if name.ends_with("inv") && r.args[0].0 < f64::MIN_POSITIVE {
                    continue;
                }
                if s == 0. && out > 0. && out < f64::MIN_POSITIVE {
                    assert!(!name.ends_with("inv"));
                    continue;
                }
                assert!(
                    refdata::extended_relative_error(out, s) <= 2e-12
                        || (out - s).abs() <= 4. * f64::from_bits(1),
                    "SciPy parity {name} row {}: {out:e} vs {s:e}",
                    r.line
                );
            }
            count += 1;
        }
        assert!(count >= 40);
        println!("{name}: {count} f64 oracle rows, worst relative error {worst:e}");
    }
}
#[test]
fn f64_xsref() {
    let mut failures = Vec::new();
    for name in NAMES {
        let rows = refdata::xsref_rows(name);
        assert!(rows.len() > 600);
        for r in rows {
            let out = eval(name, r.args[0], r.args[1]);
            let tolerance = if cfg!(all(target_os = "macos", target_arch = "aarch64"))
                && name == "gammainccinv"
                && matches!(r.line, 41 | 356)
            {
                assert!(r.fallback);
                r.tol.max(r.tol_darwin)
            } else {
                r.tol
            };
            if refdata::extended_relative_error(out, r.desired)
                > refdata::adjust_tolerance(tolerance)
            {
                failures.push(format!(
                    "{name} line {} {:?}: {out:e} vs {:e}, tol {:e}",
                    r.line,
                    r.args,
                    r.desired,
                    refdata::adjust_tolerance(tolerance)
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures\n{}",
        failures.len(),
        failures
            .iter()
            .take(30)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
#[cfg(feature = "xprec")]
#[test]
fn df64_mpmath() {
    use xprec::Df64;
    for name in NAMES {
        let mut count = 0;
        let mut worst = 0_f64;
        for r in refdata::rows(name) {
            worst = worst.max(checked(
                name,
                Df64::new_full(r.args[0].0, r.args[0].1),
                Df64::new_full(r.args[1].0, r.args[1].1),
                r.reference,
                2e-29,
            ));
            count += 1;
        }
        assert!(count >= 40);
        println!("{name}: {count} Df64 oracle rows, worst relative error {worst:e}");
    }
}
#[cfg(feature = "xprec")]
#[test]
fn df64_xsref_mpmath() {
    use xprec::Df64;
    for name in NAMES {
        let mut count = 0;
        for r in refdata::xsref_rows(name) {
            if let Some(reference) = r.dd {
                checked(
                    name,
                    Df64::new(r.args[0]),
                    Df64::new(r.args[1]),
                    reference,
                    2e-29,
                );
                count += 1;
            }
        }
        assert!(
            count > 500,
            "{name}: {count} arbitrary-precision xsref rows"
        );
    }
}
#[test]
fn special_values() {
    for a in [f64::NAN, -1., -0., 0., 1., f64::INFINITY] {
        for x in [f64::NAN, -1., -0., 0., 1., f64::INFINITY] {
            if a == 1. && x == 1. {
                continue;
            }
            let expected = if a.is_nan()
                || x.is_nan()
                || a < 0.
                || x < 0.
                || (a == 0. && x == 0.)
                || (a.is_infinite() && x.is_infinite())
            {
                f64::NAN
            } else if a == 0. || x.is_infinite() {
                1.
            } else {
                0.
            };
            for upper in [false, true] {
                let name = if upper { "gammaincc" } else { "gammainc" };
                let want = if upper { 1. - expected } else { expected };
                assert!(refdata::same(eval(name, a, x), want), "{name}({a},{x})");
                #[cfg(feature = "xprec")]
                assert!(
                    refdata::same(eval(name, xprec::Df64::new(a), xprec::Df64::new(x)), want),
                    "Df64 {name}({a},{x})"
                );
            }
        }
    }
}

#[test]
fn inverse_boundaries() {
    for name in ["gammaincinv", "gammainccinv"] {
        let upper = name.ends_with("ccinv");
        for a in [-1., 0., 1., f64::INFINITY, f64::NAN] {
            for p in [-1., 0., 0.5, 1., 2., f64::NAN] {
                let want = if a.is_nan() || p.is_nan() || a < 0. || !(0. ..=1.).contains(&p) {
                    Some(f64::NAN)
                } else if p == 0. {
                    Some(if upper { f64::INFINITY } else { 0. })
                } else if p == 1. {
                    Some(if upper { 0. } else { f64::INFINITY })
                } else if a == 0. || a.is_infinite() {
                    Some(f64::NAN)
                } else {
                    None
                };
                if let Some(want) = want {
                    assert!(refdata::same(eval(name, a, p), want), "{name}({a},{p})");
                    #[cfg(feature = "xprec")]
                    assert!(
                        refdata::same(eval(name, xprec::Df64::new(a), xprec::Df64::new(p)), want),
                        "Df64 {name}({a},{p})"
                    );
                }
            }
        }
    }
}
#[test]
fn preserve_representable_tails() {
    assert_eq!(gammainc(1., 1e-310), 1e-310);
    let expected = (-720_f64).exp();
    assert!(expected > 0.);
    assert!((gammaincc(1., 720.) - expected).abs() <= 4. * f64::from_bits(1));
    #[cfg(feature = "xprec")]
    {
        use xprec::Df64;
        assert!(
            (gammaincc(Df64::new(1.), Df64::new(720.)).approx_f64() - expected).abs()
                <= 4. * f64::from_bits(1)
        );
        assert_eq!(
            gammainccinv(
                Df64::new(0.0000072700195232755505),
                Df64::new(0.031132221221923828)
            )
            .approx_f64(),
            0.
        );
    }
}
#[cfg(feature = "xprec")]
#[test]
fn inverse_keeps_low_words() {
    use xprec::Df64;
    let a = Df64::new_full(2., 1e-20);
    let p = Df64::new_full(0.5, 1e-20);
    for (name, upper) in [("gammaincinv", false), ("gammainccinv", true)] {
        let x = eval(name, a, p);
        let recovered = if upper {
            gammaincc(a, x)
        } else {
            gammainc(a, x)
        };
        assert!((recovered - p).abs().approx_f64() < 2e-29);
        assert!(
            (x - eval(name, Df64::new(2.), Df64::new(0.5)))
                .abs()
                .approx_f64()
                > 1e-22
        );
    }
}

#[cfg(feature = "xprec")]
#[test]
fn inverse_subnormal_probability_round_trip() {
    use xprec::Df64;
    // A normal root must retain double-double accuracy even if its probability
    // is subnormal. Compare through the exact a=2 defining formula in scaled units.
    let p = Df64::new(1e-310);
    let a = Df64::new(2.);
    let root = gammaincinv(a, p);
    let expected =
        (p * Df64::new(2_f64.powi(600)) * Df64::new(2.)).sqrt() * Df64::new(2_f64.powi(-300));
    assert!(
        ((root - expected) / expected).abs().approx_f64() < 2e-29,
        "{root:?} vs {expected:?}"
    );
}

#[test]
fn scipy_boundary_fixture() {
    let mut count = 0;
    for line in include_str!("data/incomplete_gamma_special_values.csv")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let fields: Vec<_> = line.split(',').collect();
        assert_eq!(fields.len(), 5);
        let a: f64 = fields[1].parse().unwrap();
        let x: f64 = fields[2].parse().unwrap();
        let want: f64 = fields[3].parse().unwrap();
        assert!(refdata::same(eval(fields[0], a, x), want), "{line}");
        #[cfg(feature = "xprec")]
        assert!(
            refdata::same(
                eval(fields[0], xprec::Df64::new(a), xprec::Df64::new(x)),
                want
            ),
            "Df64 {line}"
        );
        count += 1;
    }
    assert!(count > 100);
}
