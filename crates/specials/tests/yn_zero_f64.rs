//! f64 `Y_3` at the nearest binary64 value to its first zero, from Arb.

#[test]
fn yn3_keeps_the_sign_at_its_first_zero() {
    let x = f64::from_bits(0x4020_31f2_911a_2cd3);
    let reference = f64::from_bits(0xbc76_feb2_d490_4324);
    let amplitude = f64::from_bits(0x3fd2_9486_e29b_869f);
    let got = specials::yn(3, x);
    let amplitude_ulp = f64::from_bits(amplitude.to_bits() + 1) - amplitude;
    let error = (got - reference).abs() / amplitude_ulp;
    assert!(
        got != 0.0 && got.is_sign_negative(),
        "yn(3, {x:?}) = {got:?}"
    );
    assert!(
        error <= 2.0,
        "yn(3, {x:?}) = {got:?}, {error:.3} amplitude-ULP from {reference:?}"
    );
}
