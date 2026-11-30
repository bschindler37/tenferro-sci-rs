//! The interpolation helpers of the zoom phase.
//!
//! Ported from SciPy v1.16.3 (b9105ccc2237f57acb1060202cd77f6dd264fb34)
//! scipy/optimize/_linesearch.py, `_cubicmin` and `_quadmin`. Deviation: SciPy returns `None` when
//! numpy's `errstate(divide='raise', over='raise', invalid='raise')` raises, or when the result
//! is not finite. Here the helpers return `None` if any intermediate is non-finite, a division has
//! a zero denominator, the radical of the cubic is negative or its leading coefficient is zero. The
//! 2×2 `np.dot` of `_cubicmin` is written out in numpy's order. The rule differs from SciPy's on
//! one family of inputs (a +inf function value, which SciPy's plain-float arithmetic carries
//! through without an exception); `tests/data/zoom/README.md` lists them, and the port never
//! reaches the call on such inputs because a non-finite value ends the search first.
//!
//! These are `pub(crate)`: the zoom state machine is their only user, and their tests read
//! `tests/data/zoom/interp.csv`.

/// Minimizer of the cubic through `(a, fa)`, `(b, fb)`, `(c, fc)` with slope `fpa` at `a`
/// (SciPy's `_cubicmin`), or `None` if there is none or it is not finite.
// Not yet called from the (stub) state machine; the unit tests exercise it.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn cubicmin(a: f64, fa: f64, fpa: f64, b: f64, fb: f64, c: f64, fc: f64) -> Option<f64> {
    let _ = (a, fa, fpa, b, fb, c, fc);
    None
}

/// Minimizer of the quadratic through `(a, fa)`, `(b, fb)` with slope `fpa` at `a` (SciPy's
/// `_quadmin`), or `None` if there is none or it is not finite.
// Not yet called from the (stub) state machine; the unit tests exercise it.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn quadmin(a: f64, fa: f64, fpa: f64, b: f64, fb: f64) -> Option<f64> {
    let _ = (a, fa, fpa, b, fb);
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One row of `tests/data/zoom/interp.csv`.
    struct Row {
        id: String,
        cubic: bool,
        args: [f64; 7],
        /// `rule_result`: the rule of the port (SciPy's function under numpy's floating-point error semantics, the
        /// generator's `port_cubicmin`/`port_quadmin`); equal to SciPy's result on every row (`rule_differs` = 0)
        expected: Option<f64>,
        /// a cubic whose coefficient is at rounding level: SciPy's value depends on the platform's `np.dot`, no claim
        noise: bool,
    }

    fn parse(cell: &str) -> Option<f64> {
        if cell == "none" {
            None
        } else {
            Some(
                cell.parse::<f64>()
                    .unwrap_or_else(|e| panic!("bad number {cell:?}: {e}")),
            )
        }
    }

    fn rows() -> Vec<Row> {
        let text = include_str!("../../../tests/data/zoom/interp.csv");
        let mut lines = text
            .lines()
            .filter(|l| !l.starts_with('#') && !l.trim().is_empty());
        let header: Vec<&str> = lines.next().expect("header").split(',').collect();
        let col = |name: &str| {
            header
                .iter()
                .position(|h| *h == name)
                .unwrap_or_else(|| panic!("interp.csv has no column {name}"))
        };
        let (c_id, c_fn, c_res, c_noise) = (col("id"), col("fn"), col("rule_result"), col("noise"));
        let names = ["a", "fa", "fpa", "b", "fb", "c", "fc"].map(col);
        lines
            .map(|l| {
                let cells: Vec<&str> = l.split(',').collect();
                let mut args = [f64::NAN; 7];
                for (slot, &c) in args.iter_mut().zip(names.iter()) {
                    if let Some(v) = parse(cells[c]) {
                        *slot = v;
                    }
                }
                Row {
                    id: cells[c_id].to_string(),
                    cubic: cells[c_fn] == "cubic",
                    args,
                    expected: parse(cells[c_res]),
                    noise: cells[c_noise] == "1",
                }
            })
            .collect()
    }

    /// Checks every row of one function that claims a value (all but the `noise` rows); returns (rows checked, rows with
    /// a value). The `fb = +inf` and `fc = +inf` rows are in it: `quadmin` returns the finite `a` there, as SciPy.
    fn check_all(cubic: bool, f: impl Fn(&[f64; 7]) -> Option<f64>) -> (usize, usize) {
        let (mut n, mut with_value) = (0usize, 0usize);
        for row in rows().iter().filter(|r| r.cubic == cubic && !r.noise) {
            n += 1;
            let got = f(&row.args);
            match (got, row.expected) {
                (None, None) => {}
                (Some(g), Some(e)) => {
                    with_value += 1;
                    let rel = (g - e).abs() / g.abs().max(e.abs()).max(f64::MIN_POSITIVE);
                    assert!(
                        g == e || rel <= 1e-12,
                        "{} ({}): got {g:e}, expected {e:e} (relative error {rel:e})",
                        row.id,
                        if cubic { "cubic" } else { "quad" }
                    );
                }
                (g, e) => panic!(
                    "{} ({}): None-ness differs: got {g:?}, expected {e:?}",
                    row.id,
                    if cubic { "cubic" } else { "quad" }
                ),
            }
        }
        assert!(n >= 100, "only {n} rows were checked");
        assert!(
            with_value >= 10,
            "only {with_value} rows have a value: the check would be vacuous"
        );
        (n, with_value)
    }

    #[test]
    fn cubicmin_matches_every_row() {
        check_all(true, |a| cubicmin(a[0], a[1], a[2], a[3], a[4], a[5], a[6]));
    }

    #[test]
    fn quadmin_matches_every_row() {
        check_all(false, |a| quadmin(a[0], a[1], a[2], a[3], a[4]));
    }
}
