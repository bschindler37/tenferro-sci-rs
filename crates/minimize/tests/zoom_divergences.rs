//! The runs where the port stops and SciPy does not (the non-finite rule of #38).
//!
//! Validates: for each row of `divergences.csv` the port ends with `NonFiniteValue` at the first
//! non-finite request, with `best` equal to the last finite best, while SciPy (which does not inspect
//! values) carries on; SciPy's outcome is recorded next to it. The recorded requests before the first
//! non-finite value are replayed (kind and step within `STEP_TOL`), then the non-finite value is fed.
//!
//! Rows: a +inf phi (SciPy treats it as "Armijo fails" and succeeds or zooms), a NaN phi (SciPy
//! asks for phi' and returns a NaN-valued step after the bracketing loop), at the first request and
//! after finite trials, and the frozen BFGS fallback inputs of `inf_region` and `nan_region`.

mod zoom_common;

use minimize::linesearch::zoom::{Reason, Step, Zoom};
use zoom_common::*;

struct Outcome {
    /// Requests answered before the non-finite one.
    finite_prefix: usize,
    best_before: minimize::linesearch::Point,
    done: minimize::linesearch::zoom::Termination,
    best_after_state: minimize::linesearch::Point,
    /// The best point the algorithm should have: the last trial whose phi' was requested and did
    /// not end the bracketing phase (or the origin).
    expected_best_alpha: f64,
}

fn run_until_nonfinite(case: &Case) -> Outcome {
    let cfg = case.config();
    let (mut zoom, mut step) = Zoom::start(&cfg, case.phi0, case.dphi0, case.alpha1)
        .unwrap_or_else(|e| panic!("{}: start refused: {e:?}", case.id));
    let mut expected_best_alpha = 0.0;
    for (k, rec) in case.core_reqs().enumerate() {
        let (kind, asked) = match step {
            Step::Phi { alpha } => ('f', alpha),
            Step::Dphi { alpha } => ('g', alpha),
            Step::ExtraCondition { point } => ('x', point.alpha),
            Step::Done(t) => panic!(
                "{}: finished ({:?}) after {k} requests, before the first non-finite value",
                case.id, t.reason
            ),
        };
        assert_eq!(kind, rec.kind, "{}: request {k}: kind", case.id);
        assert!(
            rel_err(asked, rec.alpha) <= STEP_TOL,
            "{}: request {k}: step {asked:e} vs SciPy {:e}",
            case.id,
            rec.alpha
        );
        if rec.kind != 'x' && !rec.value.is_finite() {
            assert!(
                matches!(kind, 'f' | 'g'),
                "{}: a non-finite verdict",
                case.id
            );
            let best_before = zoom.best();
            let next = if kind == 'f' {
                zoom.tell_phi(&cfg, rec.value)
            } else {
                zoom.tell_dphi(&cfg, rec.value)
            };
            let Step::Done(done) = next else {
                panic!(
                    "{}: a non-finite value did not end the search: {next:?}",
                    case.id
                )
            };
            return Outcome {
                finite_prefix: k,
                best_before,
                done,
                best_after_state: zoom.best(),
                expected_best_alpha,
            };
        }
        let next = match kind {
            'f' => zoom.tell_phi(&cfg, rec.value),
            'g' => zoom.tell_dphi(&cfg, rec.value),
            _ => zoom.tell_extra(&cfg, rec.value == 1.0),
        };
        if kind == 'g' && rec.phase == 'b' {
            // a bracketing trial with phi' requested and not (yet) ending the phase becomes `best`
            expected_best_alpha = rec.alpha;
        }
        step = next;
    }
    panic!("{}: no non-finite value in the recorded requests", case.id);
}

#[test]
fn nonfinite_values_stop_the_search_at_the_first_nonfinite_request() {
    let rows = load_divergences();
    assert!(!rows.is_empty(), "divergences.csv is empty");
    let cases = load_cases();
    let (mut checked, mut with_prefix) = (0, 0);
    for row in &rows {
        let case = cases
            .iter()
            .find(|c| c.id == row.id)
            .unwrap_or_else(|| panic!("{}: not in cases.csv", row.id));
        assert_eq!(case.parity, "divergence", "{}: parity", row.id);
        assert_eq!(
            row.rust_reason, "NonFiniteValue",
            "{}: stated reason",
            row.id
        );
        assert!(
            !row.scipy_outcome.is_empty() && !row.why.is_empty(),
            "{}: documented",
            row.id
        );
        let out = run_until_nonfinite(case);
        assert_eq!(
            out.done.reason,
            Reason::NonFiniteValue,
            "{}: reason",
            row.id
        );
        // the offending trial
        let bad = case
            .core_reqs()
            .find(|r| r.kind != 'x' && !r.value.is_finite())
            .expect("a non-finite request");
        assert!(
            rel_err(out.done.alpha, bad.alpha) <= STEP_TOL,
            "{}: alpha",
            row.id
        );
        // best is the last finite best: untouched by the offending tell, and the one the bracketing phase holds
        assert_eq!(
            out.best_before, out.done.best,
            "{}: best in the termination",
            row.id
        );
        assert_eq!(
            out.best_before, out.best_after_state,
            "{}: best after the tell",
            row.id
        );
        assert!(
            out.done.best.phi.is_finite() && out.done.best.dphi.is_finite(),
            "{}: best is finite",
            row.id
        );
        assert!(
            out.done.best.phi <= case.phi0 + case.c1 * out.done.best.alpha * case.dphi0
                && out.done.best.phi <= case.phi0,
            "{}: best violates the sufficient decrease invariant",
            row.id
        );
        assert!(
            rel_err(out.done.best.alpha, out.expected_best_alpha) <= STEP_TOL,
            "{}: best step {:e}, the last accepted bracketing trial is {:e}",
            row.id,
            out.done.best.alpha,
            out.expected_best_alpha
        );
        if out.finite_prefix > 0 {
            with_prefix += 1;
        }
        checked += 1;
    }
    assert_eq!(checked, rows.len(), "rows checked");
    let want_prefix = rows
        .iter()
        .filter(|r| {
            cases
                .iter()
                .find(|c| c.id == r.id)
                .map(|c| {
                    c.core_reqs()
                        .take_while(|q| q.kind == 'x' || q.value.is_finite())
                        .count()
                        > 0
                })
                .unwrap_or(false)
        })
        .count();
    assert!(
        with_prefix >= 1 && with_prefix == want_prefix,
        "runs with finite trials before the first non-finite value: {with_prefix}, data {want_prefix}: \
         `best` after finite trials would not be tested"
    );
}
