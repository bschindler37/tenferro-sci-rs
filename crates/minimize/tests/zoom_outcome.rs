//! Outcome-level agreement with SciPy: the reason and the returned step, nothing about the path.
//!
//! Validates: for every run whose request sequence is claimed (`parity = exact`) or only its outcome
//! (`parity = outcome`, a run whose requests are platform dependent, see `tests/data/zoom/README.md`),
//! the final reason and the returned step. For an `outcome` run this is the whole claim; the exact
//! runs are checked here too, so that this test cannot pass on an empty class: the data has no
//! `outcome` run at the time of writing, and a test over zero runs would pass on a search that
//! requests nothing.
//!
//! The recorded phi and phi' values are fed in order; for an `outcome` run the request sequence is
//! not compared (its recorded values may belong to a different path on this platform), so such a run
//! is fed by kind: the next recorded value of the kind the port asks for.

mod zoom_common;

use minimize::linesearch::zoom::{Reason, Step, Zoom};
use zoom_common::*;

/// Feed the recorded values by kind (no check of the order or of the requested steps).
fn run_by_kind(case: &Case) -> (Reason, Option<f64>, usize) {
    let cfg = case.config();
    let (mut zoom, mut step) = Zoom::start(&cfg, case.phi0, case.dphi0, case.alpha1)
        .unwrap_or_else(|e| panic!("{}: start refused: {e:?}", case.id));
    let (mut fs, mut gs, mut xs) = (
        case.core_reqs().filter(|r| r.kind == 'f'),
        case.core_reqs().filter(|r| r.kind == 'g'),
        case.core_reqs().filter(|r| r.kind == 'x'),
    );
    let mut requests = 0;
    loop {
        let next = match step {
            Step::Phi { .. } => {
                let r = fs
                    .next()
                    .unwrap_or_else(|| panic!("{}: out of phi values", case.id));
                zoom.tell_phi(&cfg, r.value)
            }
            Step::Dphi { .. } => {
                let r = gs
                    .next()
                    .unwrap_or_else(|| panic!("{}: out of phi' values", case.id));
                zoom.tell_dphi(&cfg, r.value)
            }
            Step::ExtraCondition { .. } => {
                let r = xs
                    .next()
                    .unwrap_or_else(|| panic!("{}: out of verdicts", case.id));
                zoom.tell_extra(&cfg, r.value == 1.0)
            }
            Step::Done(t) => return (t.reason, Some(t.alpha), requests),
        };
        requests += 1;
        step = next;
    }
}

#[test]
fn outcome_agrees_with_scipy() {
    let cases: Vec<Case> = load_cases()
        .into_iter()
        .filter(|c| c.parity == "exact" || c.parity == "outcome")
        .collect();
    let want_requests: usize = cases.iter().map(|c| c.core_reqs().count()).sum();
    assert!(!cases.is_empty() && want_requests > 0, "no runs to check");
    let (mut checked, mut requests) = (0, 0);
    for case in &cases {
        let (reason, alpha, n) = run_by_kind(case);
        assert!(n > 0, "{}: the search requested nothing", case.id);
        requests += n;
        assert_eq!(reason, reason_of(&case.reason), "{}: reason", case.id);
        if let Some(a) = case.scipy.alpha {
            let got = alpha.unwrap_or_else(|| panic!("{}: no step", case.id));
            assert!(
                rel_err(got, a) <= STEP_TOL,
                "{}: returned step {got:e} vs SciPy {a:e} (relative {:e})",
                case.id,
                rel_err(got, a)
            );
        } else {
            assert!(
                !reason_of(&case.reason).returns_step(),
                "{}: SciPy returns None but the reason returns a step",
                case.id
            );
        }
        checked += 1;
    }
    assert_eq!(
        (checked, requests),
        (cases.len(), want_requests),
        "runs and requests checked vs the data"
    );
}
