//! Top-level unit test entry points (`tests::t_q23_pos`, `tests::t_q23_neg`,
//! `tests::t_q24_pos`, `tests::t_q24_neg`).

#[test]
fn t_q23_pos() {
    crate::ledger_test_suite::run_q23_pos();
}

#[test]
fn t_q23_neg() {
    crate::ledger_test_suite::run_q23_neg();
}

#[test]
fn t_q24_pos() {
    crate::solver_test_suite::run_q24_pos();
}

#[test]
fn t_q24_neg() {
    crate::solver_test_suite::run_q24_neg();
}
