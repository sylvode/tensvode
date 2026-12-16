//! Top-level unit test entry points (`tests::t_q40_pos/neg`, `tests::t_q45_pos/neg`,
//! `tests::t_q58_pos/neg`, `tests::t_q64_pos/neg`, `tests::t_q79_pos/neg`, `tests::t_q80_pos/neg`).

#[test]
fn t_q40_pos() {
    crate::bench_test_suite::run_q40_pos();
}

#[test]
fn t_q40_neg() {
    crate::bench_test_suite::run_q40_neg();
}

#[test]
fn t_q45_pos() {
    crate::bench_test_suite::run_q45_pos();
}

#[test]
fn t_q45_neg() {
    crate::bench_test_suite::run_q45_neg();
}

#[test]
fn t_q58_pos() {
    crate::bench_test_suite::run_q58_pos();
}

#[test]
fn t_q58_neg() {
    crate::bench_test_suite::run_q58_neg();
}

#[test]
fn t_q64_pos() {
    crate::audit_test_suite::run_q64_pos();
}

#[test]
fn t_q64_neg() {
    crate::audit_test_suite::run_q64_neg();
}

#[test]
fn t_q79_pos() {
    crate::ds41_test_suite::run_q79_pos();
}

#[test]
fn t_q79_neg() {
    crate::ds41_test_suite::run_q79_neg();
}

#[test]
fn t_q80_pos() {
    crate::audit_test_suite::run_q80_pos();
}

#[test]
fn t_q80_neg() {
    crate::audit_test_suite::run_q80_neg();
}
