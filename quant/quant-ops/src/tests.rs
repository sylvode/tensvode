//! Canonical unit test entry points (`tests::t_q08_pos/neg` through `tests::t_q70_pos/neg`).

use crate::test_cases_core::*;
use crate::test_cases_ds::*;

#[test]
fn t_q08_pos() {
    run_q08_pos();
}

#[test]
fn t_q08_neg() {
    run_q08_neg();
}

#[test]
fn t_q14_pos() {
    run_q14_pos();
}

#[test]
fn t_q14_neg() {
    run_q14_neg();
}

#[test]
fn t_q15_pos() {
    run_q15_pos();
}

#[test]
fn t_q15_neg() {
    run_q15_neg();
}

#[test]
fn t_q16_pos() {
    run_q16_pos();
}

#[test]
fn t_q16_neg() {
    run_q16_neg();
}

#[test]
fn t_q17_alias_pos() {
    run_q17_alias_pos();
}

#[test]
fn t_q17_alias_neg() {
    run_q17_alias_neg();
}

#[test]
fn t_q35_gather_pos() {
    run_q35_gather_pos();
}

#[test]
fn t_q35_gather_neg() {
    run_q35_gather_neg();
}

#[test]
fn t_q36_kv_pos() {
    run_q36_kv_pos();
}

#[test]
fn t_q36_kv_neg() {
    run_q36_kv_neg();
}

#[test]
fn t_q50_rebind_pos() {
    run_q50_rebind_pos();
}

#[test]
fn t_q50_rebind_neg() {
    run_q50_rebind_neg();
}

#[test]
fn t_q55_pos() {
    run_q55_pos();
}

#[test]
fn t_q55_neg() {
    run_q55_neg();
}

#[test]
fn t_q62_pos() {
    run_q62_pos();
}

#[test]
fn t_q62_neg() {
    run_q62_neg();
}

#[test]
fn t_q68_pos() {
    run_q68_pos();
}

#[test]
fn t_q68_neg() {
    run_q68_neg();
}

#[test]
fn t_q69_hc_pos() {
    run_q69_hc_pos();
}

#[test]
fn t_q69_hc_neg() {
    run_q69_hc_neg();
}

#[test]
fn t_q70_pos() {
    run_q70_pos();
}

#[test]
fn t_q70_neg() {
    run_q70_neg();
}
