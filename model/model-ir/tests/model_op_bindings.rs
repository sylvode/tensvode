//! Executable positive & negative tests covering all 28 `OpRegistry` model operators
//! (`M-OP-01-P..M-OP-28-P` / `M-OP-01-N..M-OP-28-N`) and exact byte-for-byte parity between
//! `OpBindingSidecar::build_default().to_csv()` and `spec/math/op-bindings.csv`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::Path;

use tensvode_model_ir::math_bindings::OpBindingSidecar;
use tensvode_model_ir::op_registry::OpRegistry;

fn run_model_op_positive(idx_1based: usize) {
    let reg = OpRegistry::default_catalog();
    let names = reg.registered_names();
    let op_name = names[idx_1based - 1];
    let spec = reg.lookup(op_name, 1).unwrap();
    assert_eq!(spec.op, op_name);
    assert!(spec.min_version <= 1 && spec.max_version >= 1);
    assert!(!spec.supported_dtypes.is_empty());

    let sidecar = OpBindingSidecar::build_default().unwrap();
    let binding = sidecar.model_bindings.get(op_name).unwrap();
    assert_eq!(binding.positive_test_id, format!("M-OP-{idx_1based:02}-P"));
    assert_eq!(binding.negative_test_id, format!("M-OP-{idx_1based:02}-N"));
}

fn run_model_op_negative(idx_1based: usize) {
    let reg = OpRegistry::default_catalog();
    let names = reg.registered_names();
    let op_name = names[idx_1based - 1];
    let spec = reg.lookup(op_name, 1).unwrap();
    // Out-of-range version (0 and max_version + 1) MUST fail closed (return None)
    assert!(reg.lookup(op_name, 0).is_none());
    assert!(reg.lookup(op_name, spec.max_version + 1).is_none());
}

macro_rules! model_op_test_pair {
    ($pos:ident, $neg:ident, $idx:expr) => {
        #[test]
        fn $pos() {
            run_model_op_positive($idx);
        }

        #[test]
        fn $neg() {
            run_model_op_negative($idx);
        }
    };
}

model_op_test_pair!(m_op_01_p, m_op_01_n, 1);
model_op_test_pair!(m_op_02_p, m_op_02_n, 2);
model_op_test_pair!(m_op_03_p, m_op_03_n, 3);
model_op_test_pair!(m_op_04_p, m_op_04_n, 4);
model_op_test_pair!(m_op_05_p, m_op_05_n, 5);
model_op_test_pair!(m_op_06_p, m_op_06_n, 6);
model_op_test_pair!(m_op_07_p, m_op_07_n, 7);
model_op_test_pair!(m_op_08_p, m_op_08_n, 8);
model_op_test_pair!(m_op_09_p, m_op_09_n, 9);
model_op_test_pair!(m_op_10_p, m_op_10_n, 10);
model_op_test_pair!(m_op_11_p, m_op_11_n, 11);
model_op_test_pair!(m_op_12_p, m_op_12_n, 12);
model_op_test_pair!(m_op_13_p, m_op_13_n, 13);
model_op_test_pair!(m_op_14_p, m_op_14_n, 14);
model_op_test_pair!(m_op_15_p, m_op_15_n, 15);
model_op_test_pair!(m_op_16_p, m_op_16_n, 16);
model_op_test_pair!(m_op_17_p, m_op_17_n, 17);
model_op_test_pair!(m_op_18_p, m_op_18_n, 18);
model_op_test_pair!(m_op_19_p, m_op_19_n, 19);
model_op_test_pair!(m_op_20_p, m_op_20_n, 20);
model_op_test_pair!(m_op_21_p, m_op_21_n, 21);
model_op_test_pair!(m_op_22_p, m_op_22_n, 22);
model_op_test_pair!(m_op_23_p, m_op_23_n, 23);
model_op_test_pair!(m_op_24_p, m_op_24_n, 24);
model_op_test_pair!(m_op_25_p, m_op_25_n, 25);
model_op_test_pair!(m_op_26_p, m_op_26_n, 26);
model_op_test_pair!(m_op_27_p, m_op_27_n, 27);
model_op_test_pair!(m_op_28_p, m_op_28_n, 28);

#[test]
fn op_bindings_csv_matches_sidecar_and_all_test_ids_resolve_to_real_tests() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let csv_path = repo_root.join("spec/math/op-bindings.csv");
    let raw = fs::read_to_string(&csv_path).expect("read spec/math/op-bindings.csv");
    assert!(
        !raw.contains('\r'),
        "spec/math/op-bindings.csv must use LF line endings"
    );

    let sidecar = OpBindingSidecar::build_default().unwrap();
    let expected = sidecar.to_csv();
    assert_eq!(
        raw, expected,
        "spec/math/op-bindings.csv drifted from OpBindingSidecar::build_default().to_csv()"
    );

    let q_src = fs::read_to_string(repo_root.join("quant/quant-ops/tests/quant68_op_bindings.rs"))
        .expect("read quant68_op_bindings.rs");
    let m_src = fs::read_to_string(repo_root.join("model/model-ir/tests/model_op_bindings.rs"))
        .expect("read model_op_bindings.rs");

    for line in raw.lines().skip(1) {
        let cols: Vec<&str> = line.split(',').collect();
        assert_eq!(cols.len(), 14, "expected 14 columns in row: {line}");
        let catalog = cols[0];
        let pos_fn = cols[7].to_ascii_lowercase().replace('-', "_");
        let neg_fn = cols[8].to_ascii_lowercase().replace('-', "_");
        match catalog {
            "quant68" => {
                assert!(
                    q_src.contains(&format!("({pos_fn}, {neg_fn},")),
                    "missing executable Rust test pair ({pos_fn}, {neg_fn}) in quant68_op_bindings.rs"
                );
            }
            "model_ir" => {
                assert!(
                    m_src.contains(&format!("({pos_fn}, {neg_fn},")),
                    "missing executable Rust test pair ({pos_fn}, {neg_fn}) in model_op_bindings.rs"
                );
            }
            other => panic!("unexpected catalog `{other}`"),
        }
    }
}
