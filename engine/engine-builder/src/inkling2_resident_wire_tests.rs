#![allow(clippy::unwrap_used)]

use super::{AdaptiveSpecGuard, SessionLeaseGate};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;

#[test]
fn adaptive_guard_disables_when_spec_slower_than_ar() {
    let mut g = AdaptiveSpecGuard::new(false);
    // Simulate M2 Max: M=1 verify = 24.5 ms (~22.54 ms AR baseline),
    // M=4 verify = 50 ms with 1.5 avg emitted tokens (~33.3 ms/tok > 22.54 * 1.03).
    g.record_m1_verify_ms(24.5);
    assert!(!g.record_spec_step(55.0, 1)); // warmup step ignored
    assert!(!g.is_disabled());
    assert!(!g.record_spec_step(50.0, 2));
    assert!(!g.record_spec_step(50.0, 1));
    assert!(!g.record_spec_step(50.0, 2));
    assert!(g.record_spec_step(50.0, 1));
    assert!(g.is_disabled());
    g.reset();
    assert!(!g.is_disabled());
}

#[test]
fn adaptive_guard_stays_enabled_when_spec_faster_and_respects_force() {
    let mut fast = AdaptiveSpecGuard::new(false);
    fast.record_m1_verify_ms(24.5);
    fast.record_spec_step(60.0, 1); // warmup ignored
    for _ in 0..8 {
        assert!(!fast.record_spec_step(50.0, 3)); // 16.7 ms/tok < 22.5 ms/tok
    }
    assert!(!fast.is_disabled());

    let mut forced = AdaptiveSpecGuard::new(true);
    forced.record_m1_verify_ms(10.0);
    for _ in 0..8 {
        assert!(!forced.record_spec_step(80.0, 1));
    }
    assert!(!forced.is_disabled());
}

#[test]
fn t01_t02_session_lease_serializes_interleaved_requests_and_rejects_stale_epochs() {
    struct MockDeviceState {
        owner: u32,
        kv: Vec<u32>,
    }
    let gate = Arc::new(SessionLeaseGate::new());
    let dev = Arc::new(Mutex::new(MockDeviceState {
        owner: 0,
        kv: Vec::new(),
    }));
    let start_barrier = Arc::new(Barrier::new(2));

    let run_req = |gate: Arc<SessionLeaseGate>,
                   dev: Arc<Mutex<MockDeviceState>>,
                   barrier: Arc<Barrier>,
                   req_id: u32,
                   prompt: Vec<u32>| {
        thread::spawn(move || {
            barrier.wait();
            let lease = gate.acquire().unwrap();
            let my_epoch = lease.epoch();
            // Separate inner lock calls simulating reset -> prefill -> step1 -> decode
            {
                let mut st = dev.lock().unwrap();
                st.owner = req_id;
                st.kv.clear();
            }
            thread::yield_now();
            {
                let mut st = dev.lock().unwrap();
                assert_eq!(st.owner, req_id, "session state clobbered before prefill");
                st.kv.extend_from_slice(&prompt);
            }
            thread::yield_now();
            let mut emitted = Vec::new();
            for step in 0..4_u32 {
                let mut st = dev.lock().unwrap();
                assert_eq!(st.owner, req_id, "session state clobbered during decode");
                let tok = st.kv.iter().copied().sum::<u32>() + step;
                st.kv.push(tok);
                emitted.push(tok);
            }
            assert!(gate.accepts_epoch(my_epoch));
            (my_epoch, emitted)
        })
    };

    let p_a = vec![10, 20, 30];
    let p_b = vec![100, 200, 300];
    let h_a = run_req(
        Arc::clone(&gate),
        Arc::clone(&dev),
        Arc::clone(&start_barrier),
        1,
        p_a,
    );
    let h_b = run_req(
        Arc::clone(&gate),
        Arc::clone(&dev),
        Arc::clone(&start_barrier),
        2,
        p_b,
    );
    let (ep_a, out_a) = h_a.join().unwrap();
    let (ep_b, out_b) = h_b.join().unwrap();

    assert_ne!(ep_a, ep_b);
    // Deterministic serial baselines:
    assert_eq!(out_a, vec![60, 121, 243, 487]);
    assert_eq!(out_b, vec![600, 1201, 2403, 4807]);

    // T02: Stale delayed completion from cancelled epoch A must be rejected after slot reuse B.
    let cleaned_once = AtomicUsize::new(0);
    let stale_epoch = {
        let lease_a = gate.acquire().unwrap();
        let ep = lease_a.epoch();
        // Simulate cancel & single cleanup of A before releasing lease
        cleaned_once.fetch_add(1, Ordering::SeqCst);
        ep
    };
    let lease_b = gate.acquire().unwrap();
    assert!(lease_b.epoch() > stale_epoch);
    assert!(!gate.accepts_epoch(stale_epoch));
    assert!(gate.accepts_epoch(lease_b.epoch()));
    assert_eq!(cleaned_once.load(Ordering::SeqCst), 1);
}
