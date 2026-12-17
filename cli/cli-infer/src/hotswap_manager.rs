//! Post-Training v2.1 PT-06 / R03: In-process atomic snapshot hot-swap manager (`stage`,
//! `activate`, `rollback`, `status`) with versioned cache isolation domain binding.
//!
//! Uses a short `RwLock` solely to clone an `Arc<ServedSnapshot<T>>` at request start (never
//! misdescribed as lock-free per Spec §4.4 #3). In-flight requests retain their snapshot `Arc`
//! through their final streaming token while new requests observe the newly activated snapshot.

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use tensvode_core_error::{CoreError, CoreResult};

fn sha256_hex_64(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0_u32; 64];
        for (i, b) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(add);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(out, "{word:08x}");
    }
    out
}

/// Complete serving execution identity bound to every KV / prefix / draft cache entry
/// (`TV-10`, Spec §4.4 #4): binds base, adapter stack, tokenizer, chat template, quant layout,
/// loop config, and tenant/isolation domain into a single shared cache isolation digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotExecutionIdentity {
    pub base_sha256: String,
    pub adapter_stack: Vec<String>,
    pub tokenizer_sha256: String,
    pub quant_layout: String,
    pub template_sha256: String,
    pub loop_config: String,
    pub isolation_domain: String,
}

impl SnapshotExecutionIdentity {
    #[must_use]
    pub fn identity_digest(&self) -> String {
        let joined = format!(
            "base={}|adp={:?}|tok={}|quant={}|tmpl={}|loop={}|dom={}",
            self.base_sha256,
            self.adapter_stack,
            self.tokenizer_sha256,
            self.quant_layout,
            self.template_sha256,
            self.loop_config,
            self.isolation_domain
        );
        sha256_hex_64(joined.as_bytes())
    }
}

/// TV-19: Explicit snapshot retention & memory budget guarding hot-swap history growth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HotSwapMemoryBudget {
    pub max_snapshots: usize,
    pub max_history_bytes: usize,
    pub max_idempotency_keys: usize,
}

impl Default for HotSwapMemoryBudget {
    fn default() -> Self {
        Self {
            max_snapshots: 4,
            max_history_bytes: 8 * 1024 * 1024 * 1024, // 8 GiB default cap
            max_idempotency_keys: 256,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ServedSnapshot<T> {
    pub snapshot_id: String,
    pub artifact_id: String,
    pub generation: u64,
    pub identity: SnapshotExecutionIdentity,
    pub identity_digest: String,
    pub payload: T,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotSwapStatus {
    pub active_snapshot_id: String,
    pub active_artifact_id: String,
    pub active_generation: u64,
    pub active_identity_digest: String,
    pub staged_snapshot_id: Option<String>,
    pub history_len: usize,
}

struct ManagerInner<T> {
    active: Arc<ServedSnapshot<T>>,
    previous_snapshot_id: Option<String>,
    base_snapshot_id: String,
    staged: Option<Arc<ServedSnapshot<T>>>,
    history: BTreeMap<String, Arc<ServedSnapshot<T>>>,
    history_bytes: BTreeMap<String, usize>,
    history_order: Vec<String>,
    applied_idempotency_keys: BTreeMap<String, String>,
    idempotency_order: Vec<String>,
    budget: HotSwapMemoryBudget,
    next_generation: u64,
}

/// Manages `Base -> A -> bad(rejected) -> B -> Base` hot-swap & rollback transitions in one process.
pub struct HotSwapSnapshotManager<T> {
    inner: RwLock<ManagerInner<T>>,
}

impl<T: Clone> HotSwapSnapshotManager<T> {
    #[must_use]
    pub fn new_base(
        snapshot_id: &str,
        artifact_id: &str,
        identity: SnapshotExecutionIdentity,
        payload: T,
    ) -> Self {
        let identity_digest = identity.identity_digest();
        let base = Arc::new(ServedSnapshot {
            snapshot_id: snapshot_id.to_string(),
            artifact_id: artifact_id.to_string(),
            generation: 1,
            identity,
            identity_digest,
            payload,
        });
        let mut history = BTreeMap::new();
        history.insert(base.snapshot_id.clone(), Arc::clone(&base));
        let mut history_bytes = BTreeMap::new();
        history_bytes.insert(base.snapshot_id.clone(), 0);
        let history_order = vec![base.snapshot_id.clone()];
        let base_snapshot_id = base.snapshot_id.clone();
        Self {
            inner: RwLock::new(ManagerInner {
                active: base,
                previous_snapshot_id: None,
                base_snapshot_id,
                staged: None,
                history,
                history_bytes,
                history_order,
                applied_idempotency_keys: BTreeMap::new(),
                idempotency_order: Vec::new(),
                budget: HotSwapMemoryBudget::default(),
                next_generation: 2,
            }),
        }
    }

    /// Configures TV-19 snapshot retention & memory budget bounds.
    pub fn set_memory_budget(&self, budget: HotSwapMemoryBudget) -> CoreResult<()> {
        if budget.max_snapshots < 2 || budget.max_idempotency_keys == 0 {
            return Err(CoreError::Config(
                "HotSwapMemoryBudget requires max_snapshots >= 2 and max_idempotency_keys >= 1",
            ));
        }
        let mut guard = self
            .inner
            .write()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapSnapshotManager write lock poisoned"))?;
        guard.budget = budget;
        Ok(())
    }

    /// Returns total estimated retained bytes across history snapshots (`TV-19`).
    pub fn retained_history_bytes(&self) -> usize {
        self.inner
            .read()
            .map(|g| g.history_bytes.values().copied().sum())
            .unwrap_or(0)
    }

    /// Inspects a staged or historical snapshot payload by ID (`TV-08`).
    pub fn inspect_snapshot(&self, snapshot_id: &str) -> Option<T> {
        let guard = self.inner.read().ok()?;
        if let Some(st) = &guard.staged {
            if st.snapshot_id == snapshot_id {
                return Some(st.payload.clone());
            }
        }
        guard.history.get(snapshot_id).map(|s| s.payload.clone())
    }

    /// Acquires a read-only `Arc` handle to the current snapshot for the full lifetime of a request.
    pub fn acquire_request_snapshot(&self) -> CoreResult<Arc<ServedSnapshot<T>>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapSnapshotManager read lock poisoned"))?;
        Ok(Arc::clone(&guard.active))
    }

    /// Validates whether a cache entry belongs to the exact active snapshot generation & identity.
    pub fn is_cache_handle_valid(
        &self,
        generation: u64,
        identity_digest: &str,
    ) -> CoreResult<bool> {
        let snap = self.acquire_request_snapshot()?;
        Ok(snap.generation == generation && snap.identity_digest == identity_digest)
    }

    /// Stages a candidate snapshot AFTER running `verify_fn` out-of-band.
    /// If `verify_fn` fails or `expected_current_snapshot` does not match, active traffic is untouched.
    pub fn stage<F>(
        &self,
        snapshot_id: &str,
        artifact_id: &str,
        expected_current_snapshot: &str,
        idempotency_key: &str,
        identity: SnapshotExecutionIdentity,
        verify_fn: F,
    ) -> CoreResult<u64>
    where
        F: FnOnce() -> CoreResult<T>,
    {
        if idempotency_key.trim().is_empty() || snapshot_id.trim().is_empty() {
            return Err(CoreError::Config(
                "hot-swap stage requires non-empty snapshot_id and idempotency_key",
            ));
        }
        {
            let guard = self.inner.read().map_err(|_| {
                CoreError::HandlePoisoned("HotSwapSnapshotManager read lock poisoned")
            })?;
            if let Some(prev_id) = guard.applied_idempotency_keys.get(idempotency_key) {
                if prev_id == snapshot_id {
                    return Ok(guard.active.generation);
                }
                return Err(CoreError::ArtifactVerify(
                    "idempotency_key reused for a different snapshot_id",
                ));
            }
            if guard.active.snapshot_id != expected_current_snapshot {
                return Err(CoreError::ArtifactVerify(
                    "stale expected_current_snapshot rejected before staging",
                ));
            }
            if guard.active.identity.base_sha256 != identity.base_sha256 {
                return Err(CoreError::ArtifactVerify(
                    "hot-swap candidate base_sha256 does not match immutable active base model",
                ));
            }
        }

        // Run candidate verification/loading OUTSIDE the write lock so data-plane requests never stall.
        let payload = verify_fn()?;
        let identity_digest = identity.identity_digest();

        let mut guard = self
            .inner
            .write()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapSnapshotManager write lock poisoned"))?;
        if guard.active.snapshot_id != expected_current_snapshot {
            return Err(CoreError::ArtifactVerify(
                "concurrent snapshot change detected during stage commit",
            ));
        }
        let generation = guard.next_generation;
        guard.next_generation += 1;
        let staged = Arc::new(ServedSnapshot {
            snapshot_id: snapshot_id.to_string(),
            artifact_id: artifact_id.to_string(),
            generation,
            identity,
            identity_digest,
            payload,
        });
        // TV-10: Refuse staging a candidate with an incompatible tokenizer when base specifies one.
        if !guard.active.identity.tokenizer_sha256.is_empty()
            && !staged.identity.tokenizer_sha256.is_empty()
            && guard.active.identity.tokenizer_sha256 != staged.identity.tokenizer_sha256
        {
            return Err(CoreError::ArtifactVerify(
                "staged candidate tokenizer_sha256 is incompatible with active base model",
            ));
        }
        guard.staged = Some(staged);
        guard
            .applied_idempotency_keys
            .insert(idempotency_key.to_string(), snapshot_id.to_string());
        guard.idempotency_order.push(idempotency_key.to_string());
        while guard.idempotency_order.len() > guard.budget.max_idempotency_keys {
            let oldest = guard.idempotency_order.remove(0);
            guard.applied_idempotency_keys.remove(&oldest);
        }
        Ok(generation)
    }

    /// TV-19: Stages a candidate snapshot with explicit estimated byte footprint, enforcing
    /// peak memory budget BEFORE constructing the candidate payload.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_with_bytes<F>(
        &self,
        snapshot_id: &str,
        artifact_id: &str,
        expected_current_snapshot: &str,
        idempotency_key: &str,
        identity: SnapshotExecutionIdentity,
        estimated_bytes: usize,
        verify_and_build: F,
    ) -> CoreResult<u64>
    where
        F: FnOnce() -> CoreResult<T>,
    {
        {
            let guard = self.inner.read().map_err(|_| {
                CoreError::HandlePoisoned("HotSwapSnapshotManager read lock poisoned")
            })?;
            if estimated_bytes > guard.budget.max_history_bytes {
                return Err(CoreError::Config(
                    "staged candidate exceeds HotSwapMemoryBudget max_history_bytes; preserving active service",
                ));
            }
        }
        let gen_id = self.stage(
            snapshot_id,
            artifact_id,
            expected_current_snapshot,
            idempotency_key,
            identity,
            verify_and_build,
        )?;
        let mut guard = self
            .inner
            .write()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapSnapshotManager write lock poisoned"))?;
        guard
            .history_bytes
            .insert(snapshot_id.to_string(), estimated_bytes);
        Ok(gen_id)
    }

    /// Atomically activates the currently staged snapshot and evicts expired history snapshots
    /// according to `HotSwapMemoryBudget` while ALWAYS retaining active, previous rollbackable,
    /// and base-g0 snapshots (`TV-19`).
    pub fn activate(&self, snapshot_id: &str, expected_current_snapshot: &str) -> CoreResult<u64> {
        let mut guard = self
            .inner
            .write()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapSnapshotManager write lock poisoned"))?;
        if guard.active.snapshot_id != expected_current_snapshot {
            return Err(CoreError::ArtifactVerify(
                "expected_current_snapshot mismatch on activate",
            ));
        }
        let staged = guard
            .staged
            .take()
            .ok_or(CoreError::Config("no staged snapshot ready to activate"))?;
        if staged.snapshot_id != snapshot_id {
            guard.staged = Some(staged);
            return Err(CoreError::ArtifactVerify(
                "staged snapshot_id does not match requested activate target",
            ));
        }
        let generation = staged.generation;
        let prev_id = guard.active.snapshot_id.clone();
        guard.previous_snapshot_id = Some(prev_id);
        let sid = staged.snapshot_id.clone();
        guard.history.insert(sid.clone(), Arc::clone(&staged));
        guard.history_bytes.entry(sid.clone()).or_insert(0);
        guard.history_order.retain(|x| x != &sid);
        guard.history_order.push(sid);
        guard.active = staged;

        // TV-19 eviction: keep active, previous rollbackable, and base_snapshot_id; evict oldest excess.
        let mut i = 0_usize;
        while i < guard.history_order.len() {
            let total_bytes: usize = guard.history_bytes.values().copied().sum();
            let over_count = guard.history.len() > guard.budget.max_snapshots;
            let over_bytes = total_bytes > guard.budget.max_history_bytes;
            if !over_count && !over_bytes {
                break;
            }
            let cand = guard.history_order[i].clone();
            let pinned = cand == guard.active.snapshot_id
                || guard.previous_snapshot_id.as_deref() == Some(cand.as_str())
                || cand == guard.base_snapshot_id;
            if pinned {
                i += 1;
            } else {
                guard.history_order.remove(i);
                guard.history.remove(&cand);
                guard.history_bytes.remove(&cand);
            }
        }
        Ok(generation)
    }

    /// Atomically rolls back to any previously verified snapshot (including `base`), bumping
    /// generation so stale caches from the rolled-back candidate can never be reused.
    pub fn rollback(&self, target_snapshot_id: &str) -> CoreResult<u64> {
        let mut guard = self
            .inner
            .write()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapSnapshotManager write lock poisoned"))?;
        let prev =
            guard
                .history
                .get(target_snapshot_id)
                .cloned()
                .ok_or(CoreError::ArtifactVerify(
                    "rollback target snapshot_id not found in verified history",
                ))?;
        let generation = guard.next_generation;
        guard.next_generation += 1;
        let restored = Arc::new(ServedSnapshot {
            snapshot_id: prev.snapshot_id.clone(),
            artifact_id: prev.artifact_id.clone(),
            generation,
            identity: prev.identity.clone(),
            identity_digest: prev.identity_digest.clone(),
            payload: prev.payload.clone(),
        });
        guard.active = restored;
        guard.staged = None;
        Ok(generation)
    }

    /// Atomically publishes a verified `/v1/quant/activate` snapshot generation onto the live
    /// serving path while keeping in-flight request `Arc`s pinned to their previous snapshot (`A5-C4`).
    pub fn publish_quant_generation(
        &self,
        snapshot_id: &str,
        artifact_id: &str,
        identity: SnapshotExecutionIdentity,
        payload: T,
    ) -> CoreResult<u64> {
        let mut guard = self
            .inner
            .write()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapSnapshotManager write lock poisoned"))?;
        let generation = guard.next_generation;
        guard.next_generation += 1;
        let identity_digest = identity.identity_digest();
        let next = Arc::new(ServedSnapshot {
            snapshot_id: snapshot_id.to_string(),
            artifact_id: artifact_id.to_string(),
            generation,
            identity,
            identity_digest,
            payload,
        });
        let prev_id = guard.active.snapshot_id.clone();
        guard.previous_snapshot_id = Some(prev_id);
        let sid = next.snapshot_id.clone();
        guard.history.insert(sid.clone(), Arc::clone(&next));
        guard.history_bytes.entry(sid.clone()).or_insert(0);
        guard.history_order.retain(|x| x != &sid);
        guard.history_order.push(sid);
        guard.active = next;
        Ok(generation)
    }

    /// Atomically rolls back the live serving snapshot to the previous generation (if present)
    /// or `base_snapshot_id` after `/v1/quant/rollback` succeeds (`A5-C4`).
    pub fn rollback_previous_quant_generation(&self) -> CoreResult<u64> {
        let target = {
            let guard = self.inner.read().map_err(|_| {
                CoreError::HandlePoisoned("HotSwapSnapshotManager read lock poisoned")
            })?;
            guard
                .previous_snapshot_id
                .clone()
                .unwrap_or_else(|| guard.base_snapshot_id.clone())
        };
        self.rollback(&target)
    }

    pub fn status(&self) -> CoreResult<HotSwapStatus> {
        let guard = self
            .inner
            .read()
            .map_err(|_| CoreError::HandlePoisoned("HotSwapSnapshotManager read lock poisoned"))?;
        Ok(HotSwapStatus {
            active_snapshot_id: guard.active.snapshot_id.clone(),
            active_artifact_id: guard.active.artifact_id.clone(),
            active_generation: guard.active.generation,
            active_identity_digest: guard.active.identity_digest.clone(),
            staged_snapshot_id: guard.staged.as_ref().map(|s| s.snapshot_id.clone()),
            history_len: guard.history.len(),
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn mk_id(adapters: &[&str]) -> SnapshotExecutionIdentity {
        SnapshotExecutionIdentity {
            base_sha256: "a".repeat(64),
            adapter_stack: adapters.iter().map(|s| (*s).to_string()).collect(),
            tokenizer_sha256: "t".repeat(64),
            quant_layout: "fp32".to_string(),
            template_sha256: "b".repeat(64),
            loop_config: "std".to_string(),
            isolation_domain: "tenant-default".to_string(),
        }
    }

    #[test]
    fn tv10_identity_isolation_and_tv19_snapshot_memory_budget_100_swaps() {
        let base_id = mk_id(&[]);
        // TV-10: Changing EVERY identity dimension must produce a distinct digest!
        let mut d_tok = base_id.clone();
        d_tok.tokenizer_sha256 = "z".repeat(64);
        assert_ne!(base_id.identity_digest(), d_tok.identity_digest());
        let mut d_tmpl = base_id.clone();
        d_tmpl.template_sha256 = "z".repeat(64);
        assert_ne!(base_id.identity_digest(), d_tmpl.identity_digest());
        let mut d_dom = base_id.clone();
        d_dom.isolation_domain = "tenant-b".to_string();
        assert_ne!(base_id.identity_digest(), d_dom.identity_digest());
        let mut d_loop = base_id.clone();
        d_loop.loop_config = "loop-4".to_string();
        assert_ne!(base_id.identity_digest(), d_loop.identity_digest());
        let mut d_q = base_id.clone();
        d_q.quant_layout = "nf4".to_string();
        assert_ne!(base_id.identity_digest(), d_q.identity_digest());

        let mgr = HotSwapSnapshotManager::new_base("base", "base-art", base_id.clone(), "base");
        mgr.set_memory_budget(HotSwapMemoryBudget {
            max_snapshots: 4,
            max_history_bytes: 512,
            max_idempotency_keys: 16,
        })
        .unwrap();

        // TV-10: Incompatible tokenizer rejected before staging!
        assert!(
            mgr.stage("bad-tok", "art-bt", "base", "ik-bt", d_tok, || Ok("bad"))
                .is_err()
        );

        // TV-19: Oversized candidate rejected before building while preserving active service!
        assert!(
            mgr.stage_with_bytes("huge", "art-h", "base", "ik-h", mk_id(&["H"]), 1024, || Ok(
                "h"
            ))
            .is_err()
        );
        assert_eq!(mgr.acquire_request_snapshot().unwrap().snapshot_id, "base");

        // TV-19: 100 sequential swaps stay strictly within max_snapshots & max_history_bytes,
        // while keeping in-flight handle intact and preserving rollback to previous & base!
        let inflight_g0 = mgr.acquire_request_snapshot().unwrap();
        let mut cur = "base".to_string();
        for i in 0..100_usize {
            let sid = format!("snap-{i}");
            let aid = format!("art-{i}");
            let ik = format!("ik-{i}");
            mgr.stage_with_bytes(&sid, &aid, &cur, &ik, mk_id(&[&sid]), 128, || Ok("cand"))
                .unwrap();
            mgr.activate(&sid, &cur).unwrap();
            let st = mgr.status().unwrap();
            assert!(
                st.history_len <= 4,
                "history grew unbounded: {}",
                st.history_len
            );
            assert!(mgr.retained_history_bytes() <= 512);
            cur = sid;
        }
        assert_eq!(inflight_g0.payload, "base");
        assert!(mgr.rollback("snap-98").is_ok());
        assert!(mgr.rollback("base").is_ok());
    }

    #[test]
    fn r03_inprocess_hotswap_base_to_a_reject_bad_to_b_and_exact_rollback_to_base() {
        let mgr = HotSwapSnapshotManager::new_base("base", "base-art", mk_id(&[]), "weights-base");

        // Acquire in-flight request handle BEFORE hot-swap.
        let inflight_base = mgr.acquire_request_snapshot().unwrap();
        assert_eq!(inflight_base.payload, "weights-base");
        assert!(
            mgr.is_cache_handle_valid(inflight_base.generation, &inflight_base.identity_digest)
                .unwrap()
        );

        // Stage & activate Candidate A.
        mgr.stage("snap-A", "art-A", "base", "idem-1", mk_id(&["A"]), || {
            Ok("weights-A")
        })
        .unwrap();
        let gen_a = mgr.activate("snap-A", "base").unwrap();
        let snap_a = mgr.acquire_request_snapshot().unwrap();
        assert_eq!(snap_a.payload, "weights-A");
        assert_eq!(snap_a.generation, gen_a);
        // Old in-flight request still sees base cleanly, while old cache handle is now invalid!
        assert_eq!(inflight_base.payload, "weights-base");
        assert!(
            !mgr.is_cache_handle_valid(inflight_base.generation, &inflight_base.identity_digest)
                .unwrap()
        );

        // Bad candidate fails verification -> active A untouched!
        assert!(
            mgr.stage(
                "snap-bad",
                "art-bad",
                "snap-A",
                "idem-bad",
                mk_id(&["bad"]),
                || { Err(CoreError::ArtifactVerify("corrupted adapter")) }
            )
            .is_err()
        );
        assert_eq!(
            mgr.acquire_request_snapshot().unwrap().snapshot_id,
            "snap-A"
        );

        // Wrong base model SHA rejected!
        let mut wrong_base = mk_id(&["B"]);
        wrong_base.base_sha256 = "f".repeat(64);
        assert!(
            mgr.stage(
                "snap-wrong",
                "art-w",
                "snap-A",
                "idem-w",
                wrong_base,
                || { Ok("weights-w") }
            )
            .is_err()
        );

        // Stage & activate Candidate B.
        mgr.stage("snap-B", "art-B", "snap-A", "idem-2", mk_id(&["B"]), || {
            Ok("weights-B")
        })
        .unwrap();
        let gen_b = mgr.activate("snap-B", "snap-A").unwrap();
        assert_eq!(mgr.acquire_request_snapshot().unwrap().payload, "weights-B");
        assert!(gen_b > gen_a);

        // Rollback to Base -> exact base payload & identity restored with fresh generation!
        let gen_rb = mgr.rollback("base").unwrap();
        let restored = mgr.acquire_request_snapshot().unwrap();
        assert_eq!(restored.snapshot_id, "base");
        assert_eq!(restored.payload, "weights-base");
        assert_eq!(restored.identity_digest, inflight_base.identity_digest);
        assert!(gen_rb > gen_b);
        assert!(
            !mgr.is_cache_handle_valid(gen_b, &snap_a.identity_digest)
                .unwrap()
        );
    }
}
