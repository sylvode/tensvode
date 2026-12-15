use super::*;
use std::num::NonZeroU64;

fn temp_cache_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "tv_qwen4_ssd_bridge_{label}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn make_tokens(start: u32, len: usize) -> Vec<TokenId> {
    (0..len)
        .map(|i| TokenId(start.wrapping_add(i as u32)))
        .collect()
}

fn make_payload(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_add((i as u8).wrapping_mul(37)) ^ ((i >> 8) as u8))
        .collect()
}

#[test]
fn default_plaintext_persist_drop_reopen_and_tamper_rejected_by_checksum() {
    let dir = temp_cache_dir("plain_roundtrip_tamper");
    let domain = IsolationDomainId::private_tenant(NonZeroU64::new(42).unwrap());
    let prefix = make_tokens(1000, 256);
    let mut prompt = prefix.clone();
    prompt.extend(make_tokens(5000, 17));
    let payload = make_payload(0x5a, 10_000);

    let slab_path = {
        let mut bridge = Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q4_k_m", 64).unwrap();
        assert!(!bridge.stats().encrypted);
        assert_eq!(
            bridge.persist_snapshot(domain, &prefix, &payload).unwrap(),
            3
        );
        assert_eq!(bridge.stats().persisted_snapshots, 1);
        assert_eq!(bridge.stats().bytes_written, 3 * 4096);
        assert_eq!(bridge.stats().bytes_written_encrypted, 0);
        assert!(bridge.stats().last_persist_mb_s > 0.0);

        let slab_len = fs::metadata(bridge.slab_file_path()).unwrap().len();
        assert_eq!(slab_len % (SLAB_PAGE_SIZE as u64), 0);
        assert_eq!(slab_len, 3 * 4096);
        // Compact extent manifest must stay tiny (< 4 KiB).
        assert!(fs::metadata(bridge.manifest_path()).unwrap().len() < 4096);
        bridge.slab_file_path()
    }; // Drop bridge to simulate full process restart.

    let mut reopened = Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q4_k_m", 64).unwrap();
    assert_eq!(reopened.cached_snapshot_count(), 1);
    assert_eq!(
        reopened
            .lookup_and_load_longest_prefix(domain, &prompt)
            .unwrap(),
        Some((256, payload))
    );
    assert_eq!(reopened.stats().hits, 1);
    assert_eq!(reopened.stats().bytes_read, 10_000);
    assert!(reopened.stats().last_restore_mb_s > 0.0);
    drop(reopened);

    // Flip a single bit on disk and confirm the 64-bit checksum rejects it.
    let mut raw = fs::read(&slab_path).unwrap();
    raw[SLAB_PAGE_SIZE + 123] ^= 0x01;
    fs::write(&slab_path, &raw).unwrap();

    let mut tampered = Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q4_k_m", 64).unwrap();
    assert!(
        tampered
            .lookup_and_load_longest_prefix(domain, &prompt)
            .unwrap()
            .is_none()
    );
    assert_eq!((tampered.stats().hits, tampered.stats().misses), (0, 1));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn opt_in_encrypted_persist_drop_reopen_and_tamper_rejected_by_aead() {
    let dir = temp_cache_dir("aead_roundtrip_tamper");
    let domain = IsolationDomainId::private_tenant(NonZeroU64::new(7).unwrap());
    let prefix = make_tokens(300, 256);
    let mut prompt = prefix.clone();
    prompt.push(TokenId(777));
    // > 2 x 64 KiB blocks to exercise multi-threaded parallel AEAD seal/open.
    let payload = make_payload(0x9e, 150_000);
    let cfg = SsdKvBridgeConfig {
        max_pages: 128,
        encrypt: true,
        sync_on_write: true,
        max_write_bytes: DEFAULT_MAX_WRITE_BYTES,
    };

    let slab_path = {
        let mut bridge = Qwen4SsdKvBridge::open_with_config(&dir, "qwen4-27b-q4_k_m", cfg).unwrap();
        assert!(bridge.stats().encrypted);
        let pages = bridge.persist_snapshot(domain, &prefix, &payload).unwrap();
        assert!(pages >= 37);
        assert!(bridge.stats().bytes_written_encrypted >= (pages as u64) * 4096);
        assert!(bridge.stats().last_persist_mb_s > 0.0);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(bridge.key_file_path())
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777,
                0o600
            );
        }
        // Compact extent manifest stays tiny even for multi-block encrypted payloads.
        assert!(fs::metadata(bridge.manifest_path()).unwrap().len() < 4096);
        bridge.slab_file_path()
    };

    let mut reopened = Qwen4SsdKvBridge::open_with_config(&dir, "qwen4-27b-q4_k_m", cfg).unwrap();
    assert_eq!(
        reopened
            .lookup_and_load_longest_prefix(domain, &prompt)
            .unwrap(),
        Some((256, payload))
    );
    assert_eq!(reopened.stats().hits, 1);
    assert_eq!(reopened.stats().bytes_read_decrypted, 150_000);
    assert!(reopened.stats().last_restore_mb_s > 0.0);
    drop(reopened);

    // Flip a single bit in ciphertext block 1 and verify ChaCha20-Poly1305 rejects it.
    let mut raw = fs::read(&slab_path).unwrap();
    raw[AEAD_BLOCK_SIZE + 512] ^= 0x01;
    fs::write(&slab_path, &raw).unwrap();

    let mut tampered = Qwen4SsdKvBridge::open_with_config(&dir, "qwen4-27b-q4_k_m", cfg).unwrap();
    assert!(
        tampered
            .lookup_and_load_longest_prefix(domain, &prompt)
            .unwrap()
            .is_none()
    );
    assert_eq!((tampered.stats().hits, tampered.stats().misses), (0, 1));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn strict_isolation_domain_blocks_cross_tenant_reads() {
    let dir = temp_cache_dir("tenant_isolation");
    let tenant_a = IsolationDomainId::private_tenant(NonZeroU64::new(101).unwrap());
    let tenant_b = IsolationDomainId::private_tenant(NonZeroU64::new(202).unwrap());
    let prefix = make_tokens(2000, 256);
    let mut prompt = prefix.clone();
    prompt.push(TokenId(9999));
    let payload = make_payload(0x33, 5_120);

    let mut bridge = Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q4_k_m", 64).unwrap();
    bridge
        .persist_snapshot(tenant_a, &prefix, &payload)
        .unwrap();
    assert!(
        bridge
            .lookup_and_load_longest_prefix(tenant_b, &prompt)
            .unwrap()
            .is_none()
    );
    assert_eq!(bridge.stats().misses, 1);
    assert_eq!(
        bridge
            .lookup_and_load_longest_prefix(tenant_a, &prompt)
            .unwrap(),
        Some((256, payload))
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn different_model_fingerprint_never_collides() {
    let dir = temp_cache_dir("model_fp");
    let domain = IsolationDomainId::private_tenant(NonZeroU64::new(55).unwrap());
    let prefix = make_tokens(400, 256);
    let mut prompt = prefix.clone();
    prompt.push(TokenId(888));
    let payload = make_payload(0x71, 4_500);

    {
        Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q4_k_m", 64)
            .unwrap()
            .persist_snapshot(domain, &prefix, &payload)
            .unwrap();
    }
    {
        let mut bridge_b = Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q8_0", 64).unwrap();
        assert_eq!(bridge_b.cached_snapshot_count(), 0);
        assert!(
            bridge_b
                .lookup_and_load_longest_prefix(domain, &prompt)
                .unwrap()
                .is_none()
        );
    }
    let mut bridge_a2 = Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q4_k_m", 64).unwrap();
    assert_eq!(
        bridge_a2
            .lookup_and_load_longest_prefix(domain, &prompt)
            .unwrap(),
        Some((256, payload))
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn multi_turn_longest_prefix_selects_512_over_256() {
    let dir = temp_cache_dir("longest_prefix");
    let domain = IsolationDomainId::private_tenant(NonZeroU64::new(88).unwrap());
    let full_prompt = make_tokens(10_000, 600);
    let payload_256 = make_payload(0x11, 4_200);
    let payload_512 = make_payload(0x22, 8_500);

    {
        let mut bridge = Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q4_k_m", 64).unwrap();
        bridge
            .persist_snapshot(domain, &full_prompt[..256], &payload_256)
            .unwrap();
        bridge
            .persist_snapshot(domain, &full_prompt[..512], &payload_512)
            .unwrap();
    }
    let mut reopened = Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q4_k_m", 64).unwrap();
    assert_eq!(
        reopened
            .lookup_and_load_longest_prefix(domain, &full_prompt)
            .unwrap(),
        Some((512, payload_512))
    );
    assert_eq!(
        reopened
            .lookup_and_load_longest_prefix(domain, &full_prompt[..300])
            .unwrap(),
        Some((256, payload_256))
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn contiguous_extent_wrap_and_eviction_preserves_newest_snapshots() {
    let dir = temp_cache_dir("extent_wrap_evict");
    let domain = IsolationDomainId::private_tenant(NonZeroU64::new(99).unwrap());
    let p1 = make_tokens(100, 256);
    let p2 = make_tokens(2000, 256);
    let p3 = make_tokens(4000, 256);
    let mut q1 = p1.clone();
    q1.push(TokenId(1));
    let mut q2 = p2.clone();
    q2.push(TokenId(2));
    let mut q3 = p3.clone();
    q3.push(TokenId(3));

    // 8 pages max = 32 KiB. Each 12 KiB payload takes 3 pages.
    // p1 -> [0..3), p2 -> [3..6), p3 needs 3 pages -> evicts oldest (p1) and wraps to [0..3).
    let d1 = make_payload(0x10, 12_000);
    let d2 = make_payload(0x20, 12_000);
    let d3 = make_payload(0x30, 12_000);

    {
        let mut bridge = Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q4_k_m", 8).unwrap();
        assert_eq!(bridge.persist_snapshot(domain, &p1, &d1).unwrap(), 3);
        assert_eq!(bridge.persist_snapshot(domain, &p2, &d2).unwrap(), 3);
        assert_eq!(bridge.persist_snapshot(domain, &p3, &d3).unwrap(), 3);
        assert_eq!(bridge.cached_snapshot_count(), 2);
    }

    let mut reopened = Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q4_k_m", 8).unwrap();
    assert!(
        reopened
            .lookup_and_load_longest_prefix(domain, &q1)
            .unwrap()
            .is_none()
    );
    assert_eq!(
        reopened
            .lookup_and_load_longest_prefix(domain, &q2)
            .unwrap(),
        Some((256, d2))
    );
    assert_eq!(
        reopened
            .lookup_and_load_longest_prefix(domain, &q3)
            .unwrap(),
        Some((256, d3))
    );
    assert!(reopened.stats().last_restore_mb_s > 0.0);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ssd_write_quota_trips_cleanly_while_keeping_reads_alive() {
    assert_eq!(
        parse_ssd_write_quota_bytes("4GB"),
        Some(4 * 1024 * 1024 * 1024)
    );
    assert_eq!(
        parse_ssd_write_quota_bytes("512MB"),
        Some(512 * 1024 * 1024)
    );
    assert_eq!(parse_ssd_write_quota_bytes("64KB"), Some(64 * 1024));
    assert_eq!(parse_ssd_write_quota_bytes("0"), Some(0));

    let dir = temp_cache_dir("write_quota");
    let cfg = SsdKvBridgeConfig {
        max_pages: 64,
        encrypt: false,
        sync_on_write: false,
        max_write_bytes: 16 * 1024, // 16 KiB hard wear ceiling
    };
    let mut bridge = Qwen4SsdKvBridge::open_with_config(dir.clone(), "fp-quota", cfg).unwrap();
    let dom = IsolationDomainId::private_tenant(NonZeroU64::new(7).unwrap());
    let p1: Vec<TokenId> = (0..256).map(TokenId).collect();
    let mut q1 = p1.clone();
    q1.push(TokenId(999));
    let snap1 = vec![0xAB_u8; 8 * 1024]; // 2 pages = 8 KiB -> fits
    let pages1 = bridge.persist_snapshot(dom, &p1, &snap1).unwrap();
    assert_eq!(pages1, 2);
    assert!(!bridge.stats().write_quota_tripped);

    // Second 12 KiB write would push cumulative writes to 20 KiB > 16 KiB -> tripped & skipped!
    let p2: Vec<TokenId> = (1000..1256).map(TokenId).collect();
    let snap2 = vec![0xCD_u8; 12 * 1024];
    let pages2 = bridge.persist_snapshot(dom, &p2, &snap2).unwrap();
    assert_eq!(pages2, 0);
    assert!(bridge.stats().write_quota_tripped);
    assert_eq!(bridge.stats().writes_skipped_by_quota, 1);

    // First snapshot MUST still be 100% readable from L2 SSD even after write quota trips!
    let restored = bridge.lookup_and_load_longest_prefix(dom, &q1).unwrap();
    assert_eq!(restored, Some((256, snap1)));
    let _ = fs::remove_dir_all(&dir);
}
