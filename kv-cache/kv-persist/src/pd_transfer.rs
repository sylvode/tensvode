//! Disaggregated Prefill-Decode Encrypted KV Transfer Channel (`pd_transfer`).
//!
//! Provides ciphertext-passthrough KV page transfer over standard TCP with:
//! - [`EncryptedKvWirePacket`]: length-prefixed binary wire frame carrying `slot_locator`,
//!   [`SlabSlotMeta`], and an exact 4,096-byte ciphertext payload with zero intermediate
//!   plaintext exposure over the network.
//! - [`ChunkPlacementDirectory`]: O(1) domain-isolated routing table mapping
//!   `(IsolationDomainId, slot_locator)` to [`ChunkPlacement`] with monotonic incarnation
//!   staleness enforcement.
//! - [`EncryptedKvTransferServer`] and [`EncryptedKvTransferClient`]: timeout-guarded TCP
//!   transfer endpoints enforcing `producer_ticket` device waits before push transmission and
//!   single-pass RFC 8439 ChaCha20-Poly1305 + `BranchIdentity` AAD decryption on the Decode node.
//! - [`EncryptedKvTransferChannel`]: integrated facade combining directory routing with
//!   ciphertext-passthrough push and pull operations.

use std::collections::HashMap;
use std::fs::File;
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use chacha20poly1305::{AeadInPlace, ChaCha20Poly1305, Key, KeyInit, Nonce, Tag};
use tensvode_backend_event::{CompletionSet, EventTracker, SubmissionTicket, TimelineId};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::IsolationDomainId;
use tensvode_loader_manifest::sha2::hkdf_sha256_32;
use zeroize::Zeroize;

use crate::async_slab::{
    EncryptedSlabStore, SLAB_PAGE_SIZE, SlabReadRequest, SlabSlotMeta, compute_branch_commitment,
};
use crate::{BranchIdentity, PersistLookupResult};

const WIRE_FRAME_MAGIC: &[u8; 4] = b"TVPD";
const MAX_WIRE_FRAME_BYTES: usize = 64 * 1024 * 1024;
const SLAB_FORMAT_VERSION: u32 = 1;
const CMD_PUSH: u8 = 1;
const CMD_PULL: u8 = 2;
const STATUS_OK: u8 = 0;
const STATUS_ERR: u8 = 1;
const DEFAULT_IO_TIMEOUT: Duration = Duration::from_secs(5);

/// Storage tier hosting a KV cache chunk on a remote or local instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PlacementTier {
    /// Device high-bandwidth memory on a Prefill or Decode node.
    GpuHbm,
    /// Pinned or pageable host DRAM cache.
    HostDram,
    /// Local 4 KiB page-aligned encrypted SSD slab.
    EncryptedSlabSsd,
    /// Remote disaggregated peer memory tier.
    RemotePeer,
}

/// Routing entry describing where a specific encrypted KV chunk resides.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkPlacement {
    pub instance_id: String,
    pub incarnation: u64,
    pub peer_addr: SocketAddr,
    pub tier: PlacementTier,
}

/// Lightweight O(1) routing table mapping `(IsolationDomainId, slot_locator)` to
/// [`ChunkPlacement`] with strict domain isolation and monotonic incarnation staleness checks.
#[derive(Clone, Debug, Default)]
pub struct ChunkPlacementDirectory {
    entries: HashMap<(IsolationDomainId, String), ChunkPlacement>,
}

impl ChunkPlacementDirectory {
    /// Creates an empty placement directory.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }

    /// Registers a new placement or updates an existing entry if and only if
    /// `placement.incarnation` is strictly greater than the currently recorded incarnation.
    ///
    /// Returns `true` if the directory was updated, or `false` if the update was rejected
    /// as stale (`placement.incarnation <= existing.incarnation`).
    pub fn register_or_update(
        &mut self,
        domain: IsolationDomainId,
        slot_locator: impl Into<String>,
        placement: ChunkPlacement,
    ) -> bool {
        let key = (domain, slot_locator.into());
        if let Some(existing) = self.entries.get(&key) {
            if placement.incarnation <= existing.incarnation {
                return false;
            }
        }
        self.entries.insert(key, placement);
        true
    }

    /// Performs an O(1) domain-isolated lookup for `(domain, slot_locator)`.
    #[must_use]
    pub fn lookup(&self, domain: IsolationDomainId, slot_locator: &str) -> Option<&ChunkPlacement> {
        self.entries.get(&(domain, slot_locator.to_string()))
    }

    /// Performs an O(1) domain-isolated lookup, returning `None` if the recorded incarnation
    /// is older than `min_incarnation`.
    #[must_use]
    pub fn lookup_if_fresh(
        &self,
        domain: IsolationDomainId,
        slot_locator: &str,
        min_incarnation: u64,
    ) -> Option<&ChunkPlacement> {
        self.lookup(domain, slot_locator)
            .filter(|p| p.incarnation >= min_incarnation)
    }

    /// Removes a placement entry if its recorded incarnation is at most `max_incarnation`.
    ///
    /// Returns `true` if an entry was removed.
    pub fn evict_if_stale(
        &mut self,
        domain: IsolationDomainId,
        slot_locator: &str,
        max_incarnation: u64,
    ) -> bool {
        let key = (domain, slot_locator.to_string());
        let should_remove = self
            .entries
            .get(&key)
            .is_some_and(|existing| existing.incarnation <= max_incarnation);
        if should_remove {
            self.entries.remove(&key);
            true
        } else {
            false
        }
    }

    /// Returns the total number of registered chunk placements across all domains.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the directory contains no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Ciphertext-passthrough wire packet carrying a single 4,096-byte encrypted KV page and its
/// cryptographic metadata without ever exposing plaintext over the network.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncryptedKvWirePacket {
    pub slot_locator: String,
    pub meta: SlabSlotMeta,
    pub ciphertext: [u8; SLAB_PAGE_SIZE],
}

impl EncryptedKvWirePacket {
    /// Reads the raw 4,096-byte ciphertext page and [`SlabSlotMeta`] directly from an
    /// [`EncryptedSlabStore`] without decrypting.
    pub fn read_from_slab_store(
        store: &EncryptedSlabStore,
        slot_locator: &str,
    ) -> CoreResult<Option<Self>> {
        let Some(meta) = store.slot_meta(slot_locator).cloned() else {
            return Ok(None);
        };
        let offset = meta
            .slot_id
            .checked_mul(SLAB_PAGE_SIZE as u64)
            .ok_or(CoreError::ResourceExhausted("slab byte offset overflow"))?;

        let mut ciphertext = [0_u8; SLAB_PAGE_SIZE];
        read_slab_page_raw(&store.slab_file_path(), offset, &mut ciphertext)?;

        Ok(Some(Self {
            slot_locator: slot_locator.to_string(),
            meta,
            ciphertext,
        }))
    }

    fn encode_into(&self, dst: &mut Vec<u8>) -> CoreResult<()> {
        let loc_bytes = self.slot_locator.as_bytes();
        let loc_len = u32::try_from(loc_bytes.len())
            .map_err(|_| CoreError::InvalidLayout("slot locator exceeds u32 length"))?;
        dst.extend_from_slice(&loc_len.to_le_bytes());
        dst.extend_from_slice(loc_bytes);
        dst.extend_from_slice(&self.meta.slot_id.to_le_bytes());
        dst.extend_from_slice(&self.meta.key_version.to_le_bytes());
        dst.extend_from_slice(&self.meta.writer_gen.to_le_bytes());
        dst.extend_from_slice(&self.meta.boot_salt);
        dst.extend_from_slice(&self.meta.nonce);
        dst.extend_from_slice(&self.meta.tag);
        dst.extend_from_slice(&self.meta.domain_raw.to_le_bytes());
        dst.extend_from_slice(&self.meta.branch_commitment_sha256);
        dst.extend_from_slice(&self.ciphertext);
        Ok(())
    }

    fn decode_from(src: &[u8], pos: &mut usize) -> Option<Self> {
        let loc_len = usize::try_from(read_u32_le(src, pos)?).ok()?;
        let loc_end = pos.checked_add(loc_len)?;
        let loc_slice = src.get(*pos..loc_end)?;
        let slot_locator = std::str::from_utf8(loc_slice).ok()?.to_string();
        *pos = loc_end;

        let slot_id = read_u64_le(src, pos)?;
        let key_version = read_u32_le(src, pos)?;
        let writer_gen = read_u64_le(src, pos)?;
        let boot_salt = read_array::<16>(src, pos)?;
        let nonce = read_array::<12>(src, pos)?;
        let tag = read_array::<16>(src, pos)?;
        let domain_raw = read_u64_le(src, pos)?;
        let branch_commitment_sha256 = read_array::<32>(src, pos)?;
        let ciphertext = read_array::<SLAB_PAGE_SIZE>(src, pos)?;

        Some(Self {
            slot_locator,
            meta: SlabSlotMeta {
                slot_id,
                key_version,
                writer_gen,
                boot_salt,
                nonce,
                tag,
                domain_raw,
                branch_commitment_sha256,
            },
            ciphertext,
        })
    }
}

/// Request entry for pushing an encrypted 4 KiB page from a Prefill node to a transfer peer.
#[derive(Clone, Debug)]
pub struct PushEncryptedPageRequest {
    pub packet: EncryptedKvWirePacket,
    pub producer_ticket: Option<SubmissionTicket>,
}

type CiphertextVault = HashMap<(u64, String), EncryptedKvWirePacket>;

/// Ciphertext-passthrough TCP server that stores and serves opaque 4 KiB encrypted KV packets
/// without holding decryption keys or inspecting plaintext.
pub struct EncryptedKvTransferServer {
    local_addr: SocketAddr,
    vault: Arc<RwLock<CiphertextVault>>,
    shutdown: Arc<AtomicBool>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl EncryptedKvTransferServer {
    /// Binds a new transfer server on `bind_addr` with the default I/O timeout (5 seconds).
    pub fn bind(bind_addr: SocketAddr) -> CoreResult<Self> {
        Self::bind_with_timeout(bind_addr, DEFAULT_IO_TIMEOUT)
    }

    /// Binds a new transfer server on `bind_addr` with explicit per-socket read/write timeouts.
    pub fn bind_with_timeout(bind_addr: SocketAddr, io_timeout: Duration) -> CoreResult<Self> {
        let listener =
            TcpListener::bind(bind_addr).map_err(|e| CoreError::IoError(e.to_string()))?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        let vault: Arc<RwLock<CiphertextVault>> = Arc::new(RwLock::new(HashMap::new()));
        let shutdown = Arc::new(AtomicBool::new(false));

        let vault_ref = Arc::clone(&vault);
        let shutdown_ref = Arc::clone(&shutdown);
        let handle = thread::Builder::new()
            .name("tv-pd-transfer-srv".to_string())
            .spawn(move || server_accept_loop(listener, &vault_ref, &shutdown_ref, io_timeout))
            .map_err(|e| CoreError::IoError(e.to_string()))?;

        Ok(Self {
            local_addr,
            vault,
            shutdown,
            worker: Mutex::new(Some(handle)),
        })
    }

    /// Returns the bound local socket address (useful when binding to port `0`).
    #[must_use]
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Inserts or replaces an encrypted wire packet directly in the server's ciphertext vault.
    pub fn store_packet(&self, packet: EncryptedKvWirePacket) -> CoreResult<()> {
        let mut guard = self
            .vault
            .write()
            .map_err(|_| CoreError::IoError("transfer server vault lock poisoned".to_string()))?;
        guard.insert(
            (packet.meta.domain_raw, packet.slot_locator.clone()),
            packet,
        );
        Ok(())
    }

    /// Returns a cloned copy of a stored encrypted wire packet, if present.
    pub fn get_stored_packet(
        &self,
        domain: IsolationDomainId,
        slot_locator: &str,
    ) -> CoreResult<Option<EncryptedKvWirePacket>> {
        let guard = self
            .vault
            .read()
            .map_err(|_| CoreError::IoError("transfer server vault lock poisoned".to_string()))?;
        Ok(guard
            .get(&(domain.raw(), slot_locator.to_string()))
            .cloned())
    }

    /// Returns the number of encrypted packets currently held in the vault.
    pub fn stored_packet_count(&self) -> CoreResult<usize> {
        let guard = self
            .vault
            .read()
            .map_err(|_| CoreError::IoError("transfer server vault lock poisoned".to_string()))?;
        Ok(guard.len())
    }

    /// Signals the background listener thread to exit and waits for clean termination.
    pub fn shutdown(&self) {
        if !self.shutdown.swap(true, Ordering::SeqCst) {
            let _ = TcpStream::connect_timeout(&self.local_addr, Duration::from_millis(200));
        }
        let handle = {
            let mut guard = self
                .worker
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.take()
        };
        if let Some(h) = handle {
            let _ = h.join();
        }
    }
}

impl Drop for EncryptedKvTransferServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Timeout-guarded TCP client for Prefill ciphertext push and Decode single-pass AEAD pull.
pub struct EncryptedKvTransferClient {
    io_timeout: Duration,
    domain_root_keys: HashMap<(IsolationDomainId, u32), [u8; 32]>,
    revoked_versions: Vec<(IsolationDomainId, u32)>,
}

impl Drop for EncryptedKvTransferClient {
    fn drop(&mut self) {
        for key in self.domain_root_keys.values_mut() {
            key.zeroize();
        }
    }
}

impl EncryptedKvTransferClient {
    /// Creates a transfer client using the default I/O timeout (5 seconds).
    #[must_use]
    pub fn with_default_timeout() -> Self {
        Self::new(DEFAULT_IO_TIMEOUT)
    }

    /// Creates a transfer client with an explicit connect/read/write timeout.
    #[must_use]
    pub fn new(io_timeout: Duration) -> Self {
        Self {
            io_timeout,
            domain_root_keys: HashMap::new(),
            revoked_versions: Vec::new(),
        }
    }

    /// Registers a 256-bit tenant domain root key for Decode-side AEAD decryption.
    pub fn register_domain_key(
        &mut self,
        domain: IsolationDomainId,
        key_version: u32,
        root_key: [u8; 32],
    ) {
        self.domain_root_keys
            .insert((domain, key_version), root_key);
    }

    /// Revokes a tenant key version and immediately zeroizes the stored key material.
    pub fn revoke_key_version(&mut self, domain: IsolationDomainId, key_version: u32) {
        if let Some(mut secret) = self.domain_root_keys.remove(&(domain, key_version)) {
            secret.zeroize();
        }
        if !self.revoked_versions.contains(&(domain, key_version)) {
            self.revoked_versions.push((domain, key_version));
        }
    }

    /// Prefill Producer Push: enforces `tracker.enqueue_device_wait(d2h_queue, &cs)` for every
    /// page's `producer_ticket` BEFORE transmitting raw 4 KiB ciphertext packets over TCP.
    pub fn push_encrypted_pages(
        &self,
        peer_addr: SocketAddr,
        pages: &[PushEncryptedPageRequest],
        d2h_queue: TimelineId,
        tracker: &dyn EventTracker,
    ) -> CoreResult<usize> {
        for page in pages {
            if let Some(pt) = page.producer_ticket {
                let mut cs = CompletionSet::new();
                cs.insert_ticket(pt);
                if !tracker.queue_dominates(d2h_queue, &cs) {
                    tracker.enqueue_device_wait(d2h_queue, &cs)?;
                }
            }
        }
        if pages.is_empty() {
            return Ok(0);
        }

        let count = u32::try_from(pages.len())
            .map_err(|_| CoreError::InvalidLayout("push batch exceeds u32 packet count"))?;
        let mut payload = Vec::with_capacity(5 + pages.len() * (SLAB_PAGE_SIZE + 144));
        payload.push(CMD_PUSH);
        payload.extend_from_slice(&count.to_le_bytes());
        for page in pages {
            page.packet.encode_into(&mut payload)?;
        }

        let resp = self.send_and_recv(peer_addr, &payload)?;
        if resp.first().copied() != Some(STATUS_OK) {
            return Err(decode_error_response(&resp));
        }
        let mut pos = 1_usize;
        let stored = read_u32_le(&resp, &mut pos).ok_or_else(|| {
            CoreError::IoError("malformed push response from transfer peer".to_string())
        })?;
        Ok(stored as usize)
    }

    /// Decode Consumer Pull: fetches raw 4 KiB ciphertext + [`SlabSlotMeta`] over TCP and
    /// performs single-pass RFC 8439 ChaCha20-Poly1305 + [`BranchIdentity`] AAD decryption and
    /// authentication on the Decode node.
    ///
    /// Wrong branch identity, tampered ciphertext, wrong domain, or revoked key deterministically
    /// yields [`PersistLookupResult::CacheMiss`].
    pub fn pull_and_verify_pages(
        &self,
        peer_addr: SocketAddr,
        requests: &[SlabReadRequest],
    ) -> CoreResult<Vec<PersistLookupResult<[u8; SLAB_PAGE_SIZE]>>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }

        let count = u32::try_from(requests.len())
            .map_err(|_| CoreError::InvalidLayout("pull batch exceeds u32 request count"))?;
        let mut payload = Vec::with_capacity(5 + requests.len() * 48);
        payload.push(CMD_PULL);
        payload.extend_from_slice(&count.to_le_bytes());
        for req in requests {
            let loc_bytes = req.slot_locator.as_bytes();
            let loc_len = u32::try_from(loc_bytes.len())
                .map_err(|_| CoreError::InvalidLayout("slot locator exceeds u32 length"))?;
            payload.extend_from_slice(&req.expected_branch.domain.raw().to_le_bytes());
            payload.extend_from_slice(&loc_len.to_le_bytes());
            payload.extend_from_slice(loc_bytes);
        }

        let resp = self.send_and_recv(peer_addr, &payload)?;
        if resp.first().copied() != Some(STATUS_OK) {
            return Err(decode_error_response(&resp));
        }

        let mut pos = 1_usize;
        let resp_count = usize::try_from(read_u32_le(&resp, &mut pos).ok_or_else(|| {
            CoreError::IoError("malformed pull response header from transfer peer".to_string())
        })?)
        .map_err(|_| CoreError::IoError("pull response count overflow".to_string()))?;

        if resp_count != requests.len() {
            return Err(CoreError::IoError(
                "pull response packet count mismatch".to_string(),
            ));
        }

        let mut results = Vec::with_capacity(requests.len());
        for req in requests {
            let Some(&present) = resp.get(pos) else {
                return Err(CoreError::IoError(
                    "truncated pull response presence marker".to_string(),
                ));
            };
            pos += 1;
            if present == 0 {
                results.push(PersistLookupResult::CacheMiss(
                    "slot absent on remote transfer peer",
                ));
                continue;
            }
            let Some(mut packet) = EncryptedKvWirePacket::decode_from(&resp, &mut pos) else {
                return Err(CoreError::IoError(
                    "malformed wire packet in pull response".to_string(),
                ));
            };
            results
                .push(self.verify_and_decrypt_packet_in_place(&mut packet, &req.expected_branch));
        }

        if pos != resp.len() {
            return Err(CoreError::IoError(
                "trailing bytes in pull response frame".to_string(),
            ));
        }

        Ok(results)
    }

    /// Performs single-pass RFC 8439 ChaCha20-Poly1305 AEAD decryption and `BranchIdentity`
    /// verification on a received [`EncryptedKvWirePacket`].
    #[must_use]
    pub fn verify_and_decrypt_packet(
        &self,
        packet: &EncryptedKvWirePacket,
        expected_branch: &BranchIdentity,
    ) -> PersistLookupResult<[u8; SLAB_PAGE_SIZE]> {
        let mut owned = packet.clone();
        self.verify_and_decrypt_packet_in_place(&mut owned, expected_branch)
    }

    fn verify_and_decrypt_packet_in_place(
        &self,
        packet: &mut EncryptedKvWirePacket,
        expected_branch: &BranchIdentity,
    ) -> PersistLookupResult<[u8; SLAB_PAGE_SIZE]> {
        if packet.meta.domain_raw != expected_branch.domain.raw() {
            packet.ciphertext.zeroize();
            return PersistLookupResult::CacheMiss("isolation domain mismatch");
        }
        if packet.meta.branch_commitment_sha256 != compute_branch_commitment(expected_branch) {
            packet.ciphertext.zeroize();
            return PersistLookupResult::CacheMiss("branch identity commitment mismatch");
        }
        let Some(mut subkey) = self.derive_subkey(
            expected_branch.domain,
            packet.meta.key_version,
            packet.meta.writer_gen,
            &packet.meta.boot_salt,
        ) else {
            packet.ciphertext.zeroize();
            return PersistLookupResult::CacheMiss("key missing or revoked");
        };

        let aad = build_slab_aad(
            packet.meta.slot_id,
            packet.meta.key_version,
            packet.meta.writer_gen,
            &packet.meta.boot_salt,
            expected_branch,
        );

        let cipher = ChaCha20Poly1305::new(Key::from_slice(&subkey));
        let ok = cipher
            .decrypt_in_place_detached(
                Nonce::from_slice(&packet.meta.nonce),
                &aad,
                packet.ciphertext.as_mut_slice(),
                Tag::from_slice(&packet.meta.tag),
            )
            .is_ok();
        subkey.zeroize();

        if ok {
            PersistLookupResult::Hit(packet.ciphertext)
        } else {
            packet.ciphertext.zeroize();
            PersistLookupResult::CacheMiss("AEAD authentication or branch identity mismatch")
        }
    }

    fn derive_subkey(
        &self,
        domain: IsolationDomainId,
        key_version: u32,
        writer_gen: u64,
        salt: &[u8; 16],
    ) -> Option<[u8; 32]> {
        if self.revoked_versions.contains(&(domain, key_version)) {
            return None;
        }
        let root = self.domain_root_keys.get(&(domain, key_version))?;
        let mut info = Vec::with_capacity(44);
        info.extend_from_slice(b"tv-kv-slab-persist-v1");
        info.extend_from_slice(&domain.raw().to_le_bytes());
        info.extend_from_slice(&key_version.to_le_bytes());
        info.extend_from_slice(&writer_gen.to_le_bytes());
        Some(hkdf_sha256_32(root, salt, &info))
    }

    fn send_and_recv(&self, peer_addr: SocketAddr, payload: &[u8]) -> CoreResult<Vec<u8>> {
        let mut stream = TcpStream::connect_timeout(&peer_addr, self.io_timeout)
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        stream
            .set_read_timeout(Some(self.io_timeout))
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        stream
            .set_write_timeout(Some(self.io_timeout))
            .map_err(|e| CoreError::IoError(e.to_string()))?;

        write_frame(&mut stream, payload)?;
        stream
            .flush()
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        read_frame(&mut stream)
    }
}

/// High-level disaggregated Prefill-Decode encrypted KV transfer channel combining
/// [`ChunkPlacementDirectory`] routing with [`EncryptedKvTransferClient`] ciphertext passthrough.
pub struct EncryptedKvTransferChannel {
    directory: ChunkPlacementDirectory,
    client: EncryptedKvTransferClient,
}

impl EncryptedKvTransferChannel {
    /// Creates a new transfer channel with the default I/O timeout (5 seconds).
    #[must_use]
    pub fn with_default_timeout() -> Self {
        Self::new(DEFAULT_IO_TIMEOUT)
    }

    /// Creates a new transfer channel with an explicit socket timeout.
    #[must_use]
    pub fn new(io_timeout: Duration) -> Self {
        Self {
            directory: ChunkPlacementDirectory::new(),
            client: EncryptedKvTransferClient::new(io_timeout),
        }
    }

    /// Returns a shared reference to the placement routing directory.
    #[must_use]
    pub fn directory(&self) -> &ChunkPlacementDirectory {
        &self.directory
    }

    /// Returns a mutable reference to the placement routing directory.
    pub fn directory_mut(&mut self) -> &mut ChunkPlacementDirectory {
        &mut self.directory
    }

    /// Returns a shared reference to the underlying transfer client.
    #[must_use]
    pub fn client(&self) -> &EncryptedKvTransferClient {
        &self.client
    }

    /// Returns a mutable reference to the underlying transfer client.
    pub fn client_mut(&mut self) -> &mut EncryptedKvTransferClient {
        &mut self.client
    }

    /// Pushes encrypted pages to `placement.peer_addr` (enforcing `producer_ticket` device waits
    /// first) and registers their chunk placements in the directory.
    #[allow(clippy::too_many_arguments)]
    pub fn push_and_register(
        &mut self,
        domain: IsolationDomainId,
        placement: &ChunkPlacement,
        pages: &[PushEncryptedPageRequest],
        d2h_queue: TimelineId,
        tracker: &dyn EventTracker,
    ) -> CoreResult<usize> {
        let pushed =
            self.client
                .push_encrypted_pages(placement.peer_addr, pages, d2h_queue, tracker)?;
        for page in pages {
            let _ = self.directory.register_or_update(
                domain,
                page.packet.slot_locator.clone(),
                placement.clone(),
            );
        }
        Ok(pushed)
    }

    /// Resolves each requested `(domain, slot_locator)` via [`ChunkPlacementDirectory`], pulls
    /// raw ciphertext from the corresponding peer(s), and performs single-pass AEAD decryption.
    pub fn pull_via_directory(
        &self,
        requests: &[SlabReadRequest],
    ) -> CoreResult<Vec<PersistLookupResult<[u8; SLAB_PAGE_SIZE]>>> {
        let mut results: Vec<Option<PersistLookupResult<[u8; SLAB_PAGE_SIZE]>>> =
            vec![None; requests.len()];
        let mut per_peer: HashMap<SocketAddr, Vec<(usize, SlabReadRequest)>> = HashMap::new();

        for (idx, req) in requests.iter().enumerate() {
            match self
                .directory
                .lookup(req.expected_branch.domain, &req.slot_locator)
            {
                Some(placement) => {
                    per_peer
                        .entry(placement.peer_addr)
                        .or_default()
                        .push((idx, req.clone()));
                }
                None => {
                    results[idx] = Some(PersistLookupResult::CacheMiss(
                        "slot placement absent from directory",
                    ));
                }
            }
        }

        for (peer_addr, indexed_reqs) in per_peer {
            let batch: Vec<SlabReadRequest> = indexed_reqs.iter().map(|(_, r)| r.clone()).collect();
            let batch_res = self.client.pull_and_verify_pages(peer_addr, &batch)?;
            for ((idx, _), outcome) in indexed_reqs.into_iter().zip(batch_res.into_iter()) {
                results[idx] = Some(outcome);
            }
        }

        Ok(results
            .into_iter()
            .map(|item| {
                item.unwrap_or(PersistLookupResult::CacheMiss(
                    "missing pull resolution result",
                ))
            })
            .collect())
    }
}

fn server_accept_loop(
    listener: TcpListener,
    vault: &Arc<RwLock<CiphertextVault>>,
    shutdown: &Arc<AtomicBool>,
    io_timeout: Duration,
) {
    loop {
        if shutdown.load(Ordering::SeqCst) {
            break;
        }
        let Ok((mut stream, _)) = listener.accept() else {
            if shutdown.load(Ordering::SeqCst) {
                break;
            }
            continue;
        };
        if shutdown.load(Ordering::SeqCst) {
            break;
        }
        let _ = stream.set_read_timeout(Some(io_timeout));
        let _ = stream.set_write_timeout(Some(io_timeout));
        handle_client_stream(&mut stream, vault);
    }
}

fn handle_client_stream(stream: &mut TcpStream, vault: &Arc<RwLock<CiphertextVault>>) {
    let Ok(req) = read_frame(stream) else {
        return;
    };
    let resp = match req.first().copied() {
        Some(CMD_PUSH) => handle_push_request(&req[1..], vault),
        Some(CMD_PULL) => handle_pull_request(&req[1..], vault),
        _ => encode_error_response("unknown transfer command"),
    };
    let _ = write_frame(stream, &resp);
    let _ = stream.flush();
}

fn handle_push_request(body: &[u8], vault: &Arc<RwLock<CiphertextVault>>) -> Vec<u8> {
    let mut pos = 0_usize;
    let Some(count_u32) = read_u32_le(body, &mut pos) else {
        return encode_error_response("truncated push request header");
    };
    let Ok(count) = usize::try_from(count_u32) else {
        return encode_error_response("push count overflow");
    };

    let mut packets = Vec::with_capacity(count);
    for _ in 0..count {
        let Some(pkt) = EncryptedKvWirePacket::decode_from(body, &mut pos) else {
            return encode_error_response("malformed encrypted wire packet");
        };
        packets.push(pkt);
    }
    if pos != body.len() {
        return encode_error_response("trailing bytes in push request");
    }

    let Ok(mut guard) = vault.write() else {
        return encode_error_response("transfer server vault lock poisoned");
    };
    for pkt in packets {
        guard.insert((pkt.meta.domain_raw, pkt.slot_locator.clone()), pkt);
    }

    let mut resp = Vec::with_capacity(5);
    resp.push(STATUS_OK);
    resp.extend_from_slice(&count_u32.to_le_bytes());
    resp
}

fn handle_pull_request(body: &[u8], vault: &Arc<RwLock<CiphertextVault>>) -> Vec<u8> {
    let mut pos = 0_usize;
    let Some(count_u32) = read_u32_le(body, &mut pos) else {
        return encode_error_response("truncated pull request header");
    };
    let Ok(count) = usize::try_from(count_u32) else {
        return encode_error_response("pull count overflow");
    };

    let mut queries = Vec::with_capacity(count);
    for _ in 0..count {
        let Some(domain_raw) = read_u64_le(body, &mut pos) else {
            return encode_error_response("truncated pull domain id");
        };
        let Some(loc_len_u32) = read_u32_le(body, &mut pos) else {
            return encode_error_response("truncated pull locator length");
        };
        let Ok(loc_len) = usize::try_from(loc_len_u32) else {
            return encode_error_response("pull locator length overflow");
        };
        let Some(loc_end) = pos.checked_add(loc_len) else {
            return encode_error_response("pull locator bounds overflow");
        };
        let Some(loc_slice) = body.get(pos..loc_end) else {
            return encode_error_response("truncated pull locator bytes");
        };
        let Ok(locator) = std::str::from_utf8(loc_slice) else {
            return encode_error_response("invalid utf-8 slot locator");
        };
        pos = loc_end;
        queries.push((domain_raw, locator.to_string()));
    }
    if pos != body.len() {
        return encode_error_response("trailing bytes in pull request");
    }

    let Ok(guard) = vault.read() else {
        return encode_error_response("transfer server vault lock poisoned");
    };

    let mut resp = Vec::with_capacity(5 + count * (SLAB_PAGE_SIZE + 144));
    resp.push(STATUS_OK);
    resp.extend_from_slice(&count_u32.to_le_bytes());

    for (domain_raw, locator) in queries {
        if let Some(pkt) = guard.get(&(domain_raw, locator)) {
            resp.push(1);
            if pkt.encode_into(&mut resp).is_err() {
                return encode_error_response("failed to encode stored wire packet");
            }
        } else {
            resp.push(0);
        }
    }
    resp
}

fn encode_error_response(msg: &str) -> Vec<u8> {
    let mut resp = Vec::with_capacity(1 + msg.len());
    resp.push(STATUS_ERR);
    resp.extend_from_slice(msg.as_bytes());
    resp
}

fn decode_error_response(resp: &[u8]) -> CoreError {
    if resp.len() > 1 {
        let msg = String::from_utf8_lossy(&resp[1..]).into_owned();
        CoreError::IoError(format!("transfer peer error: {msg}"))
    } else {
        CoreError::IoError("transfer peer returned unspecified error".to_string())
    }
}

fn write_frame<W: Write>(writer: &mut W, payload: &[u8]) -> CoreResult<()> {
    if payload.len() > MAX_WIRE_FRAME_BYTES {
        return Err(CoreError::InvalidLayout(
            "wire frame payload exceeds maximum allowed size",
        ));
    }
    let len_u32 = u32::try_from(payload.len())
        .map_err(|_| CoreError::InvalidLayout("wire frame length exceeds u32"))?;
    let mut header = [0_u8; 8];
    header[..4].copy_from_slice(WIRE_FRAME_MAGIC);
    header[4..8].copy_from_slice(&len_u32.to_le_bytes());
    writer
        .write_all(&header)
        .map_err(|e| CoreError::IoError(e.to_string()))?;
    writer
        .write_all(payload)
        .map_err(|e| CoreError::IoError(e.to_string()))
}

fn read_frame<R: Read>(reader: &mut R) -> CoreResult<Vec<u8>> {
    let mut header = [0_u8; 8];
    reader.read_exact(&mut header).map_err(|e| {
        if e.kind() == ErrorKind::TimedOut || e.kind() == ErrorKind::WouldBlock {
            CoreError::IoError(format!("transfer wire read timed out: {e}"))
        } else {
            CoreError::IoError(e.to_string())
        }
    })?;
    if &header[..4] != WIRE_FRAME_MAGIC {
        return Err(CoreError::ArtifactVerify("invalid transfer wire magic"));
    }
    let len = usize::try_from(u32::from_le_bytes([
        header[4], header[5], header[6], header[7],
    ]))
    .map_err(|_| CoreError::InvalidLayout("wire frame length conversion overflow"))?;
    if len > MAX_WIRE_FRAME_BYTES {
        return Err(CoreError::InvalidLayout(
            "wire frame exceeds maximum allowed size",
        ));
    }
    let mut buf = vec![0_u8; len];
    reader
        .read_exact(&mut buf)
        .map_err(|e| CoreError::IoError(e.to_string()))?;
    Ok(buf)
}

#[cfg(unix)]
fn read_slab_page_raw(
    path: &std::path::Path,
    offset: u64,
    dst: &mut [u8; SLAB_PAGE_SIZE],
) -> CoreResult<()> {
    use std::os::unix::fs::FileExt;
    let file = File::open(path).map_err(|e| CoreError::IoError(e.to_string()))?;
    file.read_exact_at(dst, offset)
        .map_err(|e| CoreError::IoError(e.to_string()))
}

#[cfg(not(unix))]
fn read_slab_page_raw(
    path: &std::path::Path,
    offset: u64,
    dst: &mut [u8; SLAB_PAGE_SIZE],
) -> CoreResult<()> {
    use std::io::{Seek, SeekFrom};
    let mut file = File::open(path).map_err(|e| CoreError::IoError(e.to_string()))?;
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| CoreError::IoError(e.to_string()))?;
    file.read_exact(dst)
        .map_err(|e| CoreError::IoError(e.to_string()))
}

fn build_slab_aad(
    slot_id: u64,
    key_version: u32,
    writer_gen: u64,
    boot_salt: &[u8; 16],
    branch: &BranchIdentity,
) -> Vec<u8> {
    let mut aad = Vec::with_capacity(144);
    aad.extend_from_slice(&SLAB_FORMAT_VERSION.to_le_bytes());
    aad.extend_from_slice(&slot_id.to_le_bytes());
    aad.extend_from_slice(&branch.domain.raw().to_le_bytes());
    aad.extend_from_slice(&key_version.to_le_bytes());
    aad.extend_from_slice(&writer_gen.to_le_bytes());
    aad.extend_from_slice(boot_salt);
    aad.extend_from_slice(&branch.artifact_digest_128);
    aad.extend_from_slice(&(branch.logical_start_token as u64).to_le_bytes());
    aad.extend_from_slice(&(branch.logical_end_token as u64).to_le_bytes());
    aad.extend_from_slice(&branch.parent_prefix_sha256);
    aad.extend_from_slice(&branch.current_tokens_sha256);
    aad
}

fn read_u32_le(src: &[u8], pos: &mut usize) -> Option<u32> {
    let end = pos.checked_add(4)?;
    let slice = src.get(*pos..end)?;
    *pos = end;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(src: &[u8], pos: &mut usize) -> Option<u64> {
    let end = pos.checked_add(8)?;
    let slice = src.get(*pos..end)?;
    *pos = end;
    Some(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_array<const N: usize>(src: &[u8], pos: &mut usize) -> Option<[u8; N]> {
    let end = pos.checked_add(N)?;
    let slice = src.get(*pos..end)?;
    *pos = end;
    let mut out = [0_u8; N];
    out.copy_from_slice(slice);
    Some(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::fs;
    use std::net::{IpAddr, Ipv4Addr};
    use std::num::NonZeroU64;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use tensvode_backend_event::{ControllableEventTracker, TicketIssuer};
    use tensvode_core_traits::EntropySource;
    use tensvode_core_types::{DeviceId, TokenId};

    struct TestEntropy(AtomicU64);

    impl TestEntropy {
        fn new(seed: u64) -> Self {
            Self(AtomicU64::new(seed))
        }
    }

    impl EntropySource for TestEntropy {
        fn fill_random_bytes(&self, dest: &mut [u8]) -> CoreResult<()> {
            let v = self.0.fetch_add(1, Ordering::Relaxed);
            for (i, b) in dest.iter_mut().enumerate() {
                *b = ((v >> ((i % 8) * 8)) as u8).wrapping_add((i as u8).wrapping_mul(29));
            }
            Ok(())
        }
    }

    fn make_page(seed: u8) -> [u8; SLAB_PAGE_SIZE] {
        let mut page = [0_u8; SLAB_PAGE_SIZE];
        for (i, b) in page.iter_mut().enumerate() {
            *b = seed.wrapping_add((i as u8).wrapping_mul(37));
        }
        page
    }

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tv_kv_pd_{}_{}_{}",
            label,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn loopback_ephemeral() -> SocketAddr {
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
    }

    #[test]
    fn prefill_to_decode_loopback_ciphertext_passthrough_with_producer_fence() {
        let dir = temp_dir("loopback_passthrough");
        let entropy = TestEntropy::new(0x1020_3040);
        let tracker = ControllableEventTracker::new();
        let dev = DeviceId(0);
        let q_compute = TimelineId {
            device: dev,
            generation: 1,
            queue: 0,
        };
        let q_d2h = TimelineId {
            device: dev,
            generation: 1,
            queue: 1,
        };
        let mut issuer = TicketIssuer::new(q_compute);
        let ticket0 = issuer.issue_next();
        let ticket1 = issuer.issue_next();

        let dom = IsolationDomainId::private_tenant(NonZeroU64::new(42).unwrap());
        let root_key = [0x6b; 32];

        // Prefill node encrypts two 4 KiB KV pages into EncryptedSlabStore.
        let mut prefill_slab = EncryptedSlabStore::open(&dir, 7, &entropy).unwrap();
        prefill_slab.register_domain_key(dom, 1, root_key);

        let branch0 = BranchIdentity::compute(dom, [0x1a; 16], 0, &[], &[TokenId(1), TokenId(2)]);
        let branch1 = BranchIdentity::compute(
            dom,
            [0x1a; 16],
            2,
            &[TokenId(1), TokenId(2)],
            &[TokenId(3), TokenId(4)],
        );
        let page0 = make_page(0x11);
        let page1 = make_page(0x22);

        prefill_slab
            .persist_page(
                "kv_blk_0", 1, &branch0, &page0, None, q_d2h, &tracker, &entropy,
            )
            .unwrap();
        prefill_slab
            .persist_page(
                "kv_blk_1", 1, &branch1, &page1, None, q_d2h, &tracker, &entropy,
            )
            .unwrap();

        // Read raw ciphertext packets directly from slab (zero intermediate plaintext).
        let pkt0 = EncryptedKvWirePacket::read_from_slab_store(&prefill_slab, "kv_blk_0")
            .unwrap()
            .unwrap();
        let pkt1 = EncryptedKvWirePacket::read_from_slab_store(&prefill_slab, "kv_blk_1")
            .unwrap()
            .unwrap();
        assert_ne!(pkt0.ciphertext, page0);
        assert_ne!(pkt1.ciphertext, page1);

        // Start ciphertext-passthrough TCP server on loopback.
        let server = EncryptedKvTransferServer::bind(loopback_ephemeral()).unwrap();
        let peer_addr = server.local_addr();

        // Prefill channel pushes encrypted pages with producer_ticket fences and updates directory.
        let mut channel = EncryptedKvTransferChannel::with_default_timeout();
        channel.client_mut().register_domain_key(dom, 1, root_key);

        let placement = ChunkPlacement {
            instance_id: "prefill-node-0".to_string(),
            incarnation: 1,
            peer_addr,
            tier: PlacementTier::EncryptedSlabSsd,
        };
        let pushed = channel
            .push_and_register(
                dom,
                &placement,
                &[
                    PushEncryptedPageRequest {
                        packet: pkt0,
                        producer_ticket: Some(ticket0),
                    },
                    PushEncryptedPageRequest {
                        packet: pkt1,
                        producer_ticket: Some(ticket1),
                    },
                ],
                q_d2h,
                &tracker,
            )
            .unwrap();
        assert_eq!(pushed, 2);

        // Verify producer_ticket device waits were recorded on d2h_queue before TCP transmit.
        let mut expected_cs = CompletionSet::new();
        expected_cs.insert_ticket(ticket0);
        expected_cs.insert_ticket(ticket1);
        assert!(tracker.queue_dominates(q_d2h, &expected_cs));
        assert_eq!(server.stored_packet_count().unwrap(), 2);

        // Decode node pulls via ChunkPlacementDirectory and decrypts exact 4 KiB plaintext.
        let results = channel
            .pull_via_directory(&[
                SlabReadRequest {
                    slot_locator: "kv_blk_0".to_string(),
                    expected_branch: branch0,
                },
                SlabReadRequest {
                    slot_locator: "kv_blk_1".to_string(),
                    expected_branch: branch1,
                },
            ])
            .unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0], PersistLookupResult::Hit(page0));
        assert_eq!(results[1], PersistLookupResult::Hit(page1));

        server.shutdown();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tampered_wire_ciphertext_wrong_branch_and_revoked_key_return_cache_miss() {
        let dir = temp_dir("tamper_and_branch");
        let entropy = TestEntropy::new(0x5060_7080);
        let tracker = ControllableEventTracker::new();
        let q_d2h = TimelineId {
            device: DeviceId(0),
            generation: 1,
            queue: 1,
        };
        let dom = IsolationDomainId::private_tenant(NonZeroU64::new(77).unwrap());
        let root_key = [0x9c; 32];

        let mut prefill_slab = EncryptedSlabStore::open(&dir, 3, &entropy).unwrap();
        prefill_slab.register_domain_key(dom, 1, root_key);

        let parent_a = [TokenId(10), TokenId(20)];
        let parent_b = [TokenId(10), TokenId(99)];
        let block = [TokenId(30), TokenId(40)];
        let branch_a = BranchIdentity::compute(dom, [0xbc; 16], 2, &parent_a, &block);
        let branch_b = BranchIdentity::compute(dom, [0xbc; 16], 2, &parent_b, &block);
        let page = make_page(0x55);

        prefill_slab
            .persist_page(
                "slot_a", 1, &branch_a, &page, None, q_d2h, &tracker, &entropy,
            )
            .unwrap();

        let original_pkt = EncryptedKvWirePacket::read_from_slab_store(&prefill_slab, "slot_a")
            .unwrap()
            .unwrap();

        let server = EncryptedKvTransferServer::bind(loopback_ephemeral()).unwrap();
        server.store_packet(original_pkt.clone()).unwrap();

        let mut decode_client = EncryptedKvTransferClient::with_default_timeout();
        decode_client.register_domain_key(dom, 1, root_key);

        // 1. Valid pull with exact branch_a succeeds.
        let ok_res = decode_client
            .pull_and_verify_pages(
                server.local_addr(),
                &[SlabReadRequest {
                    slot_locator: "slot_a".to_string(),
                    expected_branch: branch_a.clone(),
                }],
            )
            .unwrap();
        assert_eq!(ok_res, vec![PersistLookupResult::Hit(page)]);

        // 2. Requesting with wrong BranchIdentity returns CacheMiss deterministically.
        let wrong_branch_res = decode_client
            .pull_and_verify_pages(
                server.local_addr(),
                &[SlabReadRequest {
                    slot_locator: "slot_a".to_string(),
                    expected_branch: branch_b,
                }],
            )
            .unwrap();
        assert_eq!(wrong_branch_res.len(), 1);
        assert!(matches!(
            wrong_branch_res[0],
            PersistLookupResult::CacheMiss(_)
        ));

        // 3. Tampering 1 byte of wire ciphertext deterministically fails AEAD -> CacheMiss.
        let mut tampered_pkt = original_pkt.clone();
        tampered_pkt.ciphertext[2048] ^= 0x01;
        server.store_packet(tampered_pkt).unwrap();

        let tampered_res = decode_client
            .pull_and_verify_pages(
                server.local_addr(),
                &[SlabReadRequest {
                    slot_locator: "slot_a".to_string(),
                    expected_branch: branch_a.clone(),
                }],
            )
            .unwrap();
        assert_eq!(tampered_res.len(), 1);
        assert!(matches!(tampered_res[0], PersistLookupResult::CacheMiss(_)));

        // 4. Restore valid ciphertext, revoke key on Decode client -> CacheMiss.
        server.store_packet(original_pkt).unwrap();
        decode_client.revoke_key_version(dom, 1);

        let revoked_res = decode_client
            .pull_and_verify_pages(
                server.local_addr(),
                &[SlabReadRequest {
                    slot_locator: "slot_a".to_string(),
                    expected_branch: branch_a,
                }],
            )
            .unwrap();
        assert_eq!(revoked_res.len(), 1);
        assert!(matches!(revoked_res[0], PersistLookupResult::CacheMiss(_)));

        server.shutdown();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn chunk_placement_directory_enforces_domain_isolation_and_incarnation_monotonicity() {
        let mut dir = ChunkPlacementDirectory::new();
        let dom_a = IsolationDomainId::private_tenant(NonZeroU64::new(100).unwrap());
        let dom_b = IsolationDomainId::private_tenant(NonZeroU64::new(200).unwrap());

        let addr1 = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 9001);
        let addr2 = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 9002);
        let addr3 = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 9003);

        let p1 = ChunkPlacement {
            instance_id: "prefill-a".to_string(),
            incarnation: 5,
            peer_addr: addr1,
            tier: PlacementTier::GpuHbm,
        };
        assert!(dir.register_or_update(dom_a, "shared_slot", p1.clone()));
        assert_eq!(dir.lookup(dom_a, "shared_slot"), Some(&p1));

        // Domain isolation: dom_b cannot see dom_a's placement at the same slot_locator.
        assert_eq!(dir.lookup(dom_b, "shared_slot"), None);

        // Stale or equal incarnation updates must be rejected.
        let stale = ChunkPlacement {
            instance_id: "prefill-old".to_string(),
            incarnation: 4,
            peer_addr: addr2,
            tier: PlacementTier::HostDram,
        };
        let equal = ChunkPlacement {
            instance_id: "prefill-dup".to_string(),
            incarnation: 5,
            peer_addr: addr2,
            tier: PlacementTier::HostDram,
        };
        assert!(!dir.register_or_update(dom_a, "shared_slot", stale));
        assert!(!dir.register_or_update(dom_a, "shared_slot", equal));
        assert_eq!(dir.lookup(dom_a, "shared_slot"), Some(&p1));

        // Strictly newer incarnation succeeds.
        let newer = ChunkPlacement {
            instance_id: "prefill-b".to_string(),
            incarnation: 6,
            peer_addr: addr3,
            tier: PlacementTier::EncryptedSlabSsd,
        };
        assert!(dir.register_or_update(dom_a, "shared_slot", newer.clone()));
        assert_eq!(dir.lookup(dom_a, "shared_slot"), Some(&newer));
        assert_eq!(dir.lookup_if_fresh(dom_a, "shared_slot", 6), Some(&newer));
        assert_eq!(dir.lookup_if_fresh(dom_a, "shared_slot", 7), None);

        // Registering same slot_locator under dom_b is completely independent.
        let dom_b_placement = ChunkPlacement {
            instance_id: "prefill-tenant-b".to_string(),
            incarnation: 1,
            peer_addr: addr2,
            tier: PlacementTier::RemotePeer,
        };
        assert!(dir.register_or_update(dom_b, "shared_slot", dom_b_placement.clone()));
        assert_eq!(dir.len(), 2);
        assert_eq!(dir.lookup(dom_a, "shared_slot"), Some(&newer));
        assert_eq!(dir.lookup(dom_b, "shared_slot"), Some(&dom_b_placement));

        // Stale eviction respects incarnation threshold.
        assert!(!dir.evict_if_stale(dom_a, "shared_slot", 5));
        assert!(dir.evict_if_stale(dom_a, "shared_slot", 6));
        assert_eq!(dir.lookup(dom_a, "shared_slot"), None);
        assert_eq!(dir.lookup(dom_b, "shared_slot"), Some(&dom_b_placement));
    }
}
