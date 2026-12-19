//! Non-Metal / non-Apple compilation stubs for `MetalResidentInkling2Session`
//! and `Inkling2PrefixCheckpoint`.

use crate::metal_inkling2_dspark::MetalInkling2DsparkDrafter;

use super::{
    Ink2SlotRouterTrace, Inkling2HeaderUpload, Inkling2LayerUpload, Inkling2ModelUpload,
    validate_header, validate_upload,
};

/// Stub checkpoint for non-macOS or non-`metal`-feature builds.
pub struct Inkling2PrefixCheckpoint;

impl Inkling2PrefixCheckpoint {
    #[must_use]
    pub const fn pos(&self) -> usize {
        0
    }
}

/// Stub for non-macOS or non-`metal`-feature builds.
pub struct MetalResidentInkling2Session;

impl MetalResidentInkling2Session {
    pub fn new(upload: Inkling2ModelUpload) -> Result<Self, String> {
        validate_upload(&upload)?;
        Err("MetalResidentInkling2Session requires macOS/iOS with feature = \"metal\"".to_string())
    }

    pub fn new_streaming<F>(header: Inkling2HeaderUpload, _load_layer: F) -> Result<Self, String>
    where
        F: FnMut(usize) -> Result<Inkling2LayerUpload, String>,
    {
        validate_header(&header.config, header.loop_layers.len())?;
        Err("MetalResidentInkling2Session requires feature = \"metal\"".to_string())
    }

    pub fn reset_state(&mut self) {}

    #[must_use]
    pub fn seq_pos(&self) -> usize {
        0
    }

    pub fn prefill_tokens_batch(&mut self, _token_ids: &[u32]) -> Result<(), String> {
        Err("MetalResidentInkling2Session requires feature = \"metal\"".to_string())
    }

    #[must_use]
    pub fn prefill_tile_size(&self) -> usize {
        8
    }

    pub fn warmup_prefill_state(&mut self) -> Result<(), String> {
        Ok(())
    }

    #[must_use]
    pub fn last_verify_gpu_ms(&self) -> f64 {
        0.0
    }

    pub fn prefill_tile(&mut self, _token_ids: &[u32], _taps: bool) -> Result<(), String> {
        Err("MetalResidentInkling2Session requires feature = \"metal\"".to_string())
    }

    pub fn save_prefix_checkpoint(
        &self,
        _dst: &mut Option<Inkling2PrefixCheckpoint>,
        _drafter: Option<&MetalInkling2DsparkDrafter>,
    ) -> Result<(), String> {
        Err("MetalResidentInkling2Session requires feature = \"metal\"".to_string())
    }

    pub fn restore_prefix_checkpoint(
        &mut self,
        _ckpt: &Inkling2PrefixCheckpoint,
        _drafter: Option<&mut MetalInkling2DsparkDrafter>,
    ) -> Result<usize, String> {
        Err("MetalResidentInkling2Session requires feature = \"metal\"".to_string())
    }

    pub fn apply_expert_keep_mask(
        &mut self,
        _layer_keep_masks: &std::collections::BTreeMap<usize, Vec<usize>>,
    ) -> Result<(), String> {
        Err("MetalResidentInkling2Session requires feature = \"metal\"".to_string())
    }

    pub fn step_token_router_trace(
        &mut self,
        _token_id: u32,
    ) -> Result<Vec<Ink2SlotRouterTrace>, String> {
        Err("MetalResidentInkling2Session requires feature = \"metal\"".to_string())
    }

    pub fn step_token_argmax(&mut self, _token_id: u32) -> Result<u32, String> {
        Err("MetalResidentInkling2Session requires feature = \"metal\"".to_string())
    }

    pub fn step_token_logits(&mut self, _token_id: u32) -> Result<Vec<f32>, String> {
        Err("MetalResidentInkling2Session requires feature = \"metal\"".to_string())
    }

    pub fn step_token_logits_and_hidden(
        &mut self,
        _token_id: u32,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        Err("MetalResidentInkling2Session requires feature = \"metal\"".to_string())
    }

    pub fn step_token_loop1_hidden_no_lm_head(
        &mut self,
        _token_id: u32,
    ) -> Result<Vec<f32>, String> {
        Err("MetalResidentInkling2Session requires feature = \"metal\"".to_string())
    }

    pub fn prefill_loop1_tokens_batch_and_hidden(
        &mut self,
        _token_ids: &[u32],
    ) -> Result<Vec<f32>, String> {
        Err("MetalResidentInkling2Session requires feature = \"metal\"".to_string())
    }

    pub fn set_pass1_to_pass2_writeback(
        &mut self,
        _gate_scalar: f32,
        _delta: &[f32],
    ) -> Result<(), String> {
        Err("MetalResidentInkling2Session requires feature = \"metal\"".to_string())
    }

    pub fn verify_tokens_batch(
        &mut self,
        _token_ids: &[u32],
        _compute_argmax: bool,
        _capture_taps: bool,
    ) -> Result<Vec<u32>, String> {
        Err("MetalResidentInkling2Session requires feature = \"metal\"".to_string())
    }

    pub fn commit_verified_batch(&mut self, _accepted: usize) -> Result<(), String> {
        Err("MetalResidentInkling2Session requires feature = \"metal\"".to_string())
    }

    #[must_use]
    pub fn captured_taps_f32(&self, _n_tokens: usize) -> &[f32] {
        &[]
    }
}
