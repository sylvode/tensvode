//! Non-prefix RAG chunk reuse planner (`CacheBlendPlanner`) with strict whole-chunk
//! cryptographic verification enforcement and mandatory hybrid-recurrent fallback.

use tensvode_core_error::{CoreError, CoreResult};

/// Configuration governing selective KV recomputation for non-prefix RAG chunks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CacheBlendConfig {
    /// Fraction of reused tokens selected for Layer 2..L recomputation (e.g., `0.15`).
    pub recompute_ratio: f32,
    /// When `true`, any cached chunk with at least one missing or unverified 4 KiB encrypted
    /// sub-page is downgraded in full to recompute rather than partially reused.
    pub whole_chunk_strict: bool,
}

impl Default for CacheBlendConfig {
    fn default() -> Self {
        Self {
            recompute_ratio: 0.15,
            whole_chunk_strict: true,
        }
    }
}

/// Cache lookup and integrity verification outcome for a single RAG document chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RagChunkCacheStatus {
    Cached {
        old_start_pos: usize,
        new_start_pos: usize,
        token_len: usize,
        all_4k_pages_verified: bool,
    },
    Miss {
        new_start_pos: usize,
        token_len: usize,
    },
}

/// Reusable cached RAG chunk scheduled for relative delta-RoPE alignment and HKVD blending.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReusableBlendChunk {
    pub chunk_index: usize,
    pub old_start_pos: usize,
    pub new_start_pos: usize,
    pub token_len: usize,
    pub delta_pos: i32,
}

/// RAG chunk scheduled for full prefill recomputation (either a cache miss or a strict
/// downgrade due to incomplete/unverified 4 KiB sub-pages).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecomputeBlendChunk {
    pub chunk_index: usize,
    pub new_start_pos: usize,
    pub token_len: usize,
    pub downgraded_from_unverified: bool,
}

/// Execution plan produced by [`CacheBlendPlanner::plan_rag_blend`].
#[derive(Clone, Debug, PartialEq)]
pub enum CacheBlendPlan {
    /// Mandatory full-prefill fallback used for hybrid recurrent models to guarantee
    /// recurrent state integrity.
    FullRecomputeFallback,
    /// Selective recomputation plan for pure-attention models.
    SelectiveBlend {
        reusable_chunks: Vec<ReusableBlendChunk>,
        recompute_chunks: Vec<RecomputeBlendChunk>,
        chunk_boundary_anchors: Vec<usize>,
        total_tokens: usize,
        reused_tokens: usize,
        downgraded_chunks: usize,
        recompute_ratio: f32,
        theoretical_flops_savings_ratio: f32,
    },
}

/// Plans selective KV blending across reordered or non-prefix RAG chunks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CacheBlendPlanner {
    config: CacheBlendConfig,
}

impl CacheBlendPlanner {
    /// Creates a new planner after validating `config.recompute_ratio` is finite in `[0.0, 1.0]`.
    pub fn new(config: CacheBlendConfig) -> CoreResult<Self> {
        if !config.recompute_ratio.is_finite() || !(0.0..=1.0).contains(&config.recompute_ratio) {
            return Err(CoreError::Config(
                "CacheBlendConfig::recompute_ratio must be finite and within [0.0, 1.0]",
            ));
        }
        Ok(Self { config })
    }

    /// Returns the active [`CacheBlendConfig`].
    #[must_use]
    pub const fn config(&self) -> CacheBlendConfig {
        self.config
    }

    /// Produces a [`CacheBlendPlan`] for a sequence of RAG chunks.
    ///
    /// - If `has_recurrent_layers` is `true`, immediately returns
    ///   [`CacheBlendPlan::FullRecomputeFallback`].
    /// - Under `whole_chunk_strict`, any `Cached` chunk with `all_4k_pages_verified == false`
    ///   is downgraded in full to recompute.
    /// - Computes exact `delta_pos = new_start_pos - old_start_pos` for each reusable chunk,
    ///   collects sorted deduplicated chunk-boundary anchor positions, and estimates the
    ///   theoretical prefill FLOPs savings ratio.
    pub fn plan_rag_blend(
        &self,
        chunks: &[RagChunkCacheStatus],
        has_recurrent_layers: bool,
    ) -> CoreResult<CacheBlendPlan> {
        if has_recurrent_layers {
            return Ok(CacheBlendPlan::FullRecomputeFallback);
        }

        let mut reusable_chunks = Vec::new();
        let mut recompute_chunks = Vec::new();
        let mut chunk_boundary_anchors = Vec::with_capacity(chunks.len());
        let mut total_tokens: usize = 0;
        let mut reused_tokens: usize = 0;
        let mut downgraded_chunks: usize = 0;

        for (chunk_index, &status) in chunks.iter().enumerate() {
            match status {
                RagChunkCacheStatus::Cached {
                    old_start_pos,
                    new_start_pos,
                    token_len,
                    all_4k_pages_verified,
                } => {
                    total_tokens =
                        total_tokens
                            .checked_add(token_len)
                            .ok_or(CoreError::InvalidLayout(
                                "CacheBlendPlanner total_tokens overflow",
                            ))?;
                    if token_len > 0 {
                        chunk_boundary_anchors.push(new_start_pos);
                    }
                    if self.config.whole_chunk_strict && !all_4k_pages_verified {
                        downgraded_chunks += 1;
                        recompute_chunks.push(RecomputeBlendChunk {
                            chunk_index,
                            new_start_pos,
                            token_len,
                            downgraded_from_unverified: true,
                        });
                    } else {
                        let new_i64 = i64::try_from(new_start_pos).map_err(|_| {
                            CoreError::InvalidLayout("new_start_pos exceeds i64 range")
                        })?;
                        let old_i64 = i64::try_from(old_start_pos).map_err(|_| {
                            CoreError::InvalidLayout("old_start_pos exceeds i64 range")
                        })?;
                        let delta_i64 = new_i64
                            .checked_sub(old_i64)
                            .ok_or(CoreError::InvalidLayout("delta_pos subtraction overflow"))?;
                        let delta_pos = i32::try_from(delta_i64)
                            .map_err(|_| CoreError::InvalidLayout("delta_pos exceeds i32 range"))?;

                        reused_tokens = reused_tokens.checked_add(token_len).ok_or(
                            CoreError::InvalidLayout("CacheBlendPlanner reused_tokens overflow"),
                        )?;
                        reusable_chunks.push(ReusableBlendChunk {
                            chunk_index,
                            old_start_pos,
                            new_start_pos,
                            token_len,
                            delta_pos,
                        });
                    }
                }
                RagChunkCacheStatus::Miss {
                    new_start_pos,
                    token_len,
                } => {
                    total_tokens =
                        total_tokens
                            .checked_add(token_len)
                            .ok_or(CoreError::InvalidLayout(
                                "CacheBlendPlanner total_tokens overflow",
                            ))?;
                    if token_len > 0 {
                        chunk_boundary_anchors.push(new_start_pos);
                    }
                    recompute_chunks.push(RecomputeBlendChunk {
                        chunk_index,
                        new_start_pos,
                        token_len,
                        downgraded_from_unverified: false,
                    });
                }
            }
        }

        chunk_boundary_anchors.sort_unstable();
        chunk_boundary_anchors.dedup();

        let theoretical_flops_savings_ratio = if total_tokens == 0 {
            0.0_f32
        } else {
            let saved = (reused_tokens as f64) * (1.0_f64 - f64::from(self.config.recompute_ratio));
            (saved / (total_tokens as f64)).clamp(0.0, 1.0) as f32
        };

        Ok(CacheBlendPlan::SelectiveBlend {
            reusable_chunks,
            recompute_chunks,
            chunk_boundary_anchors,
            total_tokens,
            reused_tokens,
            downgraded_chunks,
            recompute_ratio: self.config.recompute_ratio,
            theoretical_flops_savings_ratio,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn planner_returns_full_recompute_fallback_for_hybrid_recurrent_models() {
        let planner = CacheBlendPlanner::new(CacheBlendConfig::default()).unwrap();
        let chunks = [
            RagChunkCacheStatus::Cached {
                old_start_pos: 256,
                new_start_pos: 512,
                token_len: 256,
                all_4k_pages_verified: true,
            },
            RagChunkCacheStatus::Cached {
                old_start_pos: 768,
                new_start_pos: 256,
                token_len: 256,
                all_4k_pages_verified: true,
            },
        ];

        let plan = planner.plan_rag_blend(&chunks, true).unwrap();
        assert_eq!(plan, CacheBlendPlan::FullRecomputeFallback);
    }

    #[test]
    fn planner_downgrades_unverified_chunks_under_whole_chunk_strict() {
        let strict_planner = CacheBlendPlanner::new(CacheBlendConfig {
            recompute_ratio: 0.15,
            whole_chunk_strict: true,
        })
        .unwrap();

        let chunks = [
            RagChunkCacheStatus::Cached {
                old_start_pos: 0,
                new_start_pos: 0,
                token_len: 256,
                all_4k_pages_verified: true,
            },
            RagChunkCacheStatus::Cached {
                old_start_pos: 512,
                new_start_pos: 256,
                token_len: 256,
                all_4k_pages_verified: false,
            },
            RagChunkCacheStatus::Miss {
                new_start_pos: 512,
                token_len: 256,
            },
            RagChunkCacheStatus::Cached {
                old_start_pos: 256,
                new_start_pos: 768,
                token_len: 256,
                all_4k_pages_verified: true,
            },
        ];

        let plan = strict_planner.plan_rag_blend(&chunks, false).unwrap();
        match plan {
            CacheBlendPlan::SelectiveBlend {
                reusable_chunks,
                recompute_chunks,
                chunk_boundary_anchors,
                total_tokens,
                reused_tokens,
                downgraded_chunks,
                recompute_ratio,
                theoretical_flops_savings_ratio,
            } => {
                assert_eq!(total_tokens, 1024);
                assert_eq!(reused_tokens, 512);
                assert_eq!(downgraded_chunks, 1);
                assert_eq!(recompute_ratio, 0.15);
                assert_eq!(chunk_boundary_anchors, vec![0, 256, 512, 768]);

                assert_eq!(reusable_chunks.len(), 2);
                assert_eq!(reusable_chunks[0].chunk_index, 0);
                assert_eq!(reusable_chunks[0].delta_pos, 0);
                assert_eq!(reusable_chunks[1].chunk_index, 3);
                assert_eq!(reusable_chunks[1].delta_pos, 512);

                assert_eq!(recompute_chunks.len(), 2);
                assert_eq!(recompute_chunks[0].chunk_index, 1);
                assert!(recompute_chunks[0].downgraded_from_unverified);
                assert_eq!(recompute_chunks[1].chunk_index, 2);
                assert!(!recompute_chunks[1].downgraded_from_unverified);

                // 512/1024 reused * (1 - 0.15) = 0.425
                assert!((theoretical_flops_savings_ratio - 0.425).abs() < 1e-6);
            }
            CacheBlendPlan::FullRecomputeFallback => {
                panic!("pure-attention model must produce SelectiveBlend");
            }
        }
    }

    #[test]
    fn planner_computes_signed_delta_pos_for_reordered_rag_chunks() {
        let planner = CacheBlendPlanner::new(CacheBlendConfig {
            recompute_ratio: 0.15,
            whole_chunk_strict: true,
        })
        .unwrap();

        // Doc B (originally at 1024) moved earlier to 256 -> delta_pos = -768.
        // Doc A (originally at 256) moved later to 768 -> delta_pos = +512.
        let chunks = [
            RagChunkCacheStatus::Cached {
                old_start_pos: 1024,
                new_start_pos: 256,
                token_len: 512,
                all_4k_pages_verified: true,
            },
            RagChunkCacheStatus::Cached {
                old_start_pos: 256,
                new_start_pos: 768,
                token_len: 512,
                all_4k_pages_verified: true,
            },
        ];

        let plan = planner.plan_rag_blend(&chunks, false).unwrap();
        match plan {
            CacheBlendPlan::SelectiveBlend {
                reusable_chunks,
                recompute_chunks,
                chunk_boundary_anchors,
                total_tokens,
                reused_tokens,
                downgraded_chunks,
                theoretical_flops_savings_ratio,
                ..
            } => {
                assert_eq!(total_tokens, 1024);
                assert_eq!(reused_tokens, 1024);
                assert_eq!(downgraded_chunks, 0);
                assert!(recompute_chunks.is_empty());
                assert_eq!(chunk_boundary_anchors, vec![256, 768]);
                assert_eq!(reusable_chunks.len(), 2);
                assert_eq!(reusable_chunks[0].delta_pos, -768);
                assert_eq!(reusable_chunks[1].delta_pos, 512);
                assert!((theoretical_flops_savings_ratio - 0.85).abs() < 1e-6);
            }
            CacheBlendPlan::FullRecomputeFallback => {
                panic!("pure-attention model must produce SelectiveBlend");
            }
        }
    }

    #[test]
    fn planner_rejects_invalid_recompute_ratio() {
        assert!(
            CacheBlendPlanner::new(CacheBlendConfig {
                recompute_ratio: -0.05,
                whole_chunk_strict: true,
            })
            .is_err()
        );
        assert!(
            CacheBlendPlanner::new(CacheBlendConfig {
                recompute_ratio: 1.25,
                whole_chunk_strict: true,
            })
            .is_err()
        );
        assert!(
            CacheBlendPlanner::new(CacheBlendConfig {
                recompute_ratio: f32::NAN,
                whole_chunk_strict: true,
            })
            .is_err()
        );
    }
}
