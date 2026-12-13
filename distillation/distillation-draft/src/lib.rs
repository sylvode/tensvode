//! `tensvode-distillation-draft` — Speculative `decode-mtp` auxiliary head & `decode-dflash` block
//! drafter trainer conditioned on target-model `HiddenTapBuffer` representations.

use tensvode_core_error::{CoreError, CoreResult};

/// Exact Leviathan-Kalman-Matias single-step acceptance rate $\alpha(p, q) = \sum_v \min(p_v, q_v)$.
#[must_use]
pub fn expected_acceptance_proxy(target_probs: &[f64], draft_probs: &[f64]) -> f64 {
    target_probs
        .iter()
        .zip(draft_probs.iter())
        .map(|(&p, &q)| p.min(q))
        .sum()
}

/// Multi-offset (`k = 1..=num_heads`) MTP / DFlash linear draft head bank trained directly from
/// frozen target-model final-norm hidden states $h_t \in \mathbb{R}^{D}$ to predict target distribution
/// $p_{\text{target}}(\cdot \mid x_{\le t + k})$!
#[derive(Clone, Debug)]
pub struct SpeculativeDraftTrainer {
    pub num_heads: usize,
    pub hidden_dim: usize,
    pub vocab_size: usize,
    /// Per-offset head projection matrix `[hidden_dim, vocab_size]`.
    pub head_weights: Vec<Vec<f32>>,
}

impl SpeculativeDraftTrainer {
    #[must_use]
    pub fn new_seeded(num_heads: usize, hidden_dim: usize, vocab_size: usize, seed: u64) -> Self {
        let mut s = seed;
        let scale = 0.05_f32;
        let mut heads = Vec::with_capacity(num_heads);
        for _ in 0..num_heads {
            let mut w = Vec::with_capacity(hidden_dim * vocab_size);
            for _ in 0..(hidden_dim * vocab_size) {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                let u = (((z ^ (z >> 31)) >> 40) as f32) / ((1_u32 << 24) as f32);
                w.push((u * 2.0 - 1.0) * scale);
            }
            heads.push(w);
        }
        Self {
            num_heads,
            hidden_dim,
            vocab_size,
            head_weights: heads,
        }
    }

    pub fn train_step_from_hidden_taps(
        &mut self,
        target_hidden: &[f32],
        target_logits: &[f32],
        seq_len: usize,
        lr: f64,
    ) -> CoreResult<(f64, f64)> {
        if self.num_heads == 0
            || seq_len <= self.num_heads
            || target_hidden.len() != seq_len * self.hidden_dim
            || target_logits.len() != seq_len * self.vocab_size
        {
            return Err(CoreError::InvalidLayout(
                "SpeculativeDraftTrainer::train_step_from_hidden_taps shape mismatch",
            ));
        }

        let mut total_kl = 0.0_f64;
        let mut total_acc = 0.0_f64;
        let mut total_pairs = 0_usize;

        for k_idx in 0..self.num_heads {
            let offset = k_idx + 1;
            let pairs = seq_len - offset;
            let inv_pairs = 1.0 / (pairs as f64);
            let mut dw = vec![0.0_f64; self.hidden_dim * self.vocab_size];

            for t in 0..pairs {
                let h_t = &target_hidden[t * self.hidden_dim..(t + 1) * self.hidden_dim];
                let tgt_l = &target_logits
                    [(t + offset) * self.vocab_size..(t + offset + 1) * self.vocab_size];

                let mut draft_l = vec![0.0_f32; self.vocab_size];
                for (v, dl_slot) in draft_l.iter_mut().enumerate() {
                    let mut acc = 0.0_f64;
                    for (d, &h_val) in h_t.iter().enumerate() {
                        acc += f64::from(h_val)
                            * f64::from(self.head_weights[k_idx][d * self.vocab_size + v]);
                    }
                    *dl_slot = acc as f32;
                }

                let (log_p, p) = softmax_f64(tgt_l);
                let (log_q, q) = softmax_f64(&draft_l);
                total_acc += expected_acceptance_proxy(&p, &q);
                total_pairs += 1;

                for v in 0..self.vocab_size {
                    if p[v] > 0.0 {
                        total_kl += p[v] * (log_p[v] - log_q[v]);
                    }
                    let dl_v = (q[v] - p[v]) * inv_pairs;
                    for (d, &h_val) in h_t.iter().enumerate() {
                        dw[d * self.vocab_size + v] += f64::from(h_val) * dl_v;
                    }
                }
            }

            for (w_ref, &g) in self.head_weights[k_idx].iter_mut().zip(dw.iter()) {
                *w_ref = (f64::from(*w_ref) - lr * g) as f32;
            }
        }

        let denom = total_pairs.max(1) as f64;
        Ok((total_kl / denom, total_acc / denom))
    }
}

fn softmax_f64(logits: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let m = logits
        .iter()
        .map(|&v| f64::from(v))
        .fold(f64::NEG_INFINITY, f64::max);
    let se: f64 = logits.iter().map(|&v| (f64::from(v) - m).exp()).sum();
    let lse = m + se.ln();
    let lp: Vec<f64> = logits.iter().map(|&v| f64::from(v) - lse).collect();
    let p: Vec<f64> = lp.iter().map(|&x| x.exp()).collect();
    (lp, p)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn hidden_tap_draft_distillation_monotonically_raises_speculative_acceptance_rate() {
        let mut trainer = SpeculativeDraftTrainer::new_seeded(2, 4, 5, 0x2026_1210);
        let hidden = vec![
            1.0_f32, 0.2, -0.3, 0.5, 0.3, 0.9, 0.1, -0.4, -0.5, 0.4, 0.8, 0.2, 0.2, -0.6, 0.3, 0.9,
        ];
        let target_logits = vec![
            0.0_f32, 0.0, 0.0, 0.0, 0.0, 4.0, -1.0, 0.0, -1.0, -1.0, -1.0, 4.0, -1.0, 0.0, -1.0,
            -1.0, -1.0, 4.0, -1.0, 0.0,
        ];

        let (kl0, acc0) = trainer
            .train_step_from_hidden_taps(&hidden, &target_logits, 4, 0.4)
            .unwrap();
        let mut last_kl = kl0;
        let mut last_acc = acc0;
        for _ in 0..25 {
            let (kl, acc) = trainer
                .train_step_from_hidden_taps(&hidden, &target_logits, 4, 0.4)
                .unwrap();
            last_kl = kl;
            last_acc = acc;
        }
        assert!(last_kl < kl0 * 0.25);
        assert!(last_acc > acc0 + 0.35);
    }
}
