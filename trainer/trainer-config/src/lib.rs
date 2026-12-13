//! `tensvode-trainer-config` — End-to-end training, mixed-precision, gradient accumulation,
//! and static range validation schema.

use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult};

#[derive(Clone, Debug, PartialEq)]
pub struct TrainerConfig {
    pub master_seed: u64,
    pub total_steps: u64,
    pub warmup_steps: u64,
    pub peak_lr: f64,
    pub min_lr: f64,
    pub max_grad_norm: f64,
    pub weight_decay: f64,
    pub compute_dtype: DType,
    pub per_rank_batch_size: usize,
}

impl Default for TrainerConfig {
    fn default() -> Self {
        Self {
            master_seed: 0x5456_2026_0016,
            total_steps: 50,
            warmup_steps: 5,
            peak_lr: 3e-3,
            min_lr: 3e-4,
            max_grad_norm: 1.0,
            weight_decay: 0.01,
            compute_dtype: DType::FP32,
            per_rank_batch_size: 4,
        }
    }
}

impl TrainerConfig {
    pub fn validate(&self) -> CoreResult<()> {
        if self.total_steps == 0 {
            return Err(CoreError::Config("TrainerConfig total_steps must be >= 1"));
        }
        if self.warmup_steps > self.total_steps {
            return Err(CoreError::Config(
                "TrainerConfig warmup_steps cannot exceed total_steps",
            ));
        }
        if !self.peak_lr.is_finite()
            || !self.min_lr.is_finite()
            || self.peak_lr <= 0.0
            || self.min_lr < 0.0
            || self.min_lr > self.peak_lr
        {
            return Err(CoreError::Config(
                "TrainerConfig requires 0 <= min_lr <= peak_lr with peak_lr > 0",
            ));
        }
        if !self.max_grad_norm.is_finite() || self.max_grad_norm <= 0.0 {
            return Err(CoreError::Config(
                "TrainerConfig max_grad_norm must be finite and > 0",
            ));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(CoreError::Config(
                "TrainerConfig weight_decay must be finite and >= 0",
            ));
        }
        if self.per_rank_batch_size == 0 {
            return Err(CoreError::Config(
                "TrainerConfig per_rank_batch_size must be >= 1",
            ));
        }
        if !matches!(self.compute_dtype, DType::FP32 | DType::BF16 | DType::FP16) {
            return Err(CoreError::Config(
                "TrainerConfig compute_dtype must be FP32, BF16, or FP16",
            ));
        }
        Ok(())
    }

    pub fn from_key_value_text(text: &str) -> CoreResult<Self> {
        let mut cfg = Self::default();
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let Some((k, v)) = trimmed.split_once('=') else {
                return Err(CoreError::Config("invalid key=value in TrainerConfig"));
            };
            let val = v.trim();
            match k.trim() {
                "master_seed" => {
                    cfg.master_seed = val
                        .parse()
                        .map_err(|_| CoreError::Config("bad master_seed"))?;
                }
                "total_steps" => {
                    cfg.total_steps = val
                        .parse()
                        .map_err(|_| CoreError::Config("bad total_steps"))?;
                }
                "warmup_steps" => {
                    cfg.warmup_steps = val
                        .parse()
                        .map_err(|_| CoreError::Config("bad warmup_steps"))?;
                }
                "peak_lr" => {
                    cfg.peak_lr = val.parse().map_err(|_| CoreError::Config("bad peak_lr"))?;
                }
                "min_lr" => {
                    cfg.min_lr = val.parse().map_err(|_| CoreError::Config("bad min_lr"))?;
                }
                "max_grad_norm" => {
                    cfg.max_grad_norm = val
                        .parse()
                        .map_err(|_| CoreError::Config("bad max_grad_norm"))?;
                }
                "weight_decay" => {
                    cfg.weight_decay = val
                        .parse()
                        .map_err(|_| CoreError::Config("bad weight_decay"))?;
                }
                "per_rank_batch_size" => {
                    cfg.per_rank_batch_size = val
                        .parse()
                        .map_err(|_| CoreError::Config("bad per_rank_batch_size"))?;
                }
                "compute_dtype" => {
                    cfg.compute_dtype = match val {
                        "FP32" | "fp32" => DType::FP32,
                        "BF16" | "bf16" => DType::BF16,
                        "FP16" | "fp16" => DType::FP16,
                        _ => return Err(CoreError::Config("unsupported compute_dtype")),
                    };
                }
                _ => return Err(CoreError::Config("unknown key in TrainerConfig")),
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_validates_trainer_config_bounds() {
        let cfg = TrainerConfig::from_key_value_text(
            "total_steps = 100\nwarmup_steps = 10\npeak_lr = 0.001\nmin_lr = 0.0001\ncompute_dtype = BF16\n",
        )
        .unwrap();
        assert_eq!(cfg.total_steps, 100);
        assert_eq!(cfg.compute_dtype, DType::BF16);

        assert!(
            TrainerConfig::from_key_value_text("total_steps = 5\nwarmup_steps = 10\n").is_err()
        );
    }
}
