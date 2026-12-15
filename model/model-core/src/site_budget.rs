//! Unified execution site parser (`ExecutionSiteSpec`) and pre-execution byte quota planner
//! (`TapBudgetPlanner`) enforcing zero readback when disabled and fail-closed budget/missing
//! checks before capture or commit (`A1.07`).

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_dtype::DType;
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};

/// Device-side token selection mode applied before host readback (`A1.07`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TokenSelector {
    All,
    LastValid,
    Range { start: usize, end: usize },
    MaskedMean,
}

impl TokenSelector {
    /// Returns the number of reduced rows emitted after token selection/pooling, validating bounds.
    pub fn selected_rows(self, seq_len: usize, valid_tokens: usize) -> CoreResult<usize> {
        if seq_len == 0 {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                "",
                None,
                Some("seq_len".to_string()),
                "seq_len >= 1",
                "0",
                "provide a non-empty token sequence when planning tap capture",
            )));
        }
        if valid_tokens > seq_len {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                "",
                None,
                Some("valid_tokens".to_string()),
                format!("<= seq_len ({seq_len})"),
                valid_tokens.to_string(),
                "ensure valid_tokens does not exceed seq_len",
            )));
        }
        match self {
            Self::All => Ok(seq_len),
            Self::LastValid | Self::MaskedMean => {
                if valid_tokens == 0 {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::PortSemantics,
                        "",
                        None,
                        Some("valid_tokens".to_string()),
                        ">= 1 valid token",
                        "0",
                        "cannot apply LastValid or MaskedMean over zero valid tokens",
                    )));
                }
                Ok(1)
            }
            Self::Range { start, end } => {
                if start >= end || end > seq_len {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::PortSemantics,
                        "",
                        None,
                        Some("token_selector.range".to_string()),
                        format!("0 <= start < end <= {seq_len}"),
                        format!("{start}..{end}"),
                        "specify a non-empty token range strictly within seq_len",
                    )));
                }
                Ok(end - start)
            }
        }
    }

    /// Returns the number of raw device-side rows touched prior to device reduction.
    pub fn raw_capture_rows(self, seq_len: usize, valid_tokens: usize) -> CoreResult<usize> {
        let reduced = self.selected_rows(seq_len, valid_tokens)?;
        match self {
            Self::MaskedMean => Ok(valid_tokens),
            Self::All | Self::LastValid | Self::Range { .. } => Ok(reduced),
        }
    }
}

/// Policy enforced when a requested observation site does not exist in the active model graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MissingPolicy {
    Error,
    Skip,
}

/// Parsed, unambiguous execution site specification (`layer.<L>.<stage>.<port>` or root site)
/// binding physical layer, loop pass/visit, TP rank, and device-side token selection (`A1.07`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ExecutionSiteSpec {
    pub raw_selector: String,
    pub root: String,
    pub physical_layer: Option<usize>,
    pub stage: String,
    pub port: String,
    pub pass: usize,
    pub visit: usize,
    pub tp_rank: Option<u16>,
    pub token_selector: TokenSelector,
}

fn is_valid_ident_segment(seg: &str) -> bool {
    !seg.is_empty()
        && seg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

impl ExecutionSiteSpec {
    /// Parses a canonical site selector string:
    /// - `layer.<L>.<stage>.<port>` (optionally followed by `@pass=<P>,visit=<V>,tp=<R>`)
    /// - `epilogue.<stage>.<port>` or `embedding.<stage>.<port>` (with optional qualifiers)
    pub fn parse(selector: &str) -> CoreResult<Self> {
        let trimmed = selector.trim();
        if trimmed.is_empty() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                "",
                None,
                Some("site_selector".to_string()),
                "layer.<L>.<stage>.<port>",
                "<empty>",
                "supply a valid canonical execution site selector",
            )));
        }
        let (path_part, qual_part) = match trimmed.split_once('@') {
            Some((p, q)) => (p, Some(q)),
            None => (trimmed, None),
        };
        let parts: Vec<&str> = path_part.split('.').collect();

        let (root, physical_layer, stage, port) = match parts.as_slice() {
            ["layer", layer_str, stage, port] => {
                let layer_idx = layer_str.parse::<usize>().map_err(|_| {
                    CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::ValueUnknown,
                        "",
                        None,
                        Some("site_selector".to_string()),
                        "unsigned integer physical layer index <L>",
                        *layer_str,
                        "use `layer.<L>.<stage>.<port>` with a numeric layer index",
                    ))
                })?;
                if !is_valid_ident_segment(stage) || !is_valid_ident_segment(port) {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::ValueUnknown,
                        "",
                        Some(format!("layer.{layer_idx}")),
                        Some("site_selector".to_string()),
                        "non-empty ASCII stage and port identifiers",
                        trimmed,
                        "use valid `[A-Za-z0-9_-]` identifiers for stage and port",
                    )));
                }
                (
                    "layer".to_string(),
                    Some(layer_idx),
                    (*stage).to_string(),
                    (*port).to_string(),
                )
            }
            [root @ ("epilogue" | "embedding"), stage, port] => {
                if !is_valid_ident_segment(stage) || !is_valid_ident_segment(port) {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::ValueUnknown,
                        "",
                        Some((*root).to_string()),
                        Some("site_selector".to_string()),
                        "non-empty ASCII stage and port identifiers",
                        trimmed,
                        "use valid `[A-Za-z0-9_-]` identifiers for stage and port",
                    )));
                }
                (
                    (*root).to_string(),
                    None,
                    (*stage).to_string(),
                    (*port).to_string(),
                )
            }
            _ => {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::ValueUnknown,
                    "",
                    None,
                    Some("site_selector".to_string()),
                    "layer.<L>.<stage>.<port> | epilogue.<stage>.<port> | embedding.<stage>.<port>",
                    trimmed,
                    "format site selectors strictly as `layer.<L>.<stage>.<port>`",
                )));
            }
        };

        let mut pass = 0_usize;
        let mut visit = physical_layer.unwrap_or(0);
        let mut tp_rank = None;

        if let Some(quals) = qual_part {
            if quals.is_empty() {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::ValueUnknown,
                    "",
                    None,
                    Some("site_selector".to_string()),
                    "key=value qualifiers after `@`",
                    trimmed,
                    "remove trailing `@` or specify pass/visit/tp qualifiers",
                )));
            }
            for item in quals.split(',') {
                let Some((k, v)) = item.split_once('=') else {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::ValueUnknown,
                        "",
                        None,
                        Some("site_selector".to_string()),
                        "key=value qualifier",
                        item,
                        "format qualifiers as `@pass=<P>,visit=<V>,tp=<R>`",
                    )));
                };
                match k.trim() {
                    "pass" => {
                        pass = v.trim().parse::<usize>().map_err(|_| {
                            CoreError::Config("invalid integer for `pass` qualifier")
                        })?;
                    }
                    "visit" => {
                        visit = v.trim().parse::<usize>().map_err(|_| {
                            CoreError::Config("invalid integer for `visit` qualifier")
                        })?;
                    }
                    "tp" | "tp_rank" => {
                        tp_rank = Some(v.trim().parse::<u16>().map_err(|_| {
                            CoreError::Config("invalid integer for `tp` qualifier")
                        })?);
                    }
                    _ => {
                        return Err(CoreError::compose(ComposeDiagnostic::new(
                            ComposeErrorCode::ValueUnknown,
                            "",
                            None,
                            Some(k.to_string()),
                            "one of `pass`, `visit`, `tp`",
                            k,
                            "use only supported execution site qualifiers",
                        )));
                    }
                }
            }
        }

        Ok(Self {
            raw_selector: trimmed.to_string(),
            root,
            physical_layer,
            stage,
            port,
            pass,
            visit,
            tp_rank,
            token_selector: TokenSelector::LastValid,
        })
    }

    /// Parses a site selector and binds explicit loop pass, visit, TP rank, and token selector.
    pub fn parse_with_context(
        selector: &str,
        pass: usize,
        visit: usize,
        tp_rank: Option<u16>,
        token_selector: TokenSelector,
    ) -> CoreResult<Self> {
        let mut parsed = Self::parse(selector)?;
        parsed.pass = pass;
        parsed.visit = visit;
        parsed.tp_rank = tp_rank;
        parsed.token_selector = token_selector;
        Ok(parsed)
    }

    /// Returns the base structural key matching model-exported sites (`layer.<L>.<stage>.<port>`).
    #[must_use]
    pub fn base_site_key(&self) -> String {
        match self.physical_layer {
            Some(l) => format!("layer.{l}.{}.{}", self.stage, self.port),
            None => format!("{}.{}.{}", self.root, self.stage, self.port),
        }
    }

    /// Returns the full qualified key including pass, visit, and optional TP rank.
    #[must_use]
    pub fn qualified_key(&self) -> String {
        let base = self.base_site_key();
        match self.tp_rank {
            Some(rank) => format!("{base}@pass={},visit={},tp={rank}", self.pass, self.visit),
            None => format!("{base}@pass={},visit={}", self.pass, self.visit),
        }
    }
}

/// Active execution site exposed by a model architecture for bounded activation capture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AvailableSiteDescriptor {
    pub site_key: String,
    pub physical_layer: Option<usize>,
    pub hidden_dim: usize,
    pub native_dtype: DType,
}

/// Single observer capture request submitted to [`TapBudgetPlanner`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TapObserverRequest {
    pub observer_id: String,
    pub site: ExecutionSiteSpec,
    pub capture_dtype: DType,
    pub max_single_bytes: usize,
    pub max_observer_total_bytes: usize,
    pub async_inflight_slots: usize,
    pub on_missing: MissingPolicy,
}

/// Global pre-execution tap byte ceilings enforced BEFORE any capture or state commit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TapBudgetLimits {
    pub enabled: bool,
    pub max_raw_capture_bytes: usize,
    pub max_device_pool_bytes: usize,
    pub max_host_readback_bytes: usize,
    pub max_async_inflight_bytes: usize,
    pub max_global_bytes: usize,
}

impl TapBudgetLimits {
    /// Disabled probe configuration guaranteeing zero capture, pool, and host readback bytes.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            max_raw_capture_bytes: 0,
            max_device_pool_bytes: 0,
            max_host_readback_bytes: 0,
            max_async_inflight_bytes: 0,
            max_global_bytes: 0,
        }
    }
}

/// Exact pre-execution byte breakdown for one active observer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObserverBudgetAllocation {
    pub observer_id: String,
    pub site_key: String,
    pub qualified_site_key: String,
    pub selected_tokens: usize,
    pub raw_capture_bytes: usize,
    pub device_pool_bytes: usize,
    pub host_readback_bytes: usize,
    pub async_inflight_bytes: usize,
}

/// Verified pre-execution tap budget plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TapBudgetPlan {
    pub probes_enabled: bool,
    pub active_observers: Vec<ObserverBudgetAllocation>,
    pub skipped_observers: Vec<String>,
    pub total_raw_capture_bytes: usize,
    pub total_device_pool_bytes: usize,
    pub total_host_readback_bytes: usize,
    pub total_async_inflight_bytes: usize,
    pub total_committed_bytes: usize,
}

/// Pre-execution tap quota planner enforcing per-observer and global byte budgets and
/// `MissingPolicy::Error` before capture or commit (`A1.07`).
#[derive(Clone, Copy, Debug, Default)]
pub struct TapBudgetPlanner;

impl TapBudgetPlanner {
    /// Computes exact pre-execution byte quotas (raw capture, device pool, host readback,
    /// async inflight) and fails closed on overflow or missing required sites.
    ///
    /// When `limits.enabled == false` or `requests.is_empty()`, returns an exact zero-byte plan
    /// guaranteeing zero extra host readback.
    pub fn plan(
        requests: &[TapObserverRequest],
        available_sites: &[AvailableSiteDescriptor],
        seq_len: usize,
        valid_tokens: usize,
        limits: &TapBudgetLimits,
    ) -> CoreResult<TapBudgetPlan> {
        if !limits.enabled || requests.is_empty() {
            return Ok(TapBudgetPlan {
                probes_enabled: false,
                active_observers: Vec::new(),
                skipped_observers: Vec::new(),
                total_raw_capture_bytes: 0,
                total_device_pool_bytes: 0,
                total_host_readback_bytes: 0,
                total_async_inflight_bytes: 0,
                total_committed_bytes: 0,
            });
        }

        let site_map: BTreeMap<&str, &AvailableSiteDescriptor> = available_sites
            .iter()
            .map(|s| (s.site_key.as_str(), s))
            .collect();

        let mut seen_ids: BTreeSet<&str> = BTreeSet::new();
        let mut active_observers = Vec::new();
        let mut skipped_observers = Vec::new();

        let mut total_raw = 0_usize;
        let mut total_pool = 0_usize;
        let mut total_readback = 0_usize;
        let mut total_inflight = 0_usize;

        for req in requests {
            if req.observer_id.trim().is_empty() {
                return Err(CoreError::Config("observer_id cannot be empty"));
            }
            if !seen_ids.insert(req.observer_id.as_str()) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    "",
                    Some(req.observer_id.clone()),
                    Some("observer_id".to_string()),
                    "unique observer_id",
                    &req.observer_id,
                    "assign distinct observer_id values to each tap request",
                )));
            }
            if req.async_inflight_slots == 0 {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::TapLimit,
                    "",
                    Some(req.observer_id.clone()),
                    Some("async_inflight_slots".to_string()),
                    ">= 1",
                    "0",
                    "specify at least 1 inflight buffer slot for an enabled observer",
                )));
            }

            let base_key = req.site.base_site_key();
            let Some(site_desc) = site_map.get(base_key.as_str()).copied() else {
                match req.on_missing {
                    MissingPolicy::Error => {
                        return Err(CoreError::compose(ComposeDiagnostic::new(
                            ComposeErrorCode::ValueUnknown,
                            "",
                            Some(req.observer_id.clone()),
                            Some(base_key),
                            "declared active model execution site",
                            format!("missing required site `{}`", req.site.raw_selector),
                            "target an existing model site or set MissingPolicy::Skip for optional taps",
                        )));
                    }
                    MissingPolicy::Skip => {
                        skipped_observers.push(req.observer_id.clone());
                        continue;
                    }
                }
            };

            if site_desc.hidden_dim == 0 {
                return Err(CoreError::InvalidLayout(
                    "available execution site hidden_dim must be positive",
                ));
            }

            let raw_rows = req
                .site
                .token_selector
                .raw_capture_rows(seq_len, valid_tokens)?;
            let selected_rows = req
                .site
                .token_selector
                .selected_rows(seq_len, valid_tokens)?;

            let raw_capture_bytes = raw_rows
                .checked_mul(site_desc.hidden_dim)
                .and_then(|n| n.checked_mul(site_desc.native_dtype.element_bytes()))
                .ok_or_else(|| {
                    tap_overflow_err(&req.observer_id, "raw_capture_bytes", "usize overflow")
                })?;
            let device_pool_bytes = selected_rows
                .checked_mul(site_desc.hidden_dim)
                .and_then(|n| n.checked_mul(req.capture_dtype.element_bytes()))
                .ok_or_else(|| {
                    tap_overflow_err(&req.observer_id, "device_pool_bytes", "usize overflow")
                })?;
            let host_readback_bytes = device_pool_bytes;
            let async_inflight_bytes = host_readback_bytes
                .checked_mul(req.async_inflight_slots)
                .ok_or_else(|| {
                    tap_overflow_err(&req.observer_id, "async_inflight_bytes", "usize overflow")
                })?;

            // Per-observer budget enforcement BEFORE capture/commit.
            if raw_capture_bytes > req.max_single_bytes {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::TapLimit,
                    "",
                    Some(req.observer_id.clone()),
                    Some("raw_capture_bytes".to_string()),
                    format!("<= {} bytes", req.max_single_bytes),
                    format!("{raw_capture_bytes} bytes"),
                    "narrow token selector or raise observer max_single_bytes",
                )));
            }
            if host_readback_bytes > req.max_single_bytes {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::TapLimit,
                    "",
                    Some(req.observer_id.clone()),
                    Some("host_readback_bytes".to_string()),
                    format!("<= {} bytes", req.max_single_bytes),
                    format!("{host_readback_bytes} bytes"),
                    "reduce capture dtype width or token slice size",
                )));
            }
            let observer_total = raw_capture_bytes
                .checked_add(device_pool_bytes)
                .and_then(|v| v.checked_add(async_inflight_bytes))
                .ok_or_else(|| {
                    tap_overflow_err(&req.observer_id, "observer_total_bytes", "usize overflow")
                })?;
            if observer_total > req.max_observer_total_bytes {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::TapLimit,
                    "",
                    Some(req.observer_id.clone()),
                    Some("max_observer_total_bytes".to_string()),
                    format!("<= {} bytes", req.max_observer_total_bytes),
                    format!("{observer_total} bytes"),
                    "lower async inflight slots or increase observer total quota",
                )));
            }

            total_raw = total_raw.checked_add(raw_capture_bytes).ok_or_else(|| {
                tap_overflow_err(&req.observer_id, "total_raw_capture_bytes", "overflow")
            })?;
            total_pool = total_pool.checked_add(device_pool_bytes).ok_or_else(|| {
                tap_overflow_err(&req.observer_id, "total_device_pool_bytes", "overflow")
            })?;
            total_readback = total_readback
                .checked_add(host_readback_bytes)
                .ok_or_else(|| {
                    tap_overflow_err(&req.observer_id, "total_host_readback_bytes", "overflow")
                })?;
            total_inflight = total_inflight
                .checked_add(async_inflight_bytes)
                .ok_or_else(|| {
                    tap_overflow_err(&req.observer_id, "total_async_inflight_bytes", "overflow")
                })?;

            active_observers.push(ObserverBudgetAllocation {
                observer_id: req.observer_id.clone(),
                site_key: base_key,
                qualified_site_key: req.site.qualified_key(),
                selected_tokens: selected_rows,
                raw_capture_bytes,
                device_pool_bytes,
                host_readback_bytes,
                async_inflight_bytes,
            });
        }

        // Global budget enforcement BEFORE capture/commit.
        check_global_limit(
            "max_raw_capture_bytes",
            total_raw,
            limits.max_raw_capture_bytes,
        )?;
        check_global_limit(
            "max_device_pool_bytes",
            total_pool,
            limits.max_device_pool_bytes,
        )?;
        check_global_limit(
            "max_host_readback_bytes",
            total_readback,
            limits.max_host_readback_bytes,
        )?;
        check_global_limit(
            "max_async_inflight_bytes",
            total_inflight,
            limits.max_async_inflight_bytes,
        )?;

        let total_committed_bytes = total_raw
            .checked_add(total_pool)
            .and_then(|v| v.checked_add(total_inflight))
            .ok_or_else(|| tap_overflow_err("global", "total_committed_bytes", "usize overflow"))?;
        check_global_limit(
            "max_global_bytes",
            total_committed_bytes,
            limits.max_global_bytes,
        )?;

        Ok(TapBudgetPlan {
            probes_enabled: true,
            active_observers,
            skipped_observers,
            total_raw_capture_bytes: total_raw,
            total_device_pool_bytes: total_pool,
            total_host_readback_bytes: total_readback,
            total_async_inflight_bytes: total_inflight,
            total_committed_bytes,
        })
    }
}

fn check_global_limit(field: &str, actual: usize, limit: usize) -> CoreResult<()> {
    if actual > limit {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::TapLimit,
            "",
            Some("global.tap_budget".to_string()),
            Some(field.to_string()),
            format!("<= {limit} bytes"),
            format!("{actual} bytes"),
            "reduce active observers, token ranges, or inflight depth to fit pre-execution tap budget",
        )));
    }
    Ok(())
}

fn tap_overflow_err(observer_id: &str, field: &str, actual: &str) -> CoreError {
    CoreError::compose(ComposeDiagnostic::new(
        ComposeErrorCode::TapLimit,
        "",
        Some(observer_id.to_string()),
        Some(field.to_string()),
        "bounded non-overflowing byte quota",
        actual,
        "reduce capture span or observer count",
    ))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn sample_sites() -> Vec<AvailableSiteDescriptor> {
        vec![
            AvailableSiteDescriptor {
                site_key: "layer.0.attn.out".to_string(),
                physical_layer: Some(0),
                hidden_dim: 64,
                native_dtype: DType::FP32,
            },
            AvailableSiteDescriptor {
                site_key: "layer.3.moe.router_logits".to_string(),
                physical_layer: Some(3),
                hidden_dim: 128,
                native_dtype: DType::FP16,
            },
            AvailableSiteDescriptor {
                site_key: "epilogue.post_mix_norm.hidden".to_string(),
                physical_layer: None,
                hidden_dim: 64,
                native_dtype: DType::FP32,
            },
        ]
    }

    #[test]
    fn t_a1_07_pos_parses_sites_plans_exact_quotas_and_guarantees_zero_readback_when_disabled() {
        let s0 = ExecutionSiteSpec::parse_with_context(
            "layer.0.attn.out",
            1,
            7,
            Some(0),
            TokenSelector::Range { start: 2, end: 6 },
        )
        .unwrap();
        assert_eq!(s0.physical_layer, Some(0));
        assert_eq!(s0.stage, "attn");
        assert_eq!(s0.port, "out");
        assert_eq!(s0.pass, 1);
        assert_eq!(s0.visit, 7);
        assert_eq!(s0.tp_rank, Some(0));
        assert_eq!(s0.base_site_key(), "layer.0.attn.out");
        assert_eq!(s0.qualified_key(), "layer.0.attn.out@pass=1,visit=7,tp=0");

        let s1 =
            ExecutionSiteSpec::parse("layer.3.moe.router_logits@pass=2,visit=15,tp=1").unwrap();
        assert_eq!(s1.physical_layer, Some(3));
        assert_eq!(s1.pass, 2);
        assert_eq!(s1.visit, 15);
        assert_eq!(s1.tp_rank, Some(1));

        let mut s2 = ExecutionSiteSpec::parse("epilogue.post_mix_norm.hidden").unwrap();
        s2.token_selector = TokenSelector::MaskedMean;

        let reqs = vec![
            TapObserverRequest {
                observer_id: "obs_attn".to_string(),
                site: s0,
                capture_dtype: DType::FP16,
                max_single_bytes: 2048,
                max_observer_total_bytes: 8192,
                async_inflight_slots: 2,
                on_missing: MissingPolicy::Error,
            },
            TapObserverRequest {
                observer_id: "obs_mean".to_string(),
                site: s2,
                capture_dtype: DType::FP32,
                max_single_bytes: 4096,
                max_observer_total_bytes: 8192,
                async_inflight_slots: 1,
                on_missing: MissingPolicy::Error,
            },
        ];

        // 1. Disabled probes MUST guarantee exact 0 bytes across every pool and host readback!
        let disabled =
            TapBudgetPlanner::plan(&reqs, &sample_sites(), 8, 8, &TapBudgetLimits::disabled())
                .unwrap();
        assert!(!disabled.probes_enabled);
        assert_eq!(disabled.total_raw_capture_bytes, 0);
        assert_eq!(disabled.total_device_pool_bytes, 0);
        assert_eq!(disabled.total_host_readback_bytes, 0);
        assert_eq!(disabled.total_async_inflight_bytes, 0);
        assert_eq!(disabled.total_committed_bytes, 0);

        // 2. Enabled probes plan exact byte quotas for every site.
        let limits = TapBudgetLimits {
            enabled: true,
            max_raw_capture_bytes: 16384,
            max_device_pool_bytes: 4096,
            max_host_readback_bytes: 4096,
            max_async_inflight_bytes: 8192,
            max_global_bytes: 32768,
        };
        let plan = TapBudgetPlanner::plan(&reqs, &sample_sites(), 8, 6, &limits).unwrap();
        assert!(plan.probes_enabled);
        assert_eq!(plan.active_observers.len(), 2);

        // obs_attn: 4 tokens * 64 * 4B raw = 1024B; FP16 pool = 4 * 64 * 2B = 512B; inflight (2) = 1024B.
        assert_eq!(plan.active_observers[0].raw_capture_bytes, 1024);
        assert_eq!(plan.active_observers[0].device_pool_bytes, 512);
        assert_eq!(plan.active_observers[0].host_readback_bytes, 512);
        assert_eq!(plan.active_observers[0].async_inflight_bytes, 1024);

        // obs_mean: MaskedMean touches 6 valid tokens * 64 * 4B raw = 1536B; pooled 1 row * 64 * 4B = 256B.
        assert_eq!(plan.active_observers[1].raw_capture_bytes, 1536);
        assert_eq!(plan.active_observers[1].device_pool_bytes, 256);
        assert_eq!(plan.active_observers[1].host_readback_bytes, 256);
        assert_eq!(plan.active_observers[1].async_inflight_bytes, 256);

        assert_eq!(plan.total_raw_capture_bytes, 1024 + 1536);
        assert_eq!(plan.total_device_pool_bytes, 512 + 256);
        assert_eq!(plan.total_host_readback_bytes, 512 + 256);
        assert_eq!(plan.total_async_inflight_bytes, 1024 + 256);
    }

    #[test]
    fn t_a1_07_neg_rejects_budget_overflow_missing_required_site_and_malformed_selectors() {
        // Malformed site selectors fail closed.
        assert!(ExecutionSiteSpec::parse("").is_err());
        assert!(ExecutionSiteSpec::parse("layer.abc.attn.out").is_err());
        assert!(ExecutionSiteSpec::parse("layer.0.attn").is_err());
        assert!(ExecutionSiteSpec::parse("unknown.0.attn.out").is_err());
        assert!(ExecutionSiteSpec::parse("layer.0.attn.out@bogus=1").is_err());

        let limits = TapBudgetLimits {
            enabled: true,
            max_raw_capture_bytes: 1024,
            max_device_pool_bytes: 1024,
            max_host_readback_bytes: 1024,
            max_async_inflight_bytes: 2048,
            max_global_bytes: 4096,
        };

        // 1. Missing required site with MissingPolicy::Error MUST fail before commit!
        let missing_req = TapObserverRequest {
            observer_id: "obs_missing".to_string(),
            site: ExecutionSiteSpec::parse("layer.99.attn.out").unwrap(),
            capture_dtype: DType::FP32,
            max_single_bytes: 4096,
            max_observer_total_bytes: 8192,
            async_inflight_slots: 1,
            on_missing: MissingPolicy::Error,
        };
        assert_eq!(
            TapBudgetPlanner::plan(&[missing_req], &sample_sites(), 8, 8, &limits)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::ValueUnknown)
        );

        // 2. Per-observer budget overflow rejected before capture.
        let mut all_site = ExecutionSiteSpec::parse("layer.0.attn.out").unwrap();
        all_site.token_selector = TokenSelector::All;
        let per_obs_overflow = TapObserverRequest {
            observer_id: "obs_tiny".to_string(),
            site: all_site.clone(),
            capture_dtype: DType::FP32,
            max_single_bytes: 128, // 8 * 64 * 4 = 2048 > 128
            max_observer_total_bytes: 8192,
            async_inflight_slots: 1,
            on_missing: MissingPolicy::Error,
        };
        assert_eq!(
            TapBudgetPlanner::plan(&[per_obs_overflow], &sample_sites(), 8, 8, &limits)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::TapLimit)
        );

        // 3. Global budget overflow rejected even when per-observer limit is generous.
        let global_overflow = TapObserverRequest {
            observer_id: "obs_big".to_string(),
            site: all_site,
            capture_dtype: DType::FP32,
            max_single_bytes: 65536,
            max_observer_total_bytes: 65536,
            async_inflight_slots: 1,
            on_missing: MissingPolicy::Error,
        };
        assert_eq!(
            TapBudgetPlanner::plan(&[global_overflow], &sample_sites(), 8, 8, &limits)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::TapLimit)
        );

        // 4. Out-of-bounds token range rejected.
        let mut bad_range = ExecutionSiteSpec::parse("layer.0.attn.out").unwrap();
        bad_range.token_selector = TokenSelector::Range { start: 4, end: 12 };
        let bad_range_req = TapObserverRequest {
            observer_id: "obs_bad_range".to_string(),
            site: bad_range,
            capture_dtype: DType::FP32,
            max_single_bytes: 65536,
            max_observer_total_bytes: 65536,
            async_inflight_slots: 1,
            on_missing: MissingPolicy::Error,
        };
        assert_eq!(
            TapBudgetPlanner::plan(&[bad_range_req], &sample_sites(), 8, 8, &limits)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::PortSemantics)
        );
    }
}
