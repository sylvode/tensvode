//! `tensvode-bench-report` — Standard JSON & Markdown benchmark report formatter binding
//! hardware/OS fingerprint, `offered / admitted / completed` three-denominator counts, repetition
//! dispersion, and single-switch ablation attribution tables.

pub mod math_archive;
pub mod tune_report;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnvironmentFingerprint {
    pub host_arch: String,
    pub os_family: String,
    pub rustc_msrv: &'static str,
    pub artifact_id: String,
}

impl Default for EnvironmentFingerprint {
    fn default() -> Self {
        Self {
            host_arch: std::env::consts::ARCH.to_string(),
            os_family: std::env::consts::OS.to_string(),
            rustc_msrv: env!("CARGO_PKG_RUST_VERSION"),
            artifact_id: "tv-micro-sec-hybrid-tier0".to_string(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThreeDenominatorCounts {
    pub offered: u64,
    pub admitted: u64,
    pub completed: u64,
    pub slo_compliant: u64,
}

impl ThreeDenominatorCounts {
    #[must_use]
    pub fn offered_goodput_pct(&self) -> f64 {
        if self.offered == 0 {
            100.0
        } else {
            (self.slo_compliant as f64 * 100.0) / (self.offered as f64)
        }
    }

    #[must_use]
    pub fn admitted_goodput_pct(&self) -> f64 {
        if self.admitted == 0 {
            100.0
        } else {
            (self.slo_compliant as f64 * 100.0) / (self.admitted as f64)
        }
    }
}

#[derive(Clone, Debug)]
pub struct AblationRow {
    pub variant_name: String,
    pub toggled_knob: String,
    pub ttft_p50_ms: f64,
    pub tpot_p95_ms: f64,
    pub system_goodput_pct: f64,
}

#[derive(Clone, Debug)]
pub struct StandardBenchmarkReport {
    pub env: EnvironmentFingerprint,
    pub counts: ThreeDenominatorCounts,
    pub repeat_runs: usize,
    pub goodput_stddev_pct: f64,
    pub ablations: Vec<AblationRow>,
}

#[must_use]
pub fn format_ablation_markdown(rows: &[AblationRow]) -> String {
    let mut out = String::from(
        "| Variant | Toggled Knob | TTFT p50 (ms) | TPOT p95 (ms) | System Goodput (%) |\n|---|---|---|---|---|\n",
    );
    for r in rows {
        out.push_str(&format!(
            "| {} | {} | {:.2} | {:.2} | {:.1} |\n",
            r.variant_name, r.toggled_knob, r.ttft_p50_ms, r.tpot_p95_ms, r.system_goodput_pct
        ));
    }
    out
}

impl StandardBenchmarkReport {
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut md = format!(
            "## Tensvode Benchmark Report ({} / {})\n\n- Artifact: `{}` (MSRV `{}`)\n- Three-Denominator Load: `offered={}`, `admitted={}`, `completed={}`, `slo_compliant={}`\n- Offered Goodput: `{:.2}%` (±{:.2}% across {} runs) vs. Admitted SLO Ratio: `{:.2}%`\n\n",
            self.env.host_arch,
            self.env.os_family,
            self.env.artifact_id,
            self.env.rustc_msrv,
            self.counts.offered,
            self.counts.admitted,
            self.counts.completed,
            self.counts.slo_compliant,
            self.counts.offered_goodput_pct(),
            self.goodput_stddev_pct,
            self.repeat_runs,
            self.counts.admitted_goodput_pct(),
        );
        md.push_str(&format_ablation_markdown(&self.ablations));
        md
    }

    #[must_use]
    pub fn to_json(&self) -> String {
        let mut ab_json = String::from("[");
        for (i, r) in self.ablations.iter().enumerate() {
            if i > 0 {
                ab_json.push(',');
            }
            ab_json.push_str(&format!(
                r#"{{"variant":"{}","knob":"{}","ttft_p50_ms":{:.3},"tpot_p95_ms":{:.3},"system_goodput_pct":{:.2}}}"#,
                r.variant_name, r.toggled_knob, r.ttft_p50_ms, r.tpot_p95_ms, r.system_goodput_pct
            ));
        }
        ab_json.push(']');
        format!(
            r#"{{"arch":"{}","os":"{}","artifact":"{}","offered":{},"admitted":{},"completed":{},"slo_compliant":{},"offered_goodput_pct":{:.2},"admitted_goodput_pct":{:.2},"repeat_runs":{},"stddev_pct":{:.3},"ablations":{}}}"#,
            self.env.host_arch,
            self.env.os_family,
            self.env.artifact_id,
            self.counts.offered,
            self.counts.admitted,
            self.counts.completed,
            self.counts.slo_compliant,
            self.counts.offered_goodput_pct(),
            self.counts.admitted_goodput_pct(),
            self.repeat_runs,
            self.goodput_stddev_pct,
            ab_json
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exports_three_denominator_goodput_and_ablation_in_markdown_and_json() {
        let rep = StandardBenchmarkReport {
            env: EnvironmentFingerprint::default(),
            counts: ThreeDenominatorCounts {
                offered: 200,
                admitted: 180,
                completed: 180,
                slo_compliant: 180,
            },
            repeat_runs: 5,
            goodput_stddev_pct: 0.35,
            ablations: vec![AblationRow {
                variant_name: "kv-radix-on".to_string(),
                toggled_knob: "prefix_cache=true".to_string(),
                ttft_p50_ms: 0.9,
                tpot_p95_ms: 0.6,
                system_goodput_pct: 90.0,
            }],
        };
        let md = rep.to_markdown();
        let js = rep.to_json();
        assert!(md.contains("`offered=200`, `admitted=180`"));
        assert!(js.contains("\"offered_goodput_pct\":90.00"));
        assert!(js.contains("\"admitted_goodput_pct\":100.00"));
    }
}
