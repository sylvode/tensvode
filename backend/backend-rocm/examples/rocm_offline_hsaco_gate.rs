//! Zero-SDK offline real-`libhiprtc` `.hsaco` compiler & production HIP source exporter across
//! `gfx942` (CDNA 3 Wave64), `gfx1201` (RDNA 4 Wave32), and `gfx1151` (Strix Halo Wave32).
//!
//! Usage:
//!   `cargo run -p tensvode-backend-rocm --example rocm_offline_hsaco_gate -- --out-dir <dir> [--arches gfx942,gfx1201,gfx1151] [--dump-sources-only]`

use std::fs;
use std::path::PathBuf;
use tensvode_backend_rocm::{
    DynamicHipRtc, ROCM_OFFLINE_PROVENANCE_TAG, ROCM_OFFLINE_TARGET_ARCHES,
    all_production_rocm_hip_modules, verify_production_catalog_completeness,
};

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut out_dir: Option<PathBuf> = None;
    let mut arches_csv: Option<String> = None;
    let mut dump_only = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out-dir" => {
                out_dir = Some(PathBuf::from(
                    args.next().ok_or("missing value after --out-dir")?,
                ));
            }
            "--arches" => {
                arches_csv = Some(args.next().ok_or("missing value after --arches")?);
            }
            "--dump-sources-only" => dump_only = true,
            other => return Err(format!("unknown flag `{other}`").into()),
        }
    }

    let dir = out_dir.ok_or("--out-dir <dir> is required")?;
    fs::create_dir_all(&dir)?;

    let unique_kernels = verify_production_catalog_completeness()?;
    let modules = all_production_rocm_hip_modules();

    let mut mod_entries = Vec::with_capacity(modules.len());
    for m in &modules {
        let src_path = dir.join(format!("{}.hip", m.module_label));
        fs::write(&src_path, m.source.as_bytes())?;
        let kernels_json: Vec<String> = m
            .kernel_names
            .iter()
            .map(|k| format!("\"{}\"", json_escape(k)))
            .collect();
        mod_entries.push(format!(
            "    {{\"module_label\": \"{}\", \"source_file\": \"{}.hip\", \"source_sha256\": \"{}\", \"kernel_count\": {}, \"kernel_names\": [{}]}}",
            json_escape(m.module_label),
            json_escape(m.module_label),
            json_escape(&m.source_sha256),
            m.kernel_names.len(),
            kernels_json.join(", ")
        ));
    }
    let manifest_json = format!(
        "{{\n  \"provenance\": \"{}\",\n  \"total_modules\": {},\n  \"total_unique_kernels\": {},\n  \"modules\": [\n{}\n  ]\n}}\n",
        ROCM_OFFLINE_PROVENANCE_TAG,
        modules.len(),
        unique_kernels,
        mod_entries.join(",\n")
    );
    fs::write(dir.join("modules_manifest.json"), manifest_json.as_bytes())?;

    if dump_only {
        println!("{manifest_json}");
        return Ok(());
    }

    #[cfg(not(unix))]
    {
        let _ = arches_csv;
        return Err("offline DynamicHipRtc compilation requires Unix dlopen".into());
    }

    #[cfg(unix)]
    {
        let arch_owned: Vec<String> = match arches_csv {
            Some(csv) => csv
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect(),
            None => ROCM_OFFLINE_TARGET_ARCHES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        };
        let arch_refs: Vec<&str> = arch_owned.iter().map(String::as_str).collect();
        let rtc = DynamicHipRtc::open_system_or_env()?;
        let rep = tensvode_backend_rocm::compile_and_verify_offline_hiprtc_suite(
            &rtc,
            &arch_refs,
            Some(&dir),
        )?;

        let art_json: Vec<String> = rep
            .artifacts
            .iter()
            .map(|a| {
                format!(
                    "    {{\"module_label\": \"{}\", \"arch_tag\": \"{}\", \"expected_wavefront_size\": {}, \"source_sha256\": \"{}\", \"hsaco_file\": \"{}__{}__hiprtc.hsaco\", \"hsaco_sha256\": \"{}\", \"hsaco_bytes\": {}, \"e_flags\": \"0x{:x}\", \"ef_amdgpu_mach\": \"0x{:02x}\", \"kernel_count\": {}}}",
                    json_escape(&a.module_label),
                    json_escape(&a.arch_tag),
                    a.expected_wavefront_size,
                    json_escape(&a.source_sha256),
                    json_escape(&a.module_label),
                    json_escape(&a.arch_tag),
                    json_escape(&a.hsaco_sha256),
                    a.hsaco_bytes,
                    a.e_flags,
                    a.ef_amdgpu_mach,
                    a.kernel_count
                )
            })
            .collect();
        let arches_json: Vec<String> = rep
            .architectures
            .iter()
            .map(|a| format!("\"{}\"", json_escape(a)))
            .collect();
        let report_json = format!(
            "{{\n  \"status\": \"PASS\",\n  \"provenance\": \"{}\",\n  \"hardware_executed\": false,\n  \"hip_event_completions\": 0,\n  \"hiprtc_version\": \"{}.{}\",\n  \"modules_count\": {},\n  \"unique_kernels_per_arch\": {},\n  \"total_compiled_kernel_entrypoints\": {},\n  \"architectures\": [{}],\n  \"neg_undefined_intrinsic_rejected\": {},\n  \"neg_invalid_arch_gfx0000_rejected\": {},\n  \"artifacts\": [\n{}\n  ]\n}}\n",
            rep.provenance,
            rep.hiprtc_version.0,
            rep.hiprtc_version.1,
            rep.modules_count,
            rep.unique_kernels_per_arch,
            rep.total_compiled_kernel_entrypoints,
            arches_json.join(", "),
            rep.neg_undefined_intrinsic_rejected,
            rep.neg_invalid_arch_gfx0000_rejected,
            art_json.join(",\n")
        );
        fs::write(
            dir.join("hiprtc_offline_report.json"),
            report_json.as_bytes(),
        )?;
        print!("{report_json}");
        Ok(())
    }
}
