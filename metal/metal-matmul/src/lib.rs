//! `tensvode-metal-matmul` — `simdgroup_matrix` (`8x8`) tiled GEMM and low-batch decode narrow GEMV
//! planner & host-verifiable execution engine.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_metal_kernels::builtin_msl_kernels;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetalGemmLaunchGeometry {
    pub entry_point: &'static str,
    pub is_narrow_gemv: bool,
    pub threadgroups: (u32, u32, u32),
    pub threads_per_threadgroup: (u32, u32, u32),
    pub threadgroup_shared_bytes: usize,
}

/// Computes threadgroup dispatch geometry switching between narrow `m <= 4` decode GEMV and `simdgroup_matrix` tiled GEMM.
pub fn plan_metal_matmul_geometry(
    m: usize,
    k: usize,
    n: usize,
    block_m: u32,
    block_n: u32,
    block_k: u32,
    simdgroups: u32,
) -> CoreResult<MetalGemmLaunchGeometry> {
    if m == 0 || k == 0 || n == 0 {
        return Err(CoreError::InvalidLayout(
            "Metal GEMM dimensions must all be non-zero",
        ));
    }
    if m <= 4 {
        let tg_x = (n as u32).div_ceil(4).max(1);
        return Ok(MetalGemmLaunchGeometry {
            entry_point: builtin_msl_kernels()[0].entry_point,
            is_narrow_gemv: true,
            threadgroups: (tg_x, m as u32, 1),
            threads_per_threadgroup: (128, 1, 1),
            threadgroup_shared_bytes: 512,
        });
    }
    let bm = block_m.max(8);
    let bn = block_n.max(8);
    let bk = block_k.max(8);
    let sg = simdgroups.clamp(1, 32);
    let shared_bytes = ((bm * bk + bk * bn) as usize) * 2;
    if shared_bytes > 32 * 1024 {
        return Err(CoreError::ResourceExhausted(
            "tiled simdgroup GEMM shared memory exceeds 32 KiB Apple threadgroup limit",
        ));
    }
    Ok(MetalGemmLaunchGeometry {
        entry_point: builtin_msl_kernels()[0].entry_point,
        is_narrow_gemv: false,
        threadgroups: ((n as u32).div_ceil(bn), (m as u32).div_ceil(bm), 1),
        threads_per_threadgroup: (sg * 32, 1, 1),
        threadgroup_shared_bytes: shared_bytes,
    })
}

/// Simulates Apple `simdgroup_float8x8` `8x8` tile multiply-accumulate semantics with FP32 tile accumulation.
pub fn metal_reference_matmul_f32(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> CoreResult<Vec<f32>> {
    if a.len() != m.saturating_mul(k) || b.len() != k.saturating_mul(n) {
        return Err(CoreError::InvalidLayout(
            "metal_reference_matmul_f32 slice mismatch",
        ));
    }
    let mut out = vec![0.0_f32; m * n];
    for r0 in (0..m).step_by(8) {
        for c0 in (0..n).step_by(8) {
            let mut tile = [[0.0_f64; 8]; 8];
            let r_lim = (m - r0).min(8);
            let c_lim = (n - c0).min(8);
            for p in 0..k {
                for (ir, tile_row) in tile.iter_mut().enumerate().take(r_lim) {
                    let av = f64::from(a[(r0 + ir) * k + p]);
                    for (ic, cell) in tile_row.iter_mut().enumerate().take(c_lim) {
                        *cell += av * f64::from(b[p * n + (c0 + ic)]);
                    }
                }
            }
            for (ir, tile_row) in tile.iter().enumerate().take(r_lim) {
                for (ic, &val) in tile_row.iter().enumerate().take(c_lim) {
                    out[(r0 + ir) * n + (c0 + ic)] = val as f32;
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn switches_narrow_decode_gemv_and_computes_8x8_simdgroup_tiles() {
        let g_decode = plan_metal_matmul_geometry(1, 128, 256, 32, 32, 16, 4).unwrap();
        assert!(g_decode.is_narrow_gemv);
        let g_prefill = plan_metal_matmul_geometry(64, 128, 256, 32, 32, 16, 4).unwrap();
        assert!(!g_prefill.is_narrow_gemv);
        assert_eq!(g_prefill.threadgroups, (8, 2, 1));

        let a = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = vec![2.0_f32, 0.0, 1.0, 3.0, 0.5, -1.0];
        let c = metal_reference_matmul_f32(&a, &b, 2, 3, 2).unwrap();
        assert_eq!(c, vec![5.5, 3.0, 16.0, 9.0]);
    }
}
