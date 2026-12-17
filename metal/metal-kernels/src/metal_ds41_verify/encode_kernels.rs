#![allow(unsafe_code)]

use core::ffi::c_void;

use objc2::msg_send;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::MTLBuffer;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

use super::super::Ds41ResidentLinearRef;
use crate::metal_gpu_exec::imp::MtlSize;

use super::metal_runtime::*;

#[inline]
pub(super) unsafe fn write_f32(buf: &ProtocolObject<dyn MTLBuffer>, src: &[f32]) {
    if !src.is_empty() {
        unsafe {
            core::ptr::copy_nonoverlapping(
                src.as_ptr(),
                buf.contents().as_ptr().cast::<f32>(),
                src.len(),
            );
        }
    }
}

#[inline]
pub(super) unsafe fn read_f32(buf: &ProtocolObject<dyn MTLBuffer>, len: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; len];
    if len > 0 {
        unsafe {
            core::ptr::copy_nonoverlapping(
                buf.contents().as_ptr().cast::<f32>(),
                out.as_mut_ptr(),
                len,
            );
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn encode_batch_act_quant(
    enc: &AnyObject,
    rt: &Ds41VerifyRuntime,
    x_buf: &ProtocolObject<dyn MTLBuffer>,
    x_off: usize,
    xq_buf: &ProtocolObject<dyn MTLBuffer>,
    xq_off: usize,
    len: usize,
    stride: usize,
    m_tokens: usize,
) {
    let pso: &AnyObject =
        unsafe { &*(core::ptr::from_ref(&*rt.pso_act_quant).cast::<AnyObject>()) };
    let x_o: &AnyObject = unsafe { &*(core::ptr::from_ref(x_buf).cast::<AnyObject>()) };
    let xq_o: &AnyObject = unsafe { &*(core::ptr::from_ref(xq_buf).cast::<AnyObject>()) };
    let params = Ds41BatchActQuantParams {
        len: len as u32,
        stride: stride as u32,
        m_tokens: m_tokens as u32,
        _pad: 0,
    };
    let grid = MtlSize {
        width: len.div_ceil(32),
        height: m_tokens,
        depth: 1,
    };
    let tg = MtlSize {
        width: 32,
        height: 1,
        depth: 1,
    };
    unsafe {
        let _: () = msg_send![enc, setComputePipelineState: pso];
        let _: () = msg_send![enc, setBuffer: x_o, offset: x_off, atIndex: 0usize];
        let _: () = msg_send![enc, setBuffer: xq_o, offset: xq_off, atIndex: 1usize];
        let _: () = msg_send![
            enc,
            setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
            length: core::mem::size_of::<Ds41BatchActQuantParams>(),
            atIndex: 2usize
        ];
        let _: () = msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) unsafe fn encode_batch_linear(
    enc: &AnyObject,
    rt: &Ds41VerifyRuntime,
    w: Ds41ResidentLinearRef<'_>,
    x_buf: &ProtocolObject<dyn MTLBuffer>,
    x_off: usize,
    x_stride: usize,
    y_buf: &ProtocolObject<dyn MTLBuffer>,
    y_off: usize,
    y_stride: usize,
    m_tokens: usize,
    token_mask: u32,
    round_bf16: bool,
) {
    let rb = u32::from(round_bf16);
    let active_cnt = token_mask.count_ones() as usize;
    if active_cnt == 0 {
        return;
    }
    let cnt_idx = active_cnt.clamp(1, 8) - 1;
    let use_nax = rt.force_nax && active_cnt >= 2;
    let x_obj: &AnyObject = unsafe { &*(core::ptr::from_ref(x_buf).cast::<AnyObject>()) };
    let y_obj: &AnyObject = unsafe { &*(core::ptr::from_ref(y_buf).cast::<AnyObject>()) };

    match w {
        Ds41ResidentLinearRef::Fp8Block32 {
            weights,
            scales,
            rows,
            cols,
        } => {
            let w_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(weights.mtl_buf()).cast::<AnyObject>()) };
            let s_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>()) };
            let params = Ds41BatchFp8Params {
                rows: rows as u32,
                cols: cols as u32,
                scale_cols: cols.div_ceil(32) as u32,
                m_tokens: m_tokens as u32,
                x_stride: x_stride as u32,
                y_stride: y_stride as u32,
                token_mask,
                round_bf16: rb,
            };
            if use_nax
                && (cols & 31) == 0
                && let Some(ref pso_nax) = rt.pso_fp8_nax
            {
                let pso_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(&**pso_nax).cast::<AnyObject>()) };
                let grid = MtlSize {
                    width: rows.div_ceil(32),
                    height: 1,
                    depth: 1,
                };
                let tg = MtlSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                };
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                    let _: () =
                        msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () =
                        msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                    let _: () =
                        msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 2usize];
                    let _: () =
                        msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 3usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41BatchFp8Params>(),
                        atIndex: 4usize
                    ];
                    let _: () =
                        msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
                }
                return;
            }
            let pso_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(&*rt.pso_fp8_c[cnt_idx]).cast::<AnyObject>()) };
            let grid = MtlSize {
                width: rows.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            unsafe {
                let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 3usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchFp8Params>(),
                    atIndex: 4usize
                ];
                let _: () =
                    msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
            }
        }
        Ds41ResidentLinearRef::Mxfp4 {
            packed,
            scales,
            rows,
            cols,
        } => {
            let w_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(packed.mtl_buf()).cast::<AnyObject>()) };
            let s_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>()) };
            let params = Ds41BatchMxfp4Params {
                rows: rows as u32,
                cols: cols as u32,
                packed_cols: (cols / 2) as u32,
                scale_cols: cols.div_ceil(32) as u32,
                x_stride: x_stride as u32,
                y_stride: y_stride as u32,
                token_mask,
                round_bf16: rb,
            };
            if use_nax
                && (cols & 31) == 0
                && let Some(ref pso_nax) = rt.pso_mxfp4_nax
            {
                let pso_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(&**pso_nax).cast::<AnyObject>()) };
                let grid = MtlSize {
                    width: rows.div_ceil(32),
                    height: 1,
                    depth: 1,
                };
                let tg = MtlSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                };
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                    let _: () =
                        msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () =
                        msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                    let _: () =
                        msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 2usize];
                    let _: () =
                        msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 3usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41BatchMxfp4Params>(),
                        atIndex: 4usize
                    ];
                    let _: () =
                        msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
                }
                return;
            }
            let pso_obj: &AnyObject = unsafe {
                &*(core::ptr::from_ref(&*rt.pso_mxfp4_c[cnt_idx]).cast::<AnyObject>())
            };
            let rows_per_tg = if active_cnt >= 2 && (cols & 31) == 0 && (x_stride & 3) == 0 {
                8
            } else {
                4
            };
            let grid = MtlSize {
                width: rows.div_ceil(rows_per_tg),
                height: 1,
                depth: 1,
            };
            let tg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            unsafe {
                let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 3usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchMxfp4Params>(),
                    atIndex: 4usize
                ];
                let _: () =
                    msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
            }
        }
        Ds41ResidentLinearRef::Bf16 { data, rows, cols } => {
            let w_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(data.mtl_buf()).cast::<AnyObject>()) };
            let params = Ds41BatchBf16Params {
                rows: rows as u32,
                cols: cols as u32,
                m_tokens: m_tokens as u32,
                x_stride: x_stride as u32,
                y_stride: y_stride as u32,
                token_mask,
                round_bf16: rb,
                _pad: 0,
            };
            if use_nax
                && (cols & 31) == 0
                && let Some(ref pso_nax) = rt.pso_bf16_nax
            {
                let pso_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(&**pso_nax).cast::<AnyObject>()) };
                let grid = MtlSize {
                    width: rows.div_ceil(32),
                    height: 1,
                    depth: 1,
                };
                let tg = MtlSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                };
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                    let _: () =
                        msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () =
                        msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 1usize];
                    let _: () =
                        msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 2usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41BatchBf16Params>(),
                        atIndex: 3usize
                    ];
                    let _: () =
                        msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
                }
                return;
            }
            let pso_obj: &AnyObject = unsafe {
                &*(core::ptr::from_ref(&*rt.pso_bf16_c[cnt_idx]).cast::<AnyObject>())
            };
            let grid = MtlSize {
                width: rows.div_ceil(4),
                height: 1,
                depth: 1,
            };
            let tg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            unsafe {
                let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 2usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchBf16Params>(),
                    atIndex: 3usize
                ];
                let _: () =
                    msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
            }
        }
        Ds41ResidentLinearRef::Ih4Swar {
            swar_words,
            scales,
            rows,
            cols,
            group_size,
            bits_per_4,
        } => {
            let w_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(swar_words.mtl_buf()).cast::<AnyObject>()) };
            let s_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>()) };
            let quads = cols / 4;
            let params = Ds41BatchIh4Params {
                rows: rows as u32,
                cols: cols as u32,
                group_size: group_size as u32,
                bits_per_4: u32::from(bits_per_4),
                words_per_row: (quads * usize::from(bits_per_4)).div_ceil(32) as u32,
                groups_per_row: cols.div_ceil(group_size.max(4)) as u32,
                x_stride: x_stride as u32,
                y_stride: y_stride as u32,
                token_mask,
                round_bf16: rb,
                _pad0: 0,
                _pad1: 0,
            };
            let pow2_grp = group_size >= 8 && group_size.is_power_of_two();
            // Large 4.5 bpw `lm_head` (`rows >= 32768`, `cnt >= 2`): Apple M5 Metal 4 NAX
            // `matmul2d(8, 32, 64)` shares `tg_x` across 32 rows (32x less L1/L2 X traffic)
            // and cuts barriers in half (`K = 64`), beating scalar SIMD with zero routing drift!
            if active_cnt >= 2
                && bits_per_4 == 18
                && (rows >= 32_768 || use_nax)
                && (cols & 63) == 0
                && pow2_grp
                && group_size >= 32
                && let Some(ref pso_b18_nax) = rt.pso_ih4_b18_nax
            {
                let pso_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(&**pso_b18_nax).cast::<AnyObject>()) };
                let grid = MtlSize {
                    width: rows.div_ceil(32),
                    height: 1,
                    depth: 1,
                };
                let tg = MtlSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                };
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                    let _: () =
                        msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () =
                        msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                    let _: () =
                        msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 2usize];
                    let _: () =
                        msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 3usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41BatchIh4Params>(),
                        atIndex: 4usize
                    ];
                    let _: () =
                        msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
                }
                return;
            }
            if use_nax
                && (cols & 31) == 0
                && pow2_grp
                && bits_per_4 >= 4
                && let Some(ref pso_nax) = rt.pso_ih4_nax
            {
                let pso_obj: &AnyObject =
                    unsafe { &*(core::ptr::from_ref(&**pso_nax).cast::<AnyObject>()) };
                let grid = MtlSize {
                    width: rows.div_ceil(32),
                    height: 1,
                    depth: 1,
                };
                let tg = MtlSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                };
                unsafe {
                    let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                    let _: () =
                        msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                    let _: () =
                        msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                    let _: () =
                        msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 2usize];
                    let _: () =
                        msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 3usize];
                    let _: () = msg_send![
                        enc,
                        setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                        length: core::mem::size_of::<Ds41BatchIh4Params>(),
                        atIndex: 4usize
                    ];
                    let _: () =
                        msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
                }
                return;
            }
            let (pso_ref, rows_per_tg) = if bits_per_4 == 4
                && (cols & 31) == 0
                && pow2_grp
                && group_size >= 32
                && (x_stride & 3) == 0
            {
                (
                    &*rt.pso_ih4_b4_c[cnt_idx],
                    if active_cnt >= 2 { 8 } else { 4 },
                )
            } else if bits_per_4 == 6
                && (cols & 63) == 0
                && pow2_grp
                && group_size >= 32
                && (x_stride & 3) == 0
            {
                (
                    &*rt.pso_ih4_b6_c[cnt_idx],
                    if active_cnt >= 2 { 8 } else { 4 },
                )
            } else if bits_per_4 == 16
                && (cols & 15) == 0
                && pow2_grp
                && group_size >= 16
                && (x_stride & 3) == 0
            {
                (
                    &*rt.pso_ih4_b16_c[cnt_idx],
                    if active_cnt >= 2 { 8 } else { 4 },
                )
            } else if bits_per_4 == 18
                && (cols & 63) == 0
                && pow2_grp
                && group_size >= 32
                && (x_stride & 3) == 0
            {
                (&*rt.pso_ih4_b18_c[cnt_idx], 4)
            } else {
                (&*rt.pso_ih4_c[cnt_idx], 4)
            };
            let pso_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(pso_ref).cast::<AnyObject>()) };
            let grid = MtlSize {
                width: rows.div_ceil(rows_per_tg),
                height: 1,
                depth: 1,
            };
            let tg = MtlSize {
                width: 32,
                height: 4,
                depth: 1,
            };
            unsafe {
                let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: x_obj, offset: x_off, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: y_obj, offset: y_off, atIndex: 3usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchIh4Params>(),
                    atIndex: 4usize
                ];
                let _: () =
                    msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn encode_batch_wo_a(
    enc: &AnyObject,
    rt: &Ds41VerifyRuntime,
    wo_a: Ds41ResidentLinearRef<'_>,
    o_groups: usize,
    o_rank: usize,
    group_in: usize,
    m_tokens: usize,
    x_stride: usize,
    y_stride: usize,
    x_q_buf: &ProtocolObject<dyn MTLBuffer>,
    mid_buf: &ProtocolObject<dyn MTLBuffer>,
) -> CoreResult<()> {
    let mid_len = o_groups * o_rank;
    let cnt_idx = m_tokens.clamp(1, 8) - 1;
    let x_q_obj: &AnyObject = unsafe { &*(core::ptr::from_ref(x_q_buf).cast::<AnyObject>()) };
    let mid_obj: &AnyObject = unsafe { &*(core::ptr::from_ref(mid_buf).cast::<AnyObject>()) };
    let grid_a = MtlSize {
        width: mid_len.div_ceil(4),
        height: 1,
        depth: 1,
    };
    let tg_a = MtlSize {
        width: 32,
        height: 4,
        depth: 1,
    };
    match wo_a {
        Ds41ResidentLinearRef::Fp8Block32 {
            weights, scales, ..
        } => {
            let w_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(weights.mtl_buf()).cast::<AnyObject>()) };
            let s_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>()) };
            let params = Ds41BatchWoAFp8Params {
                o_groups: o_groups as u32,
                o_rank: o_rank as u32,
                group_in: group_in as u32,
                scale_cols: group_in.div_ceil(32) as u32,
                m_tokens: m_tokens as u32,
                x_stride: x_stride as u32,
                y_stride: y_stride as u32,
                _pad: 0,
            };
            let pso_obj: &AnyObject = unsafe {
                &*(core::ptr::from_ref(&*rt.pso_wo_a_fp8_c[cnt_idx]).cast::<AnyObject>())
            };
            unsafe {
                let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: x_q_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: mid_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchWoAFp8Params>(),
                    atIndex: 4usize
                ];
                let _: () =
                    msg_send![enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
            }
            Ok(())
        }
        Ds41ResidentLinearRef::Bf16 { data, .. } => {
            let pso_obj: &AnyObject = unsafe {
                &*(core::ptr::from_ref(&*rt.pso_wo_a_bf16_c[cnt_idx]).cast::<AnyObject>())
            };
            let w_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(data.mtl_buf()).cast::<AnyObject>()) };
            let params = Ds41BatchWoABf16Params {
                o_groups: o_groups as u32,
                o_rank: o_rank as u32,
                group_in: group_in as u32,
                m_tokens: m_tokens as u32,
                x_stride: x_stride as u32,
                y_stride: y_stride as u32,
                _pad0: 0,
                _pad1: 0,
            };
            unsafe {
                let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: x_q_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: mid_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchWoABf16Params>(),
                    atIndex: 3usize
                ];
                let _: () =
                    msg_send![enc, dispatchThreadgroups: grid_a, threadsPerThreadgroup: tg_a];
            }
            Ok(())
        }
        Ds41ResidentLinearRef::Ih4Swar {
            swar_words,
            scales,
            group_size,
            bits_per_4,
            ..
        } => {
            let w_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(swar_words.mtl_buf()).cast::<AnyObject>()) };
            let s_obj: &AnyObject =
                unsafe { &*(core::ptr::from_ref(scales.mtl_buf()).cast::<AnyObject>()) };
            let quads = group_in / 4;
            let params = Ds41BatchWoAIh4Params {
                o_groups: o_groups as u32,
                o_rank: o_rank as u32,
                group_in: group_in as u32,
                group_size: group_size as u32,
                bits_per_4: u32::from(bits_per_4),
                words_per_row: (quads * usize::from(bits_per_4)).div_ceil(32) as u32,
                groups_per_row: group_in.div_ceil(group_size.max(4)) as u32,
                m_tokens: m_tokens as u32,
                x_stride: x_stride as u32,
                y_stride: y_stride as u32,
                _pad0: 0,
                _pad1: 0,
            };
            let pso_obj: &AnyObject = unsafe {
                &*(core::ptr::from_ref(&*rt.pso_wo_a_ih4_c[cnt_idx]).cast::<AnyObject>())
            };
            let pow2_grp = group_size >= 16 && group_size.is_power_of_two();
            let use_2row = m_tokens >= 2
                && bits_per_4 == 16
                && (group_in & 15) == 0
                && pow2_grp
                && (o_rank & 1) == 0;
            let grid_ih4 = MtlSize {
                width: if use_2row {
                    mid_len.div_ceil(8)
                } else {
                    mid_len.div_ceil(4)
                },
                height: 1,
                depth: 1,
            };
            unsafe {
                let _: () = msg_send![enc, setComputePipelineState: pso_obj];
                let _: () = msg_send![enc, setBuffer: w_obj, offset: 0usize, atIndex: 0usize];
                let _: () = msg_send![enc, setBuffer: s_obj, offset: 0usize, atIndex: 1usize];
                let _: () = msg_send![enc, setBuffer: x_q_obj, offset: 0usize, atIndex: 2usize];
                let _: () = msg_send![enc, setBuffer: mid_obj, offset: 0usize, atIndex: 3usize];
                let _: () = msg_send![
                    enc,
                    setBytes: core::ptr::from_ref(&params).cast::<c_void>(),
                    length: core::mem::size_of::<Ds41BatchWoAIh4Params>(),
                    atIndex: 4usize
                ];
                let _: () =
                    msg_send![enc, dispatchThreadgroups: grid_ih4, threadsPerThreadgroup: tg_a];
            }
            Ok(())
        }
        Ds41ResidentLinearRef::Mxfp4 { .. } => Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "encode_batch_wo_a",
            "MXFP4 wo_a unsupported",
        )),
    }
}

