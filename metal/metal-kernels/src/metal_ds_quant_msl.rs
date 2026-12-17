//! Embedded Metal Shading Language (`.metal`) quantization kernels for DeepSeek-V4.1,
//! zero-LUT IH-4 SWAR, 2D OutPair VQ, online A8 Hadamard + W4, native MXFP4 + UE8M0,
//! and GGML `IQ2_S` (`Q28`, `Q50`, `Q75`).
//!
//! All five kernels compile natively with Apple Silicon `MTLDevice::newLibraryWithSource`
//! across Metal 2.4 / 3.x (M1..M4) and Metal 4 (M5+ / Apple10).

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

/// Zero-LUT pure-ALU 4D implicit lattice SWAR GEMV (`tv_ds_ih4_swar_gemv_f16_f32`, `Q75`).
///
/// - ZERO `threadgroup` lookup table memory and ZERO shared-memory bank conflicts.
/// - Supports all 9 exact half-bit rates `B_4 in {2, 4, 6, 8, 10, 12, 14, 16, 18}` (`0.5..=4.5 bpw`).
/// - Unpacks `B_4`-bit LSB0 `u32` SWAR bitplanes in scalar registers, executes the exact 8-op
///   4-point Hadamard butterfly `0.5 * scale * H_4 * c`, and accumulates in FP32 via `simd_sum`.
pub const MSL_DS_IH4_SWAR_GEMV_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct DsIh4SwarParams {
    uint rows;
    uint cols;
    uint group_size;
    uint bits_per_4;
    uint words_per_row;
    uint groups_per_row;
    uint _pad0;
    uint _pad1;
};

// Pure-ALU zero-LUT 4D implicit lattice SWAR decode + 8-op 4-point Hadamard butterfly + FP32 GEMV.
// Dispatched with threadsPerThreadgroup = (32, 4, 1) -> 4 output rows per threadgroup.
kernel void tv_ds_ih4_swar_gemv_f16_f32(
    device const uint* SwarWords [[buffer(0)]],
    device const half* Scales [[buffer(1)]],
    device const half* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant DsIh4SwarParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.rows) {
        return;
    }

    uint quads_per_row = p.cols >> 2u;
    uint quads_per_group = p.group_size >> 2u;
    uint b4 = p.bits_per_4;
    uint code_mask = (1u << b4) - 1u;

    device const uint* row_words = SwarWords + ulong(row) * ulong(p.words_per_row);
    device const half* row_scales = Scales + ulong(row) * ulong(p.groups_per_row);
    device const half4* x4 = reinterpret_cast<device const half4*>(X);

    float acc = 0.0f;
    if (b4 == 2u) {
        for (uint q_idx = lane; q_idx < quads_per_row; q_idx += 32u) {
            uint bit_pos = q_idx << 1u;
            uint code = (row_words[bit_pos >> 5u] >> (bit_pos & 31u)) & 0x3u;
            float half_s = 0.5f * float(row_scales[q_idx / quads_per_group]);
            float c0 = float(int(code & 1u) * 2 - 1);
            float c1 = float(int((code >> 1u) & 1u) * 2 - 1);
            float t0 = c0 + c1;
            float t1 = c0 - c1;
            float4 w = half_s * float4(t0, t1, t0, t1);
            float4 xv = float4(x4[q_idx]);
            acc = fma(w.x, xv.x, fma(w.y, xv.y, fma(w.z, xv.z, fma(w.w, xv.w, acc))));
        }
    } else {
        uint b_hi = (b4 + 2u) >> 2u;
        uint b_lo = b4 >> 2u;
        uint shift_lo = b_hi - b_lo;
        uint mask_hi = (1u << b_hi) - 1u;
        uint mask_lo = (1u << b_lo) - 1u;
        int bias_hi = 1 << int(b_hi);
        int bias_lo = 1 << int(b_lo);
        uint sh2 = b_hi * 2u;
        uint sh3 = sh2 + b_lo;

        for (uint q_idx = lane; q_idx < quads_per_row; q_idx += 32u) {
            uint bit_pos = q_idx * b4;
            uint word_idx = bit_pos >> 5u;
            uint bit_off = bit_pos & 31u;
            uint raw = row_words[word_idx] >> bit_off;
            if (bit_off + b4 > 32u) {
                raw |= row_words[word_idx + 1u] << (32u - bit_off);
            }
            uint code = raw & code_mask;

            int q0 = int(code & mask_hi);
            int q1 = int((code >> b_hi) & mask_hi);
            int q2 = int((code >> sh2) & mask_lo);
            int q3 = int((code >> sh3) & mask_lo);

            float c0 = float((q0 * 2 + 1) - bias_hi);
            float c1 = float((q1 * 2 + 1) - bias_hi);
            int lo_scale = 1 << int(shift_lo);
            float c2 = float(((q2 * 2 + 1) - bias_lo) * lo_scale);
            float c3 = float(((q3 * 2 + 1) - bias_lo) * lo_scale);

            // Exact 8-op unnormalized 4-point Hadamard butterfly (H_4 * c).
            float t0 = c0 + c1;
            float t1 = c0 - c1;
            float t2 = c2 + c3;
            float t3 = c2 - c3;
            float half_s = 0.5f * float(row_scales[q_idx / quads_per_group]);
            float4 w = half_s * float4(t0 + t2, t1 + t3, t0 - t2, t1 - t3);
            float4 xv = float4(x4[q_idx]);
            acc = fma(w.x, xv.x, fma(w.y, xv.y, fma(w.z, xv.z, fma(w.w, xv.w, acc))));
        }
    }

    float sum = simd_sum(acc);
    if (lane == 0u) {
        Y[row] = sum;
    }
}
"#;

/// 2D output-row pair VQ GEMV (`tv_ds_pair_gemv_f16_f32`, `Q75`).
///
/// - Uses 16-bit `ushort` codebook indices for `b in 1..=9` so `b == 9` (`0..=511`) NEVER
///   truncates to `uchar`.
/// - `b <= 6` executes in `Fused` mode with cooperative threadgroup codebook staging (`<= 256 B`).
/// - `b >= 7` executes in `DeviceTile` mode reading directly from L1/device codebook memory to
///   avoid threadgroup shared-memory bank contention.
pub const MSL_DS_PAIR_GEMV_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct DsPairGemvParams {
    uint rows;
    uint cols;
    uint bits_per_pair;
    uint tier_mode;
};

// Dispatched with threadsPerThreadgroup = (32, 4, 1) -> 4 output-row pairs (8 rows) per threadgroup.
kernel void tv_ds_pair_gemv_f16_f32(
    device const uchar* PackedIdx [[buffer(0)]],
    device const half2* Codebook [[buffer(1)]],
    device const half* RowScales [[buffer(2)]],
    device const half* X [[buffer(3)]],
    device float* Y [[buffer(4)]],
    constant DsPairGemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    threadgroup half2 tg_codebook[64];

    uint b = p.bits_per_pair;
    uint tid_flat = tptg.y * 32u + tptg.x;
    uint cb_len = 1u << b;
    bool use_fused_tg = (b <= 6u) && (p.tier_mode == 0u);
    if (use_fused_tg && tid_flat < cb_len) {
        tg_codebook[tid_flat] = Codebook[tid_flat];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lane = tptg.x;
    uint pair_rows = (p.rows + 1u) >> 1u;
    uint pair_row = tgid.x * 4u + tptg.y;
    if (pair_row >= pair_rows) {
        return;
    }

    uint mask = (1u << b) - 1u;
    ulong pair_base = ulong(pair_row) * ulong(p.cols);
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint k = lane; k < p.cols; k += 32u) {
        ulong bit_pos = (pair_base + ulong(k)) * ulong(b);
        ulong byte_idx = bit_pos >> 3ul;
        uint bit_off = uint(bit_pos & 7ul);
        uint raw = uint(PackedIdx[byte_idx]);
        if (bit_off + b > 8u) {
            raw |= uint(PackedIdx[byte_idx + 1ul]) << 8u;
        }
        if (bit_off + b > 16u) {
            raw |= uint(PackedIdx[byte_idx + 2ul]) << 16u;
        }
        // Strictly 16-bit ushort index so b=9 (0..=511) never truncates to uchar.
        ushort code_idx = ushort((raw >> bit_off) & mask);
        half2 centroid = use_fused_tg ? tg_codebook[code_idx] : Codebook[code_idx];
        float xv = float(X[k]);
        acc0 = fma(float(centroid.x), xv, acc0);
        acc1 = fma(float(centroid.y), xv, acc1);
    }

    float sum0 = simd_sum(acc0);
    float sum1 = simd_sum(acc1);
    if (lane == 0u) {
        uint r0 = pair_row * 2u;
        uint r1 = r0 + 1u;
        Y[r0] = sum0 * float(RowScales[r0]);
        if (r1 < p.rows) {
            Y[r1] = sum1 * float(RowScales[r1]);
        }
    }
}
"#;

/// Online block Walsh-Hadamard + dynamic `G=32` `FP8 E4M3 + UE8M0` / `INT8` fused activation
/// x W4 dequant GEMV (`tv_a8_hadamard_w4_gemv`, `Q28`).
pub const MSL_A8_HADAMARD_W4_GEMV_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct DsA8HadamardW4Params {
    uint rows;
    uint cols;
    uint act_mode;
    uint use_signs;
};

inline float tv_a8_ue8m0_to_f32(uchar u) {
    if (u == 255u) {
        return as_type<float>(0x7FC00000u);
    }
    if (u == 0u) {
        return as_type<float>(0x00400000u);
    }
    return as_type<float>(uint(u) << 23u);
}

inline uchar tv_a8_f32_to_ue8m0_ceil_pow2(float v) {
    uint bits = as_type<uint>(v);
    uint exp_bits = (bits >> 23u) & 0xFFu;
    uint mant_bits = bits & 0x007FFFFFu;
    if ((bits & 0x80000000u) != 0u || exp_bits == 0xFFu || (exp_bits == 0u && mant_bits == 0u)) {
        return 255u;
    }
    uint biased = (exp_bits == 0u) ? ((bits > 0x00400000u) ? 1u : 0u)
                                   : (exp_bits + ((mant_bits != 0u) ? 1u : 0u));
    return (biased > 254u) ? 255u : uchar(biased);
}

inline uchar tv_a8_f32_to_fp8_e4m3_sat(float val) {
    uint bits = as_type<uint>(val);
    uchar sign = uchar((bits >> 31u) << 7u);
    int exp32 = int((bits >> 23u) & 0xFFu);
    uint mant32 = bits & 0x007FFFFFu;
    if (exp32 == 0xFF) {
        return (mant32 != 0u) ? uchar(sign | 0x7Fu) : uchar(sign | 0x7Eu);
    }
    if (exp32 == 0) {
        return sign;
    }
    int unbiased = exp32 - 127;
    if (unbiased < -10) {
        return sign;
    }
    if (unbiased < -6) {
        uint sig = 0x00800000u | mant32;
        uint shift = uint(14 - unbiased);
        uint q = sig >> shift;
        uint guard_bit = 1u << (shift - 1u);
        bool guard = (sig & guard_bit) != 0u;
        bool sticky = (sig & (guard_bit - 1u)) != 0u;
        bool round_up = guard && (sticky || ((q & 1u) != 0u));
        uint q_r = q + (round_up ? 1u : 0u);
        return (q_r >= 8u) ? uchar(sign | 0x08u) : uchar(sign | uchar(q_r));
    }
    int exp_out = unbiased + 7;
    bool guard = (mant32 & (1u << 19u)) != 0u;
    bool sticky = (mant32 & ((1u << 19u) - 1u)) != 0u;
    bool lsb = ((mant32 >> 20u) & 1u) != 0u;
    uint mant_out = (mant32 >> 20u) + ((guard && (sticky || lsb)) ? 1u : 0u);
    if (mant_out >= 8u) {
        mant_out = 0u;
        exp_out += 1;
    }
    if (exp_out > 15 || (exp_out == 15 && mant_out >= 7u)) {
        return uchar(sign | 0x7Eu);
    }
    return uchar(sign | uchar(exp_out << 3) | uchar(mant_out));
}

inline float tv_a8_fp8_e4m3_to_f32(uchar b) {
    uint sign = uint(b & 0x80u) << 24u;
    uint exp = uint((b >> 3u) & 0x0Fu);
    uint mant = uint(b & 0x07u);
    if (exp == 0u) {
        float v = float(mant) * 0.001953125f;
        return (sign != 0u) ? -v : v;
    }
    if (exp == 15u && mant == 7u) {
        return as_type<float>(0x7FC00000u);
    }
    return as_type<float>(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

inline float tv_simd_fwht32(float v, uint lane) {
    for (uint step = 1u; step < 32u; step <<= 1u) {
        float partner = simd_shuffle_xor(v, ushort(step));
        v = ((lane & step) == 0u) ? (v + partner) : (partner - v);
    }
    return v * 0.17677669529663688f;
}

// Online G=32 Walsh-Hadamard + dynamic FP8 E4M3/UE8M0 (act_mode=0) or INT8 (act_mode=1)
// fused with 18B Q4_0-layout W4 dequantization GEMV.
// Dispatched with threadsPerThreadgroup = (32, 4, 1) -> 4 output rows per threadgroup.
kernel void tv_a8_hadamard_w4_gemv(
    device const uchar* W4 [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device const uchar* SignBits [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant DsA8HadamardW4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.rows) {
        return;
    }

    uint blocks = p.cols >> 5u;
    ulong row_off = ulong(row) * ulong(blocks) * 18ul;
    float acc = 0.0f;

    for (uint b = 0u; b < blocks; ++b) {
        uint col = b * 32u + lane;
        float xv = X[col];
        if (p.use_signs != 0u) {
            uchar sb = SignBits[col >> 3u];
            if (((sb >> (col & 7u)) & 1u) != 0u) {
                xv = -xv;
            }
        }
        float x_rot = tv_simd_fwht32(xv, lane);
        float amax = simd_max(fabs(x_rot));
        float x_quant = 0.0f;
        if (p.act_mode == 0u) {
            float a = max(amax, 1e-4f);
            uchar s_u8 = tv_a8_f32_to_ue8m0_ceil_pow2(a / 448.0f);
            float s_act = tv_a8_ue8m0_to_f32(s_u8);
            uchar q8 = tv_a8_f32_to_fp8_e4m3_sat(clamp(x_rot / s_act, -448.0f, 448.0f));
            x_quant = tv_a8_fp8_e4m3_to_f32(q8) * s_act;
        } else {
            float s_act = amax / 127.0f;
            float q_i = (s_act > 0.0f) ? clamp(rint(x_rot / s_act), -127.0f, 127.0f) : 0.0f;
            x_quant = q_i * s_act;
        }

        device const uchar* blk = W4 + row_off + ulong(b) * 18ul;
        ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8u);
        float d_w = float(as_type<half>(d_bits));
        uchar packed = blk[2u + (lane & 15u)];
        uint nib = (lane < 16u) ? uint(packed & 0x0Fu) : uint((packed >> 4u) & 0x0Fu);
        float w = d_w * float(int(nib) - 8);
        acc = fma(w, x_quant, acc);
    }

    float sum = simd_sum(acc);
    if (lane == 0u) {
        Y[row] = sum;
    }
}
"#;

/// Native DeepSeek-V4.1 `MXFP4 + UE8M0` GEMV (`tv_mxfp4_ue8m0_gemv`, `Q28`).
///
/// - LSB nibble `b & 0x0F` = even column `2j`, MSB nibble `(b >> 4) & 0x0F` = odd column `2j + 1`.
/// - `UE8M0` power-of-two scale decoded directly via `as_type<float>(uint(u) << 23u)`
///   (`u == 0 => 0x00400000`, `2^-127`), direct multiply (never inverted).
pub const MSL_MXFP4_UE8M0_GEMV_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct DsMxfp4Params {
    uint rows;
    uint cols;
    uint packed_cols;
    uint scale_cols;
};

inline float tv_mxfp4_e2m1_to_f32(uint nib) {
    uint mag = nib & 0x07u;
    float v = (mag <= 4u) ? (float(mag) * 0.5f)
            : ((mag == 5u) ? 3.0f : ((mag == 6u) ? 4.0f : 6.0f));
    return ((nib & 0x08u) != 0u) ? -v : v;
}

inline float tv_mxfp4_ue8m0_to_f32(uchar u) {
    if (u == 255u) {
        return as_type<float>(0x7FC00000u);
    }
    if (u == 0u) {
        return as_type<float>(0x00400000u);
    }
    return as_type<float>(uint(u) << 23u);
}

// Dispatched with threadsPerThreadgroup = (32, 4, 1) -> 4 output rows per threadgroup.
kernel void tv_mxfp4_ue8m0_gemv(
    device const uchar* WPacked [[buffer(0)]],
    device const uchar* WScales [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant DsMxfp4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.rows) {
        return;
    }

    device const uchar* row_packed = WPacked + ulong(row) * ulong(p.packed_cols);
    device const uchar* row_scales = WScales + ulong(row) * ulong(p.scale_cols);
    float acc = 0.0f;

    for (uint j = lane; j < p.packed_cols; j += 32u) {
        uint col_even = j << 1u;
        uchar s_byte = row_scales[col_even >> 5u];
        float scale = tv_mxfp4_ue8m0_to_f32(s_byte);
        uchar packed = row_packed[j];
        float w_even = tv_mxfp4_e2m1_to_f32(uint(packed & 0x0Fu)) * scale;
        float w_odd = tv_mxfp4_e2m1_to_f32(uint((packed >> 4u) & 0x0Fu)) * scale;
        acc = fma(w_even, X[col_even], acc);
        acc = fma(w_odd, X[col_even + 1u], acc);
    }

    float sum = simd_sum(acc);
    if (lane == 0u) {
        Y[row] = sum;
    }
}
"#;

/// GGML `IQ2_S` (`256 elems / 82 B`) tiled dequantize + dot GEMV (`tv_iq2_s_gemv`, `Q28`).
pub const MSL_IQ2_S_GEMV_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct DsIq2SParams {
    uint rows;
    uint cols;
    uint blocks_per_row;
    uint _pad;
};

constant ushort TV_IQ2S_GRID_PACKED[1024] = {
    0x0000, 0x0002, 0x0005, 0x0008, 0x000a, 0x0011, 0x0014, 0x0016, 0x0019, 0x0020, 0x0022, 0x0025, 0x0028, 0x0041, 0x0044, 0x0046,
    0x0049, 0x0050, 0x0052, 0x0055, 0x0058, 0x0061, 0x0064, 0x0066, 0x0069, 0x0080, 0x0082, 0x0085, 0x0088, 0x0091, 0x0094, 0x00a0,
    0x00a5, 0x00aa, 0x0101, 0x0104, 0x0106, 0x0109, 0x0110, 0x0112, 0x0115, 0x0118, 0x0121, 0x0124, 0x0140, 0x0142, 0x0145, 0x0148,
    0x0151, 0x0154, 0x0156, 0x0159, 0x0160, 0x0165, 0x0168, 0x0181, 0x0184, 0x0190, 0x0192, 0x0195, 0x01a1, 0x01a4, 0x0200, 0x0202,
    0x0205, 0x0208, 0x0211, 0x0214, 0x0220, 0x022a, 0x0241, 0x0244, 0x0246, 0x0249, 0x0250, 0x0255, 0x0280, 0x0285, 0x028a, 0x0294,
    0x02a2, 0x0401, 0x0404, 0x0406, 0x0409, 0x0410, 0x0412, 0x0415, 0x0418, 0x0421, 0x0424, 0x0426, 0x0429, 0x0440, 0x0442, 0x0445,
    0x0448, 0x044a, 0x0451, 0x0454, 0x0456, 0x0459, 0x0460, 0x0462, 0x0465, 0x0481, 0x0484, 0x0486, 0x0489, 0x0490, 0x0495, 0x0498,
    0x04a1, 0x04a4, 0x0500, 0x0502, 0x0505, 0x0508, 0x050a, 0x0511, 0x0514, 0x0516, 0x0519, 0x0520, 0x0525, 0x0528, 0x0541, 0x0544,
    0x0546, 0x0549, 0x0550, 0x0552, 0x0555, 0x0558, 0x0561, 0x0564, 0x0580, 0x0582, 0x0585, 0x0588, 0x0591, 0x0594, 0x05a0, 0x0601,
    0x0604, 0x0606, 0x0609, 0x0610, 0x0615, 0x0640, 0x0645, 0x0648, 0x0651, 0x0654, 0x0660, 0x0681, 0x0684, 0x0690, 0x0800, 0x0802,
    0x0805, 0x0808, 0x0811, 0x0814, 0x0816, 0x0819, 0x0820, 0x0825, 0x082a, 0x0841, 0x0844, 0x0846, 0x0849, 0x0850, 0x0852, 0x0855,
    0x0858, 0x0861, 0x0864, 0x0880, 0x0885, 0x0894, 0x08aa, 0x0901, 0x0904, 0x0910, 0x0912, 0x0915, 0x0918, 0x0921, 0x0940, 0x0945,
    0x0948, 0x0951, 0x0954, 0x0960, 0x0981, 0x0990, 0x0a00, 0x0a11, 0x0a14, 0x0a22, 0x0a28, 0x0a2a, 0x0a50, 0x0a99, 0x1001, 0x1004,
    0x1006, 0x1009, 0x1010, 0x1012, 0x1015, 0x1018, 0x1021, 0x1024, 0x1026, 0x1040, 0x1042, 0x1045, 0x1048, 0x1051, 0x1054, 0x1056,
    0x1059, 0x1060, 0x1062, 0x1065, 0x1068, 0x1081, 0x1084, 0x1086, 0x1090, 0x1095, 0x1098, 0x10a1, 0x10a4, 0x1100, 0x1102, 0x1105,
    0x1108, 0x110a, 0x1111, 0x1114, 0x1116, 0x1119, 0x1120, 0x1122, 0x1125, 0x1128, 0x1141, 0x1144, 0x1146, 0x1149, 0x1150, 0x1152,
    0x1155, 0x1158, 0x1161, 0x1164, 0x1180, 0x1182, 0x1185, 0x1188, 0x1191, 0x1194, 0x1201, 0x1204, 0x1209, 0x1210, 0x1215, 0x1221,
    0x1224, 0x1240, 0x1245, 0x1251, 0x1254, 0x1281, 0x1284, 0x1290, 0x1400, 0x1402, 0x1405, 0x1408, 0x1411, 0x1414, 0x1416, 0x1419,
    0x1420, 0x1425, 0x1428, 0x1441, 0x1444, 0x1446, 0x1449, 0x1450, 0x1452, 0x1455, 0x1458, 0x1461, 0x1464, 0x1480, 0x1482, 0x1485,
    0x1488, 0x1491, 0x1494, 0x14a0, 0x1501, 0x1504, 0x1506, 0x1509, 0x1510, 0x1512, 0x1515, 0x1518, 0x1521, 0x1524, 0x1540, 0x1542,
    0x1545, 0x1548, 0x1551, 0x1554, 0x1560, 0x1581, 0x1584, 0x1590, 0x1600, 0x1605, 0x1608, 0x1611, 0x1614, 0x1620, 0x1641, 0x1644,
    0x1650, 0x1680, 0x16aa, 0x1801, 0x1804, 0x1806, 0x1809, 0x1810, 0x1815, 0x1818, 0x1821, 0x1840, 0x1842, 0x1845, 0x1848, 0x1851,
    0x1854, 0x1860, 0x1881, 0x1884, 0x1900, 0x1902, 0x1905, 0x1908, 0x1911, 0x1914, 0x1920, 0x1941, 0x1944, 0x1950, 0x1969, 0x19a2,
    0x1a04, 0x1a10, 0x1a40, 0x1a56, 0x2000, 0x2002, 0x2005, 0x2008, 0x2011, 0x2014, 0x2016, 0x2019, 0x2020, 0x2025, 0x202a, 0x2041,
    0x2044, 0x2050, 0x2052, 0x2055, 0x2064, 0x2080, 0x208a, 0x2094, 0x20aa, 0x2101, 0x2104, 0x2110, 0x2112, 0x2115, 0x2121, 0x2140,
    0x2142, 0x2145, 0x2151, 0x2154, 0x2160, 0x2181, 0x2184, 0x2190, 0x2200, 0x220a, 0x2222, 0x2228, 0x222a, 0x2244, 0x2250, 0x2288,
    0x228a, 0x22a8, 0x2401, 0x2404, 0x2406, 0x2409, 0x2410, 0x2415, 0x2418, 0x2421, 0x2424, 0x2440, 0x2442, 0x2445, 0x2448, 0x2451,
    0x2454, 0x2460, 0x2481, 0x2484, 0x2490, 0x2500, 0x2505, 0x2508, 0x2511, 0x2514, 0x2520, 0x2541, 0x2544, 0x2550, 0x2566, 0x2580,
    0x2601, 0x2604, 0x2610, 0x2640, 0x2659, 0x2800, 0x2805, 0x2811, 0x2814, 0x2841, 0x2844, 0x2850, 0x288a, 0x28aa, 0x2901, 0x2904,
    0x2910, 0x2995, 0x2a0a, 0x2a22, 0x2a64, 0x2a88, 0x2a8a, 0x4001, 0x4004, 0x4006, 0x4009, 0x4010, 0x4012, 0x4015, 0x4018, 0x401a,
    0x4021, 0x4024, 0x4026, 0x4040, 0x4042, 0x4045, 0x4048, 0x404a, 0x4051, 0x4054, 0x4056, 0x4059, 0x4060, 0x4062, 0x4065, 0x4081,
    0x4084, 0x4090, 0x4095, 0x4098, 0x40a1, 0x40a4, 0x4100, 0x4102, 0x4105, 0x4108, 0x4111, 0x4114, 0x4116, 0x4119, 0x4120, 0x4122,
    0x4125, 0x4141, 0x4144, 0x4146, 0x4149, 0x4150, 0x4152, 0x4155, 0x4158, 0x4161, 0x4164, 0x4180, 0x4182, 0x4185, 0x4188, 0x4191,
    0x4194, 0x41a0, 0x4201, 0x4204, 0x4210, 0x4212, 0x4215, 0x4218, 0x4224, 0x4240, 0x4245, 0x4248, 0x4251, 0x4254, 0x4260, 0x4281,
    0x4284, 0x4400, 0x4402, 0x4405, 0x4408, 0x440a, 0x4411, 0x4414, 0x4416, 0x4419, 0x4420, 0x4422, 0x4425, 0x4428, 0x4441, 0x4444,
    0x4446, 0x4449, 0x4450, 0x4452, 0x4455, 0x4458, 0x4461, 0x4464, 0x4480, 0x4482, 0x4485, 0x4488, 0x4491, 0x4494, 0x44a0, 0x4501,
    0x4504, 0x4506, 0x4509, 0x4510, 0x4512, 0x4515, 0x4518, 0x4521, 0x4524, 0x4540, 0x4542, 0x4545, 0x4548, 0x4551, 0x4554, 0x4560,
    0x456a, 0x4581, 0x4584, 0x4590, 0x4600, 0x4602, 0x4605, 0x4608, 0x4611, 0x4614, 0x4620, 0x4641, 0x4644, 0x4650, 0x4680, 0x46a5,
    0x4801, 0x4804, 0x4809, 0x4810, 0x4812, 0x4815, 0x4818, 0x4821, 0x4824, 0x4840, 0x4842, 0x4845, 0x4848, 0x4851, 0x4854, 0x4860,
    0x4884, 0x4890, 0x4900, 0x4902, 0x4905, 0x4908, 0x4911, 0x4914, 0x4920, 0x4941, 0x4944, 0x4950, 0x4980, 0x4996, 0x4a01, 0x4a04,
    0x4a10, 0x4a40, 0x5000, 0x5002, 0x5005, 0x5008, 0x5011, 0x5014, 0x5016, 0x5019, 0x5020, 0x5022, 0x5025, 0x5028, 0x5041, 0x5044,
    0x5046, 0x5049, 0x5050, 0x5052, 0x5055, 0x5058, 0x5061, 0x5064, 0x5080, 0x5082, 0x5085, 0x5088, 0x5091, 0x5094, 0x5101, 0x5104,
    0x5106, 0x5109, 0x5110, 0x5112, 0x5115, 0x5118, 0x5121, 0x5124, 0x5140, 0x5142, 0x5145, 0x5148, 0x5151, 0x5154, 0x5160, 0x5181,
    0x5184, 0x5190, 0x5200, 0x5205, 0x5208, 0x5211, 0x5214, 0x5220, 0x5241, 0x5244, 0x5250, 0x5269, 0x5280, 0x5401, 0x5404, 0x5406,
    0x5409, 0x5410, 0x5412, 0x5415, 0x5418, 0x5421, 0x5424, 0x5440, 0x5442, 0x5445, 0x5448, 0x5451, 0x5454, 0x5460, 0x5481, 0x5484,
    0x5490, 0x5500, 0x5502, 0x5505, 0x5508, 0x5511, 0x5514, 0x5520, 0x5541, 0x5544, 0x5550, 0x5580, 0x5601, 0x5604, 0x5610, 0x5626,
    0x5640, 0x5800, 0x5802, 0x5805, 0x5808, 0x5811, 0x5814, 0x5820, 0x5841, 0x5844, 0x5850, 0x585a, 0x5880, 0x5901, 0x5904, 0x5910,
    0x5940, 0x5a00, 0x5a19, 0x5a85, 0x5aa8, 0x6001, 0x6004, 0x6006, 0x6010, 0x6012, 0x6015, 0x6018, 0x6021, 0x6024, 0x6040, 0x6045,
    0x6048, 0x6051, 0x6054, 0x6060, 0x6084, 0x6090, 0x6100, 0x6102, 0x6105, 0x6108, 0x6111, 0x6114, 0x6120, 0x6141, 0x6144, 0x6150,
    0x6180, 0x6199, 0x6204, 0x6210, 0x6240, 0x6256, 0x62a1, 0x6400, 0x6405, 0x6408, 0x6411, 0x6414, 0x6420, 0x6441, 0x6444, 0x6450,
    0x6480, 0x6501, 0x6504, 0x6510, 0x6540, 0x654a, 0x6568, 0x6592, 0x6600, 0x6694, 0x6801, 0x6804, 0x6810, 0x6865, 0x6898, 0x6900,
    0x692a, 0x6a42, 0x6aa1, 0x8000, 0x8002, 0x8005, 0x8008, 0x8011, 0x8014, 0x8019, 0x8020, 0x8025, 0x8041, 0x8044, 0x8050, 0x8052,
    0x8055, 0x8058, 0x8061, 0x8080, 0x8085, 0x8091, 0x8094, 0x8101, 0x8104, 0x8109, 0x8110, 0x8112, 0x8115, 0x8118, 0x8121, 0x8124,
    0x8140, 0x8142, 0x8145, 0x8148, 0x8151, 0x8154, 0x8181, 0x8184, 0x8190, 0x81a9, 0x8200, 0x8205, 0x820a, 0x8211, 0x8214, 0x8241,
    0x8244, 0x8250, 0x8401, 0x8404, 0x8406, 0x8409, 0x8410, 0x8412, 0x8415, 0x8418, 0x8421, 0x8440, 0x8442, 0x8445, 0x8448, 0x8451,
    0x8454, 0x8460, 0x8481, 0x8484, 0x8490, 0x8500, 0x8502, 0x8505, 0x8508, 0x8511, 0x8514, 0x8520, 0x8541, 0x8544, 0x8550, 0x8580,
    0x858a, 0x8601, 0x8604, 0x8610, 0x8629, 0x8640, 0x8800, 0x8805, 0x8811, 0x8814, 0x8841, 0x8844, 0x8850, 0x88a2, 0x8901, 0x8904,
    0x8940, 0x8965, 0x8a22, 0x8a58, 0x8a5a, 0x8a82, 0x8aa2, 0x9001, 0x9004, 0x9009, 0x9010, 0x9012, 0x9015, 0x9018, 0x9024, 0x9040,
    0x9042, 0x9045, 0x9048, 0x9051, 0x9054, 0x9060, 0x9081, 0x9084, 0x9090, 0x9100, 0x9105, 0x9111, 0x9114, 0x9141, 0x9144, 0x9150,
    0x915a, 0x9201, 0x9204, 0x9210, 0x9240, 0x92a6, 0x9400, 0x9402, 0x9405, 0x9408, 0x9411, 0x9414, 0x9420, 0x9441, 0x9444, 0x9450,
    0x9480, 0x9496, 0x9501, 0x9504, 0x9510, 0x9540, 0x9598, 0x95a1, 0x9600, 0x9646, 0x9664, 0x9801, 0x9804, 0x9810, 0x9826, 0x9840,
    0x98a9, 0x9900, 0x9949, 0x9952, 0x9a90, 0xa000, 0xa005, 0xa00a, 0xa014, 0xa022, 0xa02a, 0xa041, 0xa044, 0xa050, 0xa0a2, 0xa0aa,
    0xa140, 0xa165, 0xa202, 0xa20a, 0xa222, 0xa228, 0xa22a, 0xa282, 0xa288, 0xa28a, 0xa2a8, 0xa401, 0xa404, 0xa410, 0xa440, 0xa489,
    0xa4a4, 0xa500, 0xa519, 0xa651, 0xa80a, 0xa828, 0xa8a2, 0xa954, 0xa986, 0xaa08, 0xaa0a, 0xaa20, 0xaa22, 0xaa28, 0xaa88, 0xaaaa
};

// Tiled 256-elem / 82-byte IQ2_S dequantize + FP32 dot kernel.
// Each 32-lane simdgroup decodes 1 full 256-element block per iteration (8 elements per lane).
// Dispatched with threadsPerThreadgroup = (32, 4, 1) -> 4 output rows per threadgroup.
kernel void tv_iq2_s_gemv(
    device const uchar* WIq2s [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant DsIq2SParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tptg [[thread_position_in_threadgroup]])
{
    uint lane = tptg.x;
    uint row = tgid.x * 4u + tptg.y;
    if (row >= p.rows) {
        return;
    }

    uint ib32 = lane >> 2u;
    uint l = lane & 3u;
    ulong row_off = ulong(row) * ulong(p.blocks_per_row) * 82ul;
    float acc = 0.0f;

    for (uint b = 0u; b < p.blocks_per_row; ++b) {
        device const uchar* blk = WIq2s + row_off + ulong(b) * 82ul;
        ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8u);
        float d = float(as_type<half>(d_bits));

        uchar sc_byte = blk[74u + ib32];
        float sc_nib = (l < 2u) ? float(sc_byte & 0x0Fu) : float(sc_byte >> 4u);
        float dl = d * (0.5f + sc_nib) * 0.25f;

        uint idx_lo = uint(blk[2u + ib32 * 4u + l]);
        uchar qh_byte = blk[66u + ib32];
        uint idx_hi = (uint((qh_byte >> (2u * l)) & 0x03u)) << 8u;
        ushort packed_g = TV_IQ2S_GRID_PACKED[(idx_lo | idx_hi) & 0x3FFu];
        uchar sign_byte = blk[34u + ib32 * 4u + l];

        uint x_base = b * 256u + ib32 * 32u + l * 8u;
        float sub = 0.0f;
        for (uint j = 0u; j < 8u; ++j) {
            uint sym = uint((packed_g >> (2u * j)) & 0x03u);
            float mag = (sym == 0u) ? 8.0f : ((sym == 1u) ? 25.0f : 43.0f);
            float sgn = ((sign_byte & uchar(1u << j)) != 0u) ? -1.0f : 1.0f;
            sub = fma(mag * sgn, X[x_base + j], sub);
        }
        acc = fma(dl, sub, acc);
    }

    float sum = simd_sum(acc);
    if (lane == 0u) {
        Y[row] = sum;
    }
}
"#;

/// Metadata descriptor for one DeepSeek / unified-quant Metal MSL kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DsQuantMslKernelSpec {
    pub entry_point: &'static str,
    pub format_id: &'static str,
    pub uses_threadgroup_lut: bool,
    pub supports_metal4_nax_companion: bool,
    pub msl_source: &'static str,
}

static DS_QUANT_MSL_CATALOG: [DsQuantMslKernelSpec; 5] = [
    DsQuantMslKernelSpec {
        entry_point: "tv_ds_ih4_swar_gemv_f16_f32",
        format_id: "tv.ds_ih4_swar_v1",
        uses_threadgroup_lut: false,
        supports_metal4_nax_companion: true,
        msl_source: MSL_DS_IH4_SWAR_GEMV_SOURCE,
    },
    DsQuantMslKernelSpec {
        entry_point: "tv_ds_pair_gemv_f16_f32",
        format_id: "tv.ds_pair_v1",
        uses_threadgroup_lut: true,
        supports_metal4_nax_companion: true,
        msl_source: MSL_DS_PAIR_GEMV_SOURCE,
    },
    DsQuantMslKernelSpec {
        entry_point: "tv_a8_hadamard_w4_gemv",
        format_id: "tv.a8_hadamard_w4_v1",
        uses_threadgroup_lut: false,
        supports_metal4_nax_companion: true,
        msl_source: MSL_A8_HADAMARD_W4_GEMV_SOURCE,
    },
    DsQuantMslKernelSpec {
        entry_point: "tv_mxfp4_ue8m0_gemv",
        format_id: "ds.mxfp4_ue8m0_v1",
        uses_threadgroup_lut: false,
        supports_metal4_nax_companion: true,
        msl_source: MSL_MXFP4_UE8M0_GEMV_SOURCE,
    },
    DsQuantMslKernelSpec {
        entry_point: "tv_iq2_s_gemv",
        format_id: "ggml.iq2_s_v1",
        uses_threadgroup_lut: false,
        supports_metal4_nax_companion: false,
        msl_source: MSL_IQ2_S_GEMV_SOURCE,
    },
];

/// Returns all 5 embedded DeepSeek / unified-quant Metal MSL kernel descriptors.
#[must_use]
pub const fn ds_quant_msl_catalog() -> &'static [DsQuantMslKernelSpec] {
    &DS_QUANT_MSL_CATALOG
}

/// Looks up a DeepSeek / unified-quant MSL kernel spec by its exact entry point.
#[must_use]
pub fn find_ds_quant_msl_kernel(entry_point: &str) -> Option<&'static DsQuantMslKernelSpec> {
    DS_QUANT_MSL_CATALOG
        .iter()
        .find(|spec| spec.entry_point == entry_point)
}

/// Statically verifies that `tv_ds_ih4_swar_gemv_f16_f32` uses ZERO `threadgroup` LUT memory
/// and ZERO shared-memory bank-conflict tables (`Q75`).
pub fn verify_ih4_msl_zero_lut(msl_source: &str) -> CoreResult<()> {
    if !msl_source.contains("kernel void tv_ds_ih4_swar_gemv_f16_f32") {
        return Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "verify_ih4_msl_zero_lut",
            "missing tv_ds_ih4_swar_gemv_f16_f32 entry point",
        ));
    }
    if msl_source.contains("threadgroup ") || msl_source.contains("threadgroup_barrier") {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "verify_ih4_msl_zero_lut",
            "IH-4 SWAR kernel must declare zero threadgroup LUT memory",
        ));
    }
    Ok(())
}

/// Statically verifies that `tv_ds_pair_gemv_f16_f32` indexes its codebook with 16-bit `ushort`
/// so `b == 9` (`0..=511`) never truncates to 8-bit `uchar` (`Q75`).
pub fn verify_pair_msl_u16_index(msl_source: &str) -> CoreResult<()> {
    if !msl_source.contains("kernel void tv_ds_pair_gemv_f16_f32") {
        return Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "verify_pair_msl_u16_index",
            "missing tv_ds_pair_gemv_f16_f32 entry point",
        ));
    }
    if !msl_source.contains("ushort code_idx") {
        return Err(CoreError::quant(
            QuantErrorCode::CodebookInvalid,
            "verify_pair_msl_u16_index",
            "OutPair MSL kernel must use 16-bit ushort code_idx so b=9 never truncates to uchar",
        ));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn metal_ds_quant_msl_catalog_structural_contracts() {
        let cat = ds_quant_msl_catalog();
        assert_eq!(cat.len(), 5);
        for spec in cat {
            assert!(spec.msl_source.contains("#include <metal_stdlib>"));
            assert!(spec.msl_source.contains(spec.entry_point));
            assert!(find_ds_quant_msl_kernel(spec.entry_point).is_some());
        }
        verify_ih4_msl_zero_lut(MSL_DS_IH4_SWAR_GEMV_SOURCE).unwrap();
        verify_pair_msl_u16_index(MSL_DS_PAIR_GEMV_SOURCE).unwrap();
        assert!(MSL_MXFP4_UE8M0_GEMV_SOURCE.contains("uint(u) << 23u"));
        assert!(MSL_A8_HADAMARD_W4_GEMV_SOURCE.contains("simd_shuffle_xor"));
        assert!(MSL_IQ2_S_GEMV_SOURCE.contains("TV_IQ2S_GRID_PACKED[1024]"));
    }

    #[test]
    fn metal_ds_quant_msl_rejects_threadgroup_lut_in_ih4_and_u8_pair_index() {
        let bad_ih4 = "kernel void tv_ds_ih4_swar_gemv_f16_f32() { threadgroup float lut[64]; }";
        assert_eq!(
            verify_ih4_msl_zero_lut(bad_ih4).unwrap_err().quant_code(),
            Some(QuantErrorCode::DomainMismatch)
        );
        let bad_pair = "kernel void tv_ds_pair_gemv_f16_f32() { uchar code_idx = 0; }";
        assert_eq!(
            verify_pair_msl_u16_index(bad_pair)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::CodebookInvalid)
        );
    }
}
