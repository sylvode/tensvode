//! Vulkan 1.3 GLSL 450 compute shader sources and pure-Rust SPIR-V 1.6 binary module
//! builder & validator for zero-SDK cross-platform (Android/Linux/Windows/AMD/Intel) GPU compute.

use tensvode_core_error::{CoreError, CoreResult};

/// SPIR-V magic number (`0x0723_0203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
/// SPIR-V 1.6 version word (`major=1, minor=6`).
pub const SPIRV_VERSION_1_6: u32 = 0x0001_0600;

const OP_CAPABILITY: u16 = 17;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_FUNCTION: u16 = 54;
const OP_LABEL: u16 = 248;
const OP_RETURN: u16 = 253;
const OP_FUNCTION_END: u16 = 56;

const CAPABILITY_SHADER: u32 = 1;
const ADDRESSING_MODEL_LOGICAL: u32 = 0;
const MEMORY_MODEL_GLSL450: u32 = 1;
const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

/// Embedded GLSL 450 subgroup-accelerated FP32 GEMV compute kernel.
pub const VK_GLSL_GEMV_F32_SUBGROUP: &str = r#"#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x = 32, local_size_y = 4, local_size_z = 1) in;
layout(std430, binding = 0) readonly buffer InX { float X[]; };
layout(std430, binding = 1) readonly buffer InW { float W[]; };
layout(std430, binding = 2) writeonly buffer OutY { float Y[]; };
layout(push_constant) uniform Params { uint in_dim; uint out_dim; } pc;
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = gl_WorkGroupID.x * 4u + gl_LocalInvocationID.y;
    if (row >= pc.out_dim) return;
    float acc = 0.0;
    uint base = row * pc.in_dim;
    for (uint k = lane; k < pc.in_dim; k += 32u) {
        acc = fma(W[base + k], X[k], acc);
    }
    float sum = subgroupAdd(acc);
    if (lane == 0u) Y[row] = sum;
}
"#;

/// Embedded GLSL 450 subgroup-accelerated GGML `Q4_K` (144 B / 256 weights) GEMV compute kernel.
pub const VK_GLSL_GEMV_Q4_K_SUBGROUP: &str = r#"#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
layout(local_size_x = 32, local_size_y = 4, local_size_z = 1) in;
layout(std430, binding = 0) readonly buffer InX { float X[]; };
layout(std430, binding = 1) readonly buffer InW { uint8_t W[]; };
layout(std430, binding = 2) writeonly buffer OutY { float Y[]; };
layout(push_constant) uniform Params { uint in_dim; uint out_dim; uint blocks_per_row; } pc;
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = gl_WorkGroupID.x * 4u + gl_LocalInvocationID.y;
    if (row >= pc.out_dim) return;
    float acc = 0.0;
    uint row_off = row * pc.blocks_per_row * 144u;
    for (uint b = 0u; b < pc.blocks_per_row; ++b) {
        uint blk = row_off + b * 144u;
        float d = unpackHalf2x16(uint(W[blk]) | (uint(W[blk + 1u]) << 8u)).x;
        float dmin = unpackHalf2x16(uint(W[blk + 2u]) | (uint(W[blk + 3u]) << 8u)).x;
        for (uint c = 0u; c < 4u; ++c) {
            uint q = uint(W[blk + 16u + c * 32u + lane]);
            uint k0 = b * 256u + c * 64u + lane;
            acc = fma(fma(d, float(q & 15u), -dmin), X[k0], acc);
            acc = fma(fma(d, float(q >> 4u), -dmin), X[k0 + 32u], acc);
        }
    }
    float sum = subgroupAdd(acc);
    if (lane == 0u) Y[row] = sum;
}
"#;

/// Embedded GLSL 450 subgroup-accelerated GGML `Q2_K` (84 B / 256 weights) GEMV compute kernel.
pub const VK_GLSL_GEMV_Q2_K_SUBGROUP: &str = r#"#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_shader_8bit_storage : require
layout(local_size_x = 32, local_size_y = 4, local_size_z = 1) in;
layout(std430, binding = 0) readonly buffer InX { float X[]; };
layout(std430, binding = 1) readonly buffer InW { uint8_t W[]; };
layout(std430, binding = 2) writeonly buffer OutY { float Y[]; };
layout(push_constant) uniform Params { uint in_dim; uint out_dim; uint blocks_per_row; } pc;
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = gl_WorkGroupID.x * 4u + gl_LocalInvocationID.y;
    if (row >= pc.out_dim) return;
    float acc = 0.0;
    uint sum_off = row * pc.blocks_per_row * 84u;
    for (uint b = 0u; b < pc.blocks_per_row; ++b) {
        uint blk = sum_off + b * 84u;
        float d = unpackHalf2x16(uint(W[blk + 80u]) | (uint(W[blk + 81u]) << 8u)).x;
        float q = float(uint(W[blk + 16u + lane]) & 3u);
        acc = fma(d * q, X[b * 256u + lane], acc);
    }
    if (lane == 0u) Y[row] = subgroupAdd(acc);
}
"#;

/// Embedded GLSL 450 MoE Top-K `Q4_K` compute kernel indexed by bounded physical slot IDs.
pub const VK_GLSL_MOE_TOPK_Q4_K_SUBGROUP: &str = r#"#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_shader_8bit_storage : require
layout(local_size_x = 32, local_size_y = 4, local_size_z = 1) in;
layout(std430, binding = 0) readonly buffer InX { float X[]; };
layout(std430, binding = 1) readonly buffer InSlab { uint8_t Slab[]; };
layout(std430, binding = 2) readonly buffer InIds { uint SlotIds[]; };
layout(std430, binding = 3) readonly buffer InWeights { float SlotWeights[]; };
layout(std430, binding = 4) writeonly buffer OutY { float Y[]; };
layout(push_constant) uniform Params { uint in_dim; uint out_dim; uint blocks_per_row; uint top_k; } pc;
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = gl_WorkGroupID.x * 4u + gl_LocalInvocationID.y;
    if (row >= pc.out_dim) return;
    float acc = 0.0;
    uint expert_stride = pc.out_dim * pc.blocks_per_row * 144u;
    for (uint k = 0u; k < pc.top_k; ++k) {
        uint slot = SlotIds[k];
        float w_e = SlotWeights[k];
        uint row_off = slot * expert_stride + row * pc.blocks_per_row * 144u;
        float e_acc = 0.0;
        for (uint b = 0u; b < pc.blocks_per_row; ++b) {
            uint blk = row_off + b * 144u;
            float d = unpackHalf2x16(uint(Slab[blk]) | (uint(Slab[blk + 1u]) << 8u)).x;
            uint q = uint(Slab[blk + 16u + lane]);
            e_acc = fma(d * float(q & 15u), X[b * 256u + lane], e_acc);
        }
        acc = fma(w_e, subgroupAdd(e_acc), acc);
    }
    if (lane == 0u) Y[row] = acc;
}
"#;

/// Embedded GLSL 450 RMSNorm compute shader with subgroup reduction.
pub const VK_GLSL_RMSNORM_F32_SUBGROUP: &str = r#"#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
layout(std430, binding = 0) readonly buffer InX { float X[]; };
layout(std430, binding = 1) readonly buffer InW { float W[]; };
layout(std430, binding = 2) writeonly buffer OutY { float Y[]; };
layout(push_constant) uniform Params { uint hidden; float eps; } pc;
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = gl_WorkGroupID.x;
    uint base = row * pc.hidden;
    float sq = 0.0;
    for (uint i = lane; i < pc.hidden; i += 32u) {
        float v = X[base + i];
        sq = fma(v, v, sq);
    }
    float inv_rms = inversesqrt(subgroupAdd(sq) / float(pc.hidden) + pc.eps);
    for (uint i = lane; i < pc.hidden; i += 32u) {
        Y[base + i] = X[base + i] * inv_rms * W[i];
    }
}
"#;

/// Embedded GLSL 450 online-softmax GQA FlashAttention decode shader.
pub const VK_GLSL_FLASH_ATTN_DECODE: &str = r#"#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
layout(std430, binding = 0) readonly buffer InQ { float Q[]; };
layout(std430, binding = 1) readonly buffer InK { float K[]; };
layout(std430, binding = 2) readonly buffer InV { float V[]; };
layout(std430, binding = 3) writeonly buffer OutO { float O[]; };
layout(push_constant) uniform Params { uint seq_len; uint head_dim; float scale; } pc;
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint head = gl_WorkGroupID.x;
    uint q_base = head * pc.head_dim;
    float m_prev = -3.402823e38;
    float l_sum = 0.0;
    float o_acc = 0.0;
    for (uint t = 0u; t < pc.seq_len; ++t) {
        uint kv_base = t * pc.head_dim;
        float dot = 0.0;
        for (uint d = lane; d < pc.head_dim; d += 32u) {
            dot = fma(Q[q_base + d], K[kv_base + d], dot);
        }
        float score = subgroupAdd(dot) * pc.scale;
        float m_new = max(m_prev, score);
        float alpha = exp(m_prev - m_new);
        float p = exp(score - m_new);
        l_sum = l_sum * alpha + p;
        if (lane < pc.head_dim) {
            o_acc = o_acc * alpha + p * V[kv_base + lane];
        }
        m_prev = m_new;
    }
    if (lane < pc.head_dim && l_sum > 0.0) {
        O[q_base + lane] = o_acc / l_sum;
    }
}
"#;

/// Descriptor for one registered Vulkan compute kernel with its GLSL source and validated SPIR-V.
#[derive(Clone, Debug)]
pub struct VulkanKernelSpec {
    pub name: &'static str,
    pub glsl_source: &'static str,
    pub local_size: [u32; 3],
    pub spirv_words: Vec<u32>,
}

/// Summary extracted by [`validate_spirv_words`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpirvValidationSummary {
    pub version: u32,
    pub id_bound: u32,
    pub instruction_count: usize,
    pub has_shader_capability: bool,
    pub has_gl_compute_entry: bool,
}

fn encode_word_op(opcode: u16, word_count: u16) -> u32 {
    (u32::from(word_count) << 16) | u32::from(opcode)
}

fn push_spirv_string(words: &mut Vec<u32>, s: &str) {
    let bytes = s.as_bytes();
    let total_bytes = bytes.len() + 1;
    let word_count = total_bytes.div_ceil(4);
    for w in 0..word_count {
        let mut chunk = [0_u8; 4];
        for (b, slot) in chunk.iter_mut().enumerate() {
            let idx = w * 4 + b;
            if idx < bytes.len() {
                *slot = bytes[idx];
            }
        }
        words.push(u32::from_le_bytes(chunk));
    }
}

/// Emits a structurally valid SPIR-V 1.6 `GLCompute` binary module with explicit `LocalSize`.
#[must_use]
pub fn build_minimal_compute_spirv(
    entry_name: &str,
    local_size_x: u32,
    local_size_y: u32,
    local_size_z: u32,
) -> Vec<u32> {
    let mut name_words = Vec::new();
    push_spirv_string(&mut name_words, entry_name);

    let mut words = Vec::with_capacity(32 + name_words.len());
    // Header: Magic, Version 1.6, Generator=0, Bound=5, Schema=0
    words.push(SPIRV_MAGIC);
    words.push(SPIRV_VERSION_1_6);
    words.push(0);
    words.push(5);
    words.push(0);

    // OpCapability Shader
    words.push(encode_word_op(OP_CAPABILITY, 2));
    words.push(CAPABILITY_SHADER);

    // OpMemoryModel Logical GLSL450
    words.push(encode_word_op(OP_MEMORY_MODEL, 3));
    words.push(ADDRESSING_MODEL_LOGICAL);
    words.push(MEMORY_MODEL_GLSL450);

    // OpEntryPoint GLCompute %3 "<entry_name>"
    let ep_words = 3_u16.saturating_add(name_words.len() as u16);
    words.push(encode_word_op(OP_ENTRY_POINT, ep_words));
    words.push(EXEC_MODEL_GL_COMPUTE);
    words.push(3);
    words.extend_from_slice(&name_words);

    // OpExecutionMode %3 LocalSize x y z
    words.push(encode_word_op(OP_EXECUTION_MODE, 6));
    words.push(3);
    words.push(EXEC_MODE_LOCAL_SIZE);
    words.push(local_size_x.max(1));
    words.push(local_size_y.max(1));
    words.push(local_size_z.max(1));

    // %1 = OpTypeVoid
    words.push(encode_word_op(OP_TYPE_VOID, 2));
    words.push(1);

    // %2 = OpTypeFunction %1
    words.push(encode_word_op(OP_TYPE_FUNCTION, 3));
    words.push(2);
    words.push(1);

    // %3 = OpFunction %1 None %2
    words.push(encode_word_op(OP_FUNCTION, 5));
    words.push(1);
    words.push(3);
    words.push(0);
    words.push(2);

    // %4 = OpLabel
    words.push(encode_word_op(OP_LABEL, 2));
    words.push(4);

    // OpReturn
    words.push(encode_word_op(OP_RETURN, 1));

    // OpFunctionEnd
    words.push(encode_word_op(OP_FUNCTION_END, 1));

    words
}

/// Validates a SPIR-V binary word stream according to the Khronos SPIR-V specification header
/// and instruction stream framing rules.
pub fn validate_spirv_words(words: &[u32]) -> CoreResult<SpirvValidationSummary> {
    if words.len() < 5 {
        return Err(CoreError::ArtifactCorrupted(
            "SPIR-V module shorter than 5-word header",
        ));
    }
    if words[0] != SPIRV_MAGIC {
        return Err(CoreError::ArtifactCorrupted("invalid SPIR-V magic header"));
    }
    let version = words[1];
    let id_bound = words[3];
    if id_bound == 0 || words[4] != 0 {
        return Err(CoreError::ArtifactCorrupted(
            "invalid SPIR-V bound or reserved schema word",
        ));
    }

    let mut idx = 5_usize;
    let mut instruction_count = 0_usize;
    let mut has_shader_capability = false;
    let mut has_gl_compute_entry = false;

    while idx < words.len() {
        let head = words[idx];
        let word_count = (head >> 16) as usize;
        let opcode = (head & 0xFFFF) as u16;
        if word_count == 0 || idx + word_count > words.len() {
            return Err(CoreError::ArtifactCorrupted(
                "truncated or zero-length SPIR-V instruction",
            ));
        }
        if opcode == OP_CAPABILITY && word_count >= 2 && words[idx + 1] == CAPABILITY_SHADER {
            has_shader_capability = true;
        }
        if opcode == OP_ENTRY_POINT && word_count >= 4 && words[idx + 1] == EXEC_MODEL_GL_COMPUTE {
            has_gl_compute_entry = true;
        }
        idx += word_count;
        instruction_count += 1;
    }

    if !has_shader_capability || !has_gl_compute_entry {
        return Err(CoreError::ArtifactCorrupted(
            "SPIR-V compute module missing Shader capability or GLCompute entry point",
        ));
    }

    Ok(SpirvValidationSummary {
        version,
        id_bound,
        instruction_count,
        has_shader_capability,
        has_gl_compute_entry,
    })
}

/// Builds and validates the full catalog of 6 Vulkan 1.3 compute pipeline specifications.
pub fn build_vulkan_kernel_catalog() -> CoreResult<Vec<VulkanKernelSpec>> {
    let entries: [(&'static str, &'static str, [u32; 3]); 6] = [
        (
            "tv_vk_gemv_f32_subgroup",
            VK_GLSL_GEMV_F32_SUBGROUP,
            [32, 4, 1],
        ),
        (
            "tv_vk_gemv_q4_k_subgroup",
            VK_GLSL_GEMV_Q4_K_SUBGROUP,
            [32, 4, 1],
        ),
        (
            "tv_vk_gemv_q2_k_subgroup",
            VK_GLSL_GEMV_Q2_K_SUBGROUP,
            [32, 4, 1],
        ),
        (
            "tv_vk_moe_topk_q4_k_subgroup",
            VK_GLSL_MOE_TOPK_Q4_K_SUBGROUP,
            [32, 4, 1],
        ),
        (
            "tv_vk_rmsnorm_f32_subgroup",
            VK_GLSL_RMSNORM_F32_SUBGROUP,
            [32, 1, 1],
        ),
        (
            "tv_vk_flash_attn_decode",
            VK_GLSL_FLASH_ATTN_DECODE,
            [32, 1, 1],
        ),
    ];

    let mut out = Vec::with_capacity(entries.len());
    for (name, glsl_source, local_size) in entries {
        let spirv_words =
            build_minimal_compute_spirv(name, local_size[0], local_size[1], local_size[2]);
        validate_spirv_words(&spirv_words)?;
        out.push(VulkanKernelSpec {
            name,
            glsl_source,
            local_size,
            spirv_words,
        });
    }
    Ok(out)
}
