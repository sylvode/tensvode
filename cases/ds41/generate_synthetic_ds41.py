#!/usr/bin/env python3
"""Deterministic offline synthetic DeepSeek-V4.1-Flash-1214 micro-model generator.

Produces a compact multi-shard SafeTensors snapshot using Python 3 stdlib only (no pip
dependencies and no external model weights) for offline CI end-to-end verification of:
- All five source wire dtypes: F8_E4M3, F8_E8M0, I8, BF16, and F32 (D10 streaming header).
- All four heterogeneous attention classes (L0/L1 SWA-only, L2/L4 ratio=2 FP32 compressor with
  wgate + full indexer, L5 ratio=1 BF16 compressor without wgate + candidate gen, L6 secondary
  indexer without compressor or wk/k_norm, plus consumer reuse layers L3/L7).
- 4-stream Hyper-Connections (hc_attn / hc_ffn fn, base, scale) on every backbone and MTP layer.
- Dual Engram shards (L1 and L4) storing separated embed.weight + embed.scale (264 B/row) ahead
  of the four tail dense projections (q_weight, k_weight, wkv.weight, wkv.scale).
- Three asymmetric DSpark MTP layers (mtp.0 main_proj/main_norm, mtp.1 block-only, mtp.2
  norm + markov_head + confidence_head) tied to backbone embed/head.
- Vision ViT encoder + biased 3x3 Aligner (w1/w2 biases) + image separator vectors.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import struct
import sys

DTYPE_BYTES: dict[str, int] = {
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "I8": 1,
    "I32": 4,
}

# Safe finite FP8 E4M3FN codepoints (excluding 0x7F / 0xFF NaN) representing small weights.
SAFE_FP8_E4M3_POOL: tuple[int, ...] = (
    0x00, 0x20, 0x28, 0x30, 0x34, 0x38, 0x3C, 0x40,
    0x80, 0xA0, 0xA8, 0xB0, 0xB4, 0xB8, 0xBC, 0xC0,
)
# Safe finite UE8M0 power-of-two scales 2^-4..2^+1 (u in 123..128; strictly != 0xFF).
SAFE_UE8M0_POOL: tuple[int, ...] = (123, 124, 125, 126, 127, 128)

MICRO_CFG = {
    "vocab_size": 256,
    "hidden_size": 64,
    "moe_intermediate_size": 32,
    "num_hidden_layers": 8,
    "num_attention_heads": 4,
    "head_dim": 64,
    "rope_dim": 16,
    "q_lora_rank": 32,
    "kv_lora_rank": 64,
    "wo_groups": 2,
    "wo_group_rank": 32,
    "wo_group_in": 128,
    "index_n_heads": 4,
    "index_head_dim": 32,
    "n_routed_experts": 8,
    "num_experts_per_tok": 6,
    "n_shared_experts": 1,
    "mtp_layers": 3,
    "mtp_routed_experts": 4,
    "mtp_top_k": 3,
    "markov_rank": 32,
    "engram_layers": [1, 4],
    "engram_rows": 240,
    "engram_row_weight_bytes": 256,
    "engram_row_scale_bytes": 8,
    "engram_micro_cols": 4,
    "vision_hidden": 32,
    "vision_layers": 2,
    "vision_mlp": 64,
    "vision_patch_size": 4,
    "dspark_tap_layers": [5, 6, 7],
    "compress_ratios": [0, 0, 2, 0, 2, 1, 0, 0, 0, 0, 0],
}


def f32_to_bf16_u16(val: float) -> int:
    """Round finite float32 to IEEE-754 RNE BF16 u16."""
    bits = struct.unpack("<I", struct.pack("<f", val))[0]
    lsb = (bits >> 16) & 1
    rounded = bits + 0x7FFF + lsb
    return (rounded >> 16) & 0xFFFF


def numel(shape: tuple[int, ...]) -> int:
    total = 1
    for dim in shape:
        total *= dim
    return total


def gen_tensor_bytes(rng: random.Random, dtype: str, shape: tuple[int, ...]) -> bytes:
    """Generate deterministic finite tensor bytes for the requested wire dtype."""
    count = numel(shape)
    if dtype == "F8_E4M3":
        pool = SAFE_FP8_E4M3_POOL
        return bytes(pool[rng.randrange(len(pool))] for _ in range(count))
    if dtype == "F8_E8M0":
        pool = SAFE_UE8M0_POOL
        return bytes(pool[rng.randrange(len(pool))] for _ in range(count))
    if dtype == "I8":
        # Packed MXFP4 pairs (two 4-bit OCP E2M1 nibbles per byte); every nibble 0..15 is finite.
        return bytes(rng.randrange(256) for _ in range(count))
    if dtype == "BF16":
        vals = [f32_to_bf16_u16(rng.uniform(-0.25, 0.25)) for _ in range(count)]
        return struct.pack(f"<{count}H", *vals)
    if dtype == "F32":
        vals = [round(rng.uniform(-0.25, 0.25), 4) for _ in range(count)]
        return struct.pack(f"<{count}f", *vals)
    raise ValueError(f"unsupported synthetic dtype {dtype}")


def add_fp8_linear(
    shard: list[tuple[str, str, tuple[int, ...]]],
    prefix: str,
    rows: int,
    cols: int,
) -> None:
    assert rows % 32 == 0 and cols % 32 == 0, (prefix, rows, cols)
    shard.append((f"{prefix}.weight", "F8_E4M3", (rows, cols)))
    shard.append((f"{prefix}.scale", "F8_E8M0", (rows // 32, cols // 32)))


def add_mxfp4_linear(
    shard: list[tuple[str, str, tuple[int, ...]]],
    prefix: str,
    rows: int,
    cols: int,
) -> None:
    assert cols % 32 == 0, (prefix, rows, cols)
    shard.append((f"{prefix}.weight", "I8", (rows, cols // 2)))
    shard.append((f"{prefix}.scale", "F8_E8M0", (rows, cols // 32)))


def add_hc_block(
    shard: list[tuple[str, str, tuple[int, ...]]],
    prefix: str,
    hidden: int,
) -> None:
    for sub in ("attn", "ffn"):
        shard.append((f"{prefix}.hc_{sub}_fn", "F32", (24, 4 * hidden)))
        shard.append((f"{prefix}.hc_{sub}_base", "F32", (24,)))
        shard.append((f"{prefix}.hc_{sub}_scale", "F32", (3,)))


def add_core_attn_and_moe(
    shard: list[tuple[str, str, tuple[int, ...]]],
    prefix: str,
    n_experts: int,
) -> None:
    h = MICRO_CFG["hidden_size"]
    inter = MICRO_CFG["moe_intermediate_size"]
    n_heads = MICRO_CFG["num_attention_heads"]
    hd = MICRO_CFG["head_dim"]
    q_rank = MICRO_CFG["q_lora_rank"]
    kv_rank = MICRO_CFG["kv_lora_rank"]
    wo_rows = MICRO_CFG["wo_groups"] * MICRO_CFG["wo_group_rank"]
    wo_cols = MICRO_CFG["wo_group_in"]

    shard.append((f"{prefix}.attn_norm.weight", "BF16", (h,)))
    shard.append((f"{prefix}.ffn_norm.weight", "BF16", (h,)))
    add_hc_block(shard, prefix, h)

    shard.append((f"{prefix}.attn.attn_sink", "F32", (n_heads,)))
    add_fp8_linear(shard, f"{prefix}.attn.wq_a", q_rank, h)
    shard.append((f"{prefix}.attn.q_norm.weight", "BF16", (q_rank,)))
    add_fp8_linear(shard, f"{prefix}.attn.wq_b", n_heads * hd, q_rank)
    add_fp8_linear(shard, f"{prefix}.attn.wkv", kv_rank, h)
    shard.append((f"{prefix}.attn.kv_norm.weight", "BF16", (kv_rank,)))
    add_fp8_linear(shard, f"{prefix}.attn.wo_a", wo_rows, wo_cols)
    add_fp8_linear(shard, f"{prefix}.attn.wo_b", h, wo_rows)

    shard.append((f"{prefix}.ffn.gate.weight", "BF16", (n_experts, h)))
    shard.append((f"{prefix}.ffn.gate.bias", "F32", (n_experts,)))
    shard.append((f"{prefix}.ffn.gate.bias_vl", "F32", (n_experts,)))

    add_fp8_linear(shard, f"{prefix}.ffn.shared_experts.w1", inter, h)
    add_fp8_linear(shard, f"{prefix}.ffn.shared_experts.w3", inter, h)
    add_fp8_linear(shard, f"{prefix}.ffn.shared_experts.w2", h, inter)

    for eid in range(n_experts):
        add_mxfp4_linear(shard, f"{prefix}.ffn.experts.{eid}.w1", inter, h)
        add_mxfp4_linear(shard, f"{prefix}.ffn.experts.{eid}.w3", inter, h)
        add_mxfp4_linear(shard, f"{prefix}.ffn.experts.{eid}.w2", h, inter)


def add_backbone_layer(
    shard: list[tuple[str, str, tuple[int, ...]]],
    layer: int,
) -> None:
    prefix = f"layers.{layer}"
    add_core_attn_and_moe(shard, prefix, MICRO_CFG["n_routed_experts"])

    h = MICRO_CFG["hidden_size"]
    kv_rank = MICRO_CFG["kv_lora_rank"]
    q_rank = MICRO_CFG["q_lora_rank"]
    idx_heads = MICRO_CFG["index_n_heads"]
    idx_dim = MICRO_CFG["index_head_dim"]

    if layer in (2, 4):
        # Attention class 2: ratio=2 FP32 compressor WITH wgate + full primary indexer.
        shard.append((f"{prefix}.attn.compressor.norm.weight", "F32", (kv_rank,)))
        shard.append((f"{prefix}.attn.compressor.wkv.weight", "F32", (kv_rank, h)))
        shard.append((f"{prefix}.attn.compressor.wgate.weight", "F32", (1, h)))
        add_fp8_linear(shard, f"{prefix}.attn.indexer.wq_b", idx_heads * idx_dim, q_rank)
        add_fp8_linear(shard, f"{prefix}.attn.indexer.wk", idx_dim, kv_rank)
        shard.append((f"{prefix}.attn.indexer.k_norm.weight", "BF16", (idx_dim,)))
        shard.append((f"{prefix}.attn.indexer.weights_proj.weight", "BF16", (idx_heads, h)))
    elif layer == 5:
        # Attention class 3 (mirrors L20): ratio=1 BF16 compressor WITHOUT wgate + full indexer.
        shard.append((f"{prefix}.attn.compressor.norm.weight", "BF16", (kv_rank,)))
        shard.append((f"{prefix}.attn.compressor.wkv.weight", "BF16", (kv_rank, h)))
        add_fp8_linear(shard, f"{prefix}.attn.indexer.wq_b", idx_heads * idx_dim, q_rank)
        add_fp8_linear(shard, f"{prefix}.attn.indexer.wk", idx_dim, kv_rank)
        shard.append((f"{prefix}.attn.indexer.k_norm.weight", "BF16", (idx_dim,)))
        shard.append((f"{prefix}.attn.indexer.weights_proj.weight", "BF16", (idx_heads, h)))
    elif layer == 6:
        # Attention class 4 (mirrors L24/28/32/36): NO compressor, NO wk/k_norm; reuses L5 index_k.
        add_fp8_linear(shard, f"{prefix}.attn.indexer.wq_b", idx_heads * idx_dim, q_rank)
        shard.append((f"{prefix}.attn.indexer.weights_proj.weight", "BF16", (idx_heads, h)))


def build_shard_specs() -> OrderedDict[str, list[tuple[str, str, tuple[int, ...]]]]:
    """Build exact tensor declarations across all 6 synthetic SafeTensors shards."""
    h = MICRO_CFG["hidden_size"]
    vocab = MICRO_CFG["vocab_size"]
    vh = MICRO_CFG["vision_hidden"]
    v_mlp = MICRO_CFG["vision_mlp"]
    patch = MICRO_CFG["vision_patch_size"]
    m_rank = MICRO_CFG["markov_rank"]
    e_rows = MICRO_CFG["engram_rows"]
    e_concat = MICRO_CFG["engram_micro_cols"] * MICRO_CFG["engram_row_weight_bytes"]

    shards: OrderedDict[str, list[tuple[str, str, tuple[int, ...]]]] = OrderedDict()

    # Shard 1: Vision ViT + biased Aligner + learnable image separators.
    s1: list[tuple[str, str, tuple[int, ...]]] = [
        ("vision.patch_embed.proj.weight", "BF16", (vh, 3 * patch * patch)),
        ("vision.patch_embed.proj.bias", "BF16", (vh,)),
    ]
    for vb in range(MICRO_CFG["vision_layers"]):
        vp = f"vision.blocks.{vb}"
        s1.extend(
            [
                (f"{vp}.norm1.weight", "BF16", (vh,)),
                (f"{vp}.attn.qkv.weight", "BF16", (3 * vh, vh)),
                (f"{vp}.attn.qkv.bias", "BF16", (3 * vh,)),
                (f"{vp}.attn.proj.weight", "BF16", (vh, vh)),
                (f"{vp}.attn.proj.bias", "BF16", (vh,)),
                (f"{vp}.norm2.weight", "BF16", (vh,)),
                (f"{vp}.mlp.w1.weight", "BF16", (v_mlp, vh)),
                (f"{vp}.mlp.w3.weight", "BF16", (v_mlp, vh)),
                (f"{vp}.mlp.w2.weight", "BF16", (vh, v_mlp)),
            ]
        )
    s1.extend(
        [
            ("vision.norm.weight", "BF16", (vh,)),
            ("aligner.w1.weight", "BF16", (h, 9 * vh)),
            ("aligner.w1.bias", "BF16", (h,)),
            ("aligner.w2.weight", "BF16", (h, h)),
            ("aligner.w2.bias", "BF16", (h,)),
            ("image_start", "BF16", (h,)),
            ("image_newline", "BF16", (h,)),
            ("image_end", "BF16", (h,)),
        ]
    )
    shards["model-00001-of-00006.safetensors"] = s1

    # Shard 2: Untied embed/norm/head + backbone L0..L3.
    s2: list[tuple[str, str, tuple[int, ...]]] = [
        ("embed.weight", "BF16", (vocab, h)),
        ("norm.weight", "BF16", (h,)),
        ("head.weight", "BF16", (vocab, h)),
    ]
    for layer in range(0, 4):
        add_backbone_layer(s2, layer)
    shards["model-00002-of-00006.safetensors"] = s2

    # Shard 3: Backbone L4..L7 (includes L5 ratio=1 no-wgate and L6 secondary indexer no-wk).
    s3: list[tuple[str, str, tuple[int, ...]]] = []
    for layer in range(4, 8):
        add_backbone_layer(s3, layer)
    shards["model-00003-of-00006.safetensors"] = s3

    # Shard 4: 3 asymmetric DSpark MTP layers (mtp.0, mtp.1, mtp.2).
    s4: list[tuple[str, str, tuple[int, ...]]] = []
    add_fp8_linear(s4, "mtp.0.main_proj", h, 3 * h)
    s4.append(("mtp.0.main_norm.weight", "BF16", (h,)))
    add_core_attn_and_moe(s4, "mtp.0", MICRO_CFG["mtp_routed_experts"])
    add_core_attn_and_moe(s4, "mtp.1", MICRO_CFG["mtp_routed_experts"])
    add_core_attn_and_moe(s4, "mtp.2", MICRO_CFG["mtp_routed_experts"])
    s4.extend(
        [
            ("mtp.2.norm.weight", "BF16", (h,)),
            ("mtp.2.markov_head.embed.weight", "BF16", (vocab, m_rank)),
            ("mtp.2.markov_head.head.weight", "BF16", (vocab, m_rank)),
            ("mtp.2.confidence_head.proj.weight", "BF16", (1, h + m_rank)),
        ]
    )
    shards["model-00004-of-00006.safetensors"] = s4

    # Shards 5 & 6: Dual Engram shards (L1 and L4), separating giant table tensors from tail dense proj.
    for shard_idx, layer in ((5, 1), (6, 4)):
        se: list[tuple[str, str, tuple[int, ...]]] = [
            (f"layers.{layer}.engram.embed.weight", "F8_E4M3", (e_rows, 256)),
            (f"layers.{layer}.engram.embed.scale", "F8_E8M0", (e_rows, 8)),
            (f"layers.{layer}.engram.q_weight", "BF16", (4, h)),
            (f"layers.{layer}.engram.k_weight", "BF16", (4, h)),
        ]
        add_fp8_linear(se, f"layers.{layer}.engram.wkv", 5 * h, e_concat)
        shards[f"model-0000{shard_idx}-of-00006.safetensors"] = se

    return shards


def write_safetensors_shard(
    path: Path,
    specs: list[tuple[str, str, tuple[int, ...]]],
    rng: random.Random,
    shard_tag: str,
) -> tuple[int, str, int]:
    """Write a zero-hole contiguous SafeTensors shard and return (file_bytes, sha256, data_bytes)."""
    header: OrderedDict[str, object] = OrderedDict()
    header["__metadata__"] = {
        "format": "pt",
        "generator": "tensvode.cases.ds41.generate_synthetic_ds41",
        "shard_tag": shard_tag,
    }
    payload_chunks: list[bytes] = []
    cursor = 0
    for name, dtype, shape in specs:
        raw = gen_tensor_bytes(rng, dtype, shape)
        expected = numel(shape) * DTYPE_BYTES[dtype]
        assert len(raw) == expected, (name, len(raw), expected)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [cursor, cursor + expected],
        }
        payload_chunks.append(raw)
        cursor += expected

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    prefix = struct.pack("<Q", len(header_bytes))

    hasher = sha256()
    with path.open("wb") as fh:
        fh.write(prefix)
        hasher.update(prefix)
        fh.write(header_bytes)
        hasher.update(header_bytes)
        for chunk in payload_chunks:
            fh.write(chunk)
            hasher.update(chunk)

    file_len = 8 + len(header_bytes) + cursor
    return file_len, hasher.hexdigest(), cursor


def write_auxiliary_files(
    out_dir: Path,
    weight_map: OrderedDict[str, str],
    total_tensor_bytes: int,
    shard_hashes: dict[str, tuple[int, str]],
) -> dict[str, tuple[int, str]]:
    """Write config.json, index, tokenizer/chat template, and source.lock.json."""
    config = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "synthetic_micro_fixture": True,
        "vocab_size": MICRO_CFG["vocab_size"],
        "hidden_size": MICRO_CFG["hidden_size"],
        "moe_intermediate_size": MICRO_CFG["moe_intermediate_size"],
        "num_hidden_layers": MICRO_CFG["num_hidden_layers"],
        "num_attention_heads": MICRO_CFG["num_attention_heads"],
        "num_key_value_heads": 1,
        "head_dim": MICRO_CFG["head_dim"],
        "rope_dim": MICRO_CFG["rope_dim"],
        "q_lora_rank": MICRO_CFG["q_lora_rank"],
        "kv_lora_rank": MICRO_CFG["kv_lora_rank"],
        "wo_groups": MICRO_CFG["wo_groups"],
        "wo_group_rank": MICRO_CFG["wo_group_rank"],
        "sliding_window": 128,
        "max_position_embeddings": 1048576,
        "rope_theta_swa": 10000,
        "rope_theta_yarn": 160000,
        "yarn": {
            "original_max_position_embeddings": 65536,
            "factor": 16,
            "beta_fast": 32,
            "beta_slow": 1,
        },
        "compress_ratios": MICRO_CFG["compress_ratios"],
        "kv_source_layers": [2, 4, 5],
        "secondary_index_layers": [6],
        "candidate_source_layer": 5,
        "candidate_block_size": 8,
        "candidate_top_k": 2048,
        "hc_streams": 4,
        "sinkhorn_rounds": 20,
        "n_routed_experts": MICRO_CFG["n_routed_experts"],
        "num_experts_per_tok": MICRO_CFG["num_experts_per_tok"],
        "n_shared_experts": MICRO_CFG["n_shared_experts"],
        "router_scoring": "sqrtsoftplus",
        "router_scale": 1.5,
        "router_norm_eps": 1e-20,
        "swiglu_limit": 10.0,
        "route_weight_site": "BeforeDownCast",
        "engram_layers": MICRO_CFG["engram_layers"],
        "engram_rows": MICRO_CFG["engram_rows"],
        "engram_row_bytes": 264,
        "engram_micro_cols": MICRO_CFG["engram_micro_cols"],
        "mtp_config": {
            "num_layers": MICRO_CFG["mtp_layers"],
            "dspark_tap_layers": MICRO_CFG["dspark_tap_layers"],
            "n_routed_experts": MICRO_CFG["mtp_routed_experts"],
            "num_experts_per_tok": MICRO_CFG["mtp_top_k"],
            "block_size": 5,
            "noise_token_id": 255,
            "markov_rank": MICRO_CFG["markov_rank"],
            "tied_embed_and_head": True,
        },
        "vision_config": {
            "hidden_size": MICRO_CFG["vision_hidden"],
            "num_hidden_layers": MICRO_CFG["vision_layers"],
            "intermediate_size": MICRO_CFG["vision_mlp"],
            "patch_size": MICRO_CFG["vision_patch_size"],
            "aligner_fold": 3,
            "aligner_has_bias": True,
            "image_token_id": 254,
        },
        "tie_word_embeddings": False,
        "pad_token_id": 2,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "rms_norm_eps": 1e-20,
    }

    index_doc = {
        "metadata": {
            "total_size": total_tensor_bytes,
            "tensor_count": len(weight_map),
        },
        "weight_map": weight_map,
    }

    special_tokens = {
        "<｜begin▁of▁sentence｜>": 0,
        "<｜end▁of▁sentence｜>": 1,
        "<｜pad｜>": 2,
        "<｜System｜>": 3,
        "<｜User｜>": 4,
        "<｜Assistant｜>": 5,
        "<think>": 6,
        "</think>": 7,
        "<｜DSML｜ calls>": 8,
        "<｜DSML｜ invoke>": 9,
        "<｜DSML｜ parameter>": 10,
        "<｜deepseek_image｜>": 254,
        "<｜dspark_noise｜>": 255,
    }
    vocab_map = {f"tok_{i}": i for i in range(MICRO_CFG["vocab_size"])}
    for tok, tid in special_tokens.items():
        vocab_map[tok] = tid

    tokenizer_doc = {
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": vocab_map,
            "merges": [],
        },
        "added_tokens": [
            {"id": tid, "content": tok, "special": True}
            for tok, tid in sorted(special_tokens.items(), key=lambda kv: kv[1])
        ],
    }

    tokenizer_cfg = {
        "tokenizer_class": "DeepSeekV41SyntheticTokenizer",
        "bos_token": "<｜begin▁of▁sentence｜>",
        "eos_token": "<｜end▁of▁sentence｜>",
        "pad_token": "<｜pad｜>",
        "span_isolated_control_tokens": True,
        "dsml_leading_space_tags": [
            "<｜DSML｜ calls>",
            "<｜DSML｜ invoke>",
            "<｜DSML｜ parameter>",
        ],
        "reasoning_effort_range": [1, 100],
        "reasoning_effort_default": 75,
    }

    chat_template = (
        "{%- if reasoning_effort is defined -%}"
        "Reasoning Effort: {{ reasoning_effort }}\n"
        "{%- endif -%}"
        "<｜begin▁of▁sentence｜>"
        "{%- for msg in messages -%}"
        "{%- if msg['role'] == 'system' -%}<｜System｜>{{ msg['content'] }}"
        "{%- elif msg['role'] == 'user' -%}<｜User｜>{{ msg['content'] }}"
        "{%- elif msg['role'] == 'assistant' -%}<｜Assistant｜>{{ msg['content'] }}"
        "{%- endif -%}"
        "{%- endfor -%}"
        "<｜Assistant｜>{%- if not thinking -%}</think>{%- endif -%}\n"
    )

    aux_files: dict[str, bytes] = {
        "config.json": (json.dumps(config, indent=2) + "\n").encode("utf-8"),
        "model.safetensors.index.json": (json.dumps(index_doc, indent=2) + "\n").encode("utf-8"),
        "tokenizer.json": (json.dumps(tokenizer_doc, indent=2, ensure_ascii=False) + "\n").encode(
            "utf-8"
        ),
        "tokenizer_config.json": (
            json.dumps(tokenizer_cfg, indent=2, ensure_ascii=False) + "\n"
        ).encode("utf-8"),
        "chat_template.jinja": chat_template.encode("utf-8"),
    }

    all_files: dict[str, tuple[int, str]] = dict(shard_hashes)
    for fname, raw in aux_files.items():
        (out_dir / fname).write_bytes(raw)
        all_files[fname] = (len(raw), sha256(raw).hexdigest())

    lock_doc = {
        "schema": "tv-ds-source-lock/v1",
        "family": "deepseek-v41-flash-1214",
        "synthetic_micro_fixture": True,
        "license": "MIT",
        "tensor_count": len(weight_map),
        "total_tensor_bytes": total_tensor_bytes,
        "files": {
            fname: {"byte_len": sz, "sha256": dig}
            for fname, (sz, dig) in sorted(all_files.items())
        },
    }
    lock_raw = (json.dumps(lock_doc, indent=2) + "\n").encode("utf-8")
    (out_dir / "source.lock.json").write_bytes(lock_raw)
    all_files["source.lock.json"] = (len(lock_raw), sha256(lock_raw).hexdigest())
    return all_files


def verify_generated_snapshot(out_dir: Path) -> dict[str, object]:
    """Verify every shard using strict streaming header parsing, zero-hole contiguity, and finiteness."""
    index_doc = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index_doc["weight_map"]
    expected_total_size: int = index_doc["metadata"]["total_size"]

    def no_dups_hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
        obj: dict[str, object] = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"duplicate JSON key `{k}` in SafeTensors header")
            obj[k] = v
        return obj

    seen_dtypes: set[str] = set()
    observed_map: dict[str, str] = {}
    observed_data_bytes = 0

    for shard_name in sorted(set(weight_map.values())):
        shard_path = out_dir / shard_name
        file_len = shard_path.stat().st_size
        with shard_path.open("rb") as fh:
            hdr_len = struct.unpack("<Q", fh.read(8))[0]
            assert 0 < hdr_len <= 16 * 1024 * 1024
            data_offset = 8 + hdr_len
            assert data_offset <= file_len
            data_len = file_len - data_offset
            hdr = json.loads(fh.read(hdr_len).decode("utf-8"), object_pairs_hook=no_dups_hook)

            intervals: list[tuple[int, int]] = []
            for key, desc in hdr.items():
                if key == "__metadata__":
                    continue
                assert isinstance(desc, dict)
                dtype = str(desc["dtype"])
                shape = tuple(int(d) for d in desc["shape"])  # type: ignore[arg-type]
                start, end = (int(x) for x in desc["data_offsets"])  # type: ignore[arg-type]
                assert dtype in DTYPE_BYTES, dtype
                seen_dtypes.add(dtype)
                exp_len = numel(shape) * DTYPE_BYTES[dtype]
                assert end - start == exp_len, (key, end - start, exp_len)
                intervals.append((start, end))
                observed_map[key] = shard_name

                # Spot-verify finiteness / no illegal NaN sentinel across every tensor.
                fh.seek(data_offset + start)
                raw = fh.read(exp_len)
                assert len(raw) == exp_len
                if dtype == "F8_E8M0":
                    assert 0xFF not in raw, f"UE8M0 0xFF NaN in {key}"
                elif dtype == "F8_E4M3":
                    assert 0x7F not in raw and 0xFF not in raw, f"FP8 E4M3 NaN in {key}"
                elif dtype == "F32":
                    vals = struct.unpack(f"<{exp_len // 4}f", raw)
                    assert all(math.isfinite(v) for v in vals), f"non-finite F32 in {key}"
                elif dtype == "BF16":
                    u16s = struct.unpack(f"<{exp_len // 2}H", raw)
                    assert all((u & 0x7F80) != 0x7F80 for u in u16s), f"non-finite BF16 in {key}"

            intervals.sort()
            cursor = 0
            for start, end in intervals:
                assert start == cursor and start <= end, (shard_name, start, end, cursor)
                cursor = end
            assert cursor == data_len, (shard_name, cursor, data_len)
            observed_data_bytes += data_len

    assert observed_map == weight_map
    assert observed_data_bytes == expected_total_size
    assert seen_dtypes == {"F8_E4M3", "F8_E8M0", "I8", "BF16", "F32"}, seen_dtypes

    # Structural assertions covering all 4 attention classes, Engram, asymmetric MTP, and ViT+Aligner.
    assert "layers.0.attn.compressor.wkv.weight" not in weight_map
    assert "layers.2.attn.compressor.wgate.weight" in weight_map
    assert "layers.5.attn.compressor.wkv.weight" in weight_map
    assert "layers.5.attn.compressor.wgate.weight" not in weight_map
    assert "layers.6.attn.compressor.wkv.weight" not in weight_map
    assert "layers.6.attn.indexer.wk.weight" not in weight_map
    assert "layers.6.attn.indexer.wq_b.weight" in weight_map
    assert "layers.1.engram.embed.weight" in weight_map
    assert "layers.1.engram.wkv.weight" in weight_map
    assert "layers.4.engram.embed.weight" in weight_map
    assert "layers.4.engram.wkv.weight" in weight_map
    assert "mtp.0.main_proj.weight" in weight_map
    assert "mtp.1.main_proj.weight" not in weight_map
    assert "mtp.2.markov_head.head.weight" in weight_map
    assert "mtp.2.confidence_head.proj.weight" in weight_map
    assert "aligner.w1.bias" in weight_map and "aligner.w2.bias" in weight_map

    return {
        "shard_count": len(set(weight_map.values())),
        "tensor_count": len(weight_map),
        "total_tensor_bytes": observed_data_bytes,
        "dtypes": sorted(seen_dtypes),
    }


def generate_synthetic_ds41(out_dir: Path, seed: int = 411214, verify: bool = True) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    shard_specs = build_shard_specs()

    weight_map: OrderedDict[str, str] = OrderedDict()
    shard_hashes: dict[str, tuple[int, str]] = {}
    total_tensor_bytes = 0

    for shard_name, specs in shard_specs.items():
        file_bytes, file_sha, data_bytes = write_safetensors_shard(
            out_dir / shard_name, specs, rng, shard_name
        )
        shard_hashes[shard_name] = (file_bytes, file_sha)
        total_tensor_bytes += data_bytes
        for name, _, _ in specs:
            assert name not in weight_map, f"duplicate tensor key {name}"
            weight_map[name] = shard_name

    write_auxiliary_files(out_dir, weight_map, total_tensor_bytes, shard_hashes)
    summary: dict[str, object] = {
        "out_dir": str(out_dir),
        "seed": seed,
        "shard_count": len(shard_specs),
        "tensor_count": len(weight_map),
        "total_tensor_bytes": total_tensor_bytes,
    }
    if verify:
        summary["verified"] = verify_generated_snapshot(out_dir)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a deterministic offline synthetic DeepSeek-V4.1-Flash-1214 micro-model."
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Destination directory for the generated multi-shard SafeTensors snapshot.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=411214,
        help="Deterministic PRNG seed (default: 411214).",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip streaming SafeTensors post-generation verification.",
    )
    args = parser.parse_args(argv)

    summary = generate_synthetic_ds41(args.out, seed=args.seed, verify=not args.no_verify)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
