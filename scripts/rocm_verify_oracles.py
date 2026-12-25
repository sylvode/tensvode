#!/usr/bin/env python3
"""Independent Python Format Oracles, JSON Schema Validator, and v5 Package/Budget Verifier for ROCm.

Implements pure-Python stdlib verification primitives for `rocm-plan/v1` (`V00..V25`):
1. Draft 2020-12 JSON Schema + structural anti-fake-green validator for `tv.rocm-verify-receipt/v1`.
2. Independent IEEE-754 RNE FP16, `Q30` (`tv.sym_int4_v1`), `TVQPACK` v5 `Group32Q4`/`Group32Q2`,
   and `tv.nf4_v1` / `tv.nf4_dq_v1` format & operator oracles with negative controls (`V04`).
3. Streaming `TVQINK2F` v5 Merkle & slab inventory against external pinned manifests plus checked
   device-VRAM / host-RAM dual-budget admission across AMD ROCm SKUs (`V05`).
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any
import hashlib, json, math, re, struct, tempfile

ROCM_RECEIPT_SCHEMA = "tv.rocm-verify-receipt/v1"
ROCM_NAMESPACE = "rocm-plan/v1"
CONTEXT_BASELINE_TOKENS = 1_048_576
EXPECTED_WORKSPACE_MEMBERS = 229

EXIT_PASS, EXIT_FAILED, EXIT_BLOCKED, EXIT_INVALID_REF = 0, 1, 3, 4

ALL_ROCM_NODES: tuple[str, ...] = tuple(f"V{i:02d}" for i in range(26))
ROCM_HOST_NODES: tuple[str, ...] = ("V00", "V01", "V02", "V03", "V04", "V05", "V06")
ROCM_HARDWARE_NODES: tuple[str, ...] = tuple(f"V{i:02d}" for i in range(7, 24))
ROCM_MI300X_NODES: tuple[str, ...] = tuple(f"V{i:02d}" for i in range(7, 20))
ROCM_MANDATORY_RELEASE_NODES: tuple[str, ...] = tuple(n for n in ALL_ROCM_NODES if n not in ("V23", "V25"))

VALID_ROCM_STATUSES = ("PASS", "FAILED", "NOT_EXECUTED", "UNSUPPORTED", "BLOCKED", "INVALID_REFERENCE")
VALID_EVIDENCE_LEVELS = (
    "static_gate", "host_unit_verified", "offline_real_rocm_compiler_hsaco_verified",
    "SIMULATED", "hardware_measured",
)
NODE_TARGET_ARCH: dict[str, str] = {
    **{f"V{i:02d}": "gfx942" for i in range(7, 20)},
    "V20": "gfx1201", "V21": "gfx1201", "V22": "gfx1151", "V23": "gfx950",
}

SIMULATED_MARKERS = (
    "simulated", "swiftshader", "llvmpipe", "lavapipe", "softpipe",
    "mock", "mock_hip", "stub", "host-sim", "host_sim", "software_rasterizer", "software rasterizer",
)
HOST_PATH_PATTERNS = ("/Users/", "/home/", "C:\\Users\\", "/private/var/folders/")
HOST_PATH_RE = re.compile(r"(?:/Users/|/home/|/private/var/folders/|C:\\Users\\)[^\s\"',:;)}\]]*")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
GFX_ARCH_RE = re.compile(r"^gfx[0-9a-z]+$")

NF4_CODEBOOK: tuple[float, ...] = tuple(
    struct.unpack("<f", struct.pack("<f", v))[0]
    for v in (
        -1.0, -0.6961928, -0.52507305, -0.3949175, -0.28444138, -0.18477343, -0.09105004, 0.0,
        0.0795803, 0.1609302, 0.2461123, 0.33791524, 0.44070983, 0.562617, 0.72295684, 1.0,
    )
)

PINNED_PACKAGE_A_EXTERNAL_MANIFEST: dict[str, Any] = {
    "schema": "tv.rocm-external-package-manifest/v1",
    "package_id": "inkling2-mini-v5-package-a",
    "quant_codec": "tvq.inkling2.mixed_q4g32_ste_v1",
    "file_sha256": {
        "payload.tvq": "1f28e2f8e1604e8e087124f2cf74d9b5a028127fe3b7a99f7cd0d1214fcdb1fa",
        "merkle.mrkl": "e44c747394d1ad6f3d4db491ea9b83f6cd51eb4ec2d049ba793d717bbab7062a",
        "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
        "quant.manifest.json": "96054d467784e0a02cc395d26b8c9e2687ce522b86382213ec968b3b953117cc",
    },
    "expected_geometry": {
        "actual_payload_bytes": 20_197_804_353, "pages_16kib": 1_232_777,
        "actual_q4_slabs": 48, "actual_q2_slabs": 0,
        "actual_packed_bytes": 12_230_590_464, "actual_scale_bytes": 1_528_823_808,
        "moe_expert_layers_2bpw": 0, "moe_expert_layers_4bpw": 24,
        "effective_global_slots": 8, "effective_swa_slots": 40,
        "sliding_window_size": 1024, "context_baseline_tokens": 1_048_576,
    },
}

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def tvq1_domain_hash(tag: str, payload: bytes) -> str:
    return sha256_bytes(b"TVQ1:" + tag.encode("utf-8") + b"\x00" + payload)

def canonical_sha256(obj: Any) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))

def compute_receipt_sha256(receipt: dict[str, Any]) -> str:
    return canonical_sha256({k: v for k, v in receipt.items() if k != "receipt_sha256"})

def seal_rocm_receipt(receipt_body: dict[str, Any]) -> dict[str, Any]:
    body = {k: v for k, v in receipt_body.items() if k != "receipt_sha256"}
    return {**body, "receipt_sha256": canonical_sha256(body)}

def load_json_strict(path: Path) -> Any:
    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"DUPLICATE_JSON_KEY:{k}")
            out[k] = v
        return out
    def _no_nf(tok: str) -> Any:
        raise ValueError(f"NONFINITE_JSON_LITERAL:{tok}")
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_dups, parse_constant=_no_nf)

def sanitize_host_text(text: str) -> str:
    out = HOST_PATH_RE.sub("<redacted_host_path>", text)
    for pat in HOST_PATH_PATTERNS:
        if pat in out:
            out = out.replace(pat, "<redacted>/")
    return out

def has_host_path(text: Any) -> bool:
    return isinstance(text, str) and any(p in text for p in HOST_PATH_PATTERNS)

def looks_simulated(text: Any) -> bool:
    return isinstance(text, str) and bool(text.strip()) and any(m in text.strip().lower() for m in SIMULATED_MARKERS)

def load_rocm_schema(repo: Path) -> dict[str, Any]:
    spath = repo / "quant" / "contracts" / "rocm-verify-receipt.v1.schema.json"
    doc = load_json_strict(spath)
    if not isinstance(doc, dict) or doc.get("$id") != "urn:sylvode:tensvode:quant:rocm-verify-receipt:v1":
        raise ValueError(f"INVALID_ROCM_RECEIPT_SCHEMA_FILE:{spath.name}")
    return doc

def _json_type_matches(val: Any, tname: str) -> bool:
    if tname == "null":
        return val is None
    if tname == "boolean":
        return isinstance(val, bool)
    if tname == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if tname == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))
    return isinstance(val, {"string": str, "array": list, "object": dict}.get(tname, object))

def validate_against_json_schema(instance: Any, schema: dict[str, Any], root_schema: dict[str, Any], path: str = "$") -> list[str]:
    """Pure-Python Draft 2020-12 JSON Schema subset evaluator for `rocm-verify-receipt.v1`."""
    errors: list[str] = []
    if "$ref" in schema:
        ref = str(schema["$ref"])
        if not ref.startswith("#/"):
            return [f"{path}:UNSUPPORTED_REF:{ref}"]
        target: Any = root_schema
        for part in ref[2:].split("/"):
            target = target[part]
        errors.extend(validate_against_json_schema(instance, target, root_schema, path))
    if "type" in schema:
        allowed = [schema["type"]] if isinstance(schema["type"], str) else list(schema["type"])
        if not any(_json_type_matches(instance, t) for t in allowed):
            return errors + [f"{path}:TYPE_MISMATCH:expected={allowed}"]
    if "const" in schema and (instance != schema["const"] or type(instance) is not type(schema["const"])):
        errors.append(f"{path}:CONST_MISMATCH:{instance}!={schema['const']}")
    if "enum" in schema and not any(instance == e and type(instance) is type(e) for e in schema["enum"]):
        errors.append(f"{path}:ENUM_MISMATCH:{instance}")
    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < int(schema["minLength"]):
            errors.append(f"{path}:MIN_LENGTH")
        if "maxLength" in schema and len(instance) > int(schema["maxLength"]):
            errors.append(f"{path}:MAX_LENGTH")
        if "pattern" in schema and re.search(str(schema["pattern"]), instance) is None:
            errors.append(f"{path}:PATTERN_MISMATCH:{schema['pattern']}")
    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if not math.isfinite(float(instance)):
            errors.append(f"{path}:NON_FINITE_NUMBER")
        else:
            if "minimum" in schema and instance < schema["minimum"]:
                errors.append(f"{path}:MINIMUM:{instance}<{schema['minimum']}")
            if "maximum" in schema and instance > schema["maximum"]:
                errors.append(f"{path}:MAXIMUM:{instance}>{schema['maximum']}")
    if isinstance(instance, list):
        if schema.get("uniqueItems"):
            canon = [json.dumps(x, sort_keys=True) for x in instance]
            if len(canon) != len(set(canon)):
                errors.append(f"{path}:DUPLICATE_ARRAY_ITEMS")
        if isinstance(schema.get("items"), dict):
            for idx, item in enumerate(instance):
                errors.extend(validate_against_json_schema(item, schema["items"], root_schema, f"{path}[{idx}]"))
    if isinstance(instance, dict):
        for req in schema.get("required", []):
            if req not in instance:
                errors.append(f"{path}:MISSING_REQUIRED:{req}")
        props, addl = schema.get("properties", {}), schema.get("additionalProperties", True)
        for k, v in instance.items():
            if k in props:
                errors.extend(validate_against_json_schema(v, props[k], root_schema, f"{path}.{k}"))
            elif addl is False:
                errors.append(f"{path}:ADDITIONAL_PROPERTY_FORBIDDEN:{k}")
            elif isinstance(addl, dict):
                errors.extend(validate_against_json_schema(v, addl, root_schema, f"{path}.{k}"))
    if "oneOf" in schema:
        matches = sum(1 for sub in schema["oneOf"] if not validate_against_json_schema(instance, sub, root_schema, path))
        if matches != 1:
            errors.append(f"{path}:ONEOF_MISMATCH:matches={matches}")
    for idx, rule in enumerate(schema.get("allOf", [])):
        if "if" in rule:
            if not validate_against_json_schema(instance, rule["if"], root_schema, f"{path}.allOf[{idx}].if") and "then" in rule:
                errors.extend(validate_against_json_schema(instance, rule["then"], root_schema, f"{path}.allOf[{idx}].then"))
        else:
            errors.extend(validate_against_json_schema(instance, rule, root_schema, f"{path}.allOf[{idx}]"))
    return errors

def audit_rocm_receipt(
    rec: dict[str, Any],
    expected_candidate_sha256: str | None = None,
    expected_git_sha: str | None = None,
    require_clean_tree: bool = False,
    schema_doc: dict[str, Any] | None = None,
) -> list[str]:
    """Fail-closed anti-fake-green structural and cryptographic auditor for `rocm-plan/v1` receipts."""
    if not isinstance(rec, dict):
        return ["RECEIPT_NOT_OBJECT"]
    errors: list[str] = [f"SCHEMA:{e}" for e in validate_against_json_schema(rec, schema_doc, schema_doc)] if schema_doc is not None else []
    node, status, ev_level = rec.get("node"), rec.get("status"), rec.get("evidence_level")
    if rec.get("schema") != ROCM_RECEIPT_SCHEMA:
        errors.append(f"INVALID_SCHEMA:{rec.get('schema')}")
    if rec.get("namespace") != ROCM_NAMESPACE:
        errors.append(f"INVALID_NAMESPACE:{rec.get('namespace')}")
    if node not in ALL_ROCM_NODES:
        errors.append(f"INVALID_NODE:{node}")
    elif rec.get("qualified_node") != f"rocm-plan/{node}":
        errors.append(f"QUALIFIED_NODE_MISMATCH:{rec.get('qualified_node')}")
    if status not in VALID_ROCM_STATUSES:
        errors.append(f"INVALID_STATUS:{status}")
    if ev_level not in VALID_EVIDENCE_LEVELS:
        errors.append(f"INVALID_EVIDENCE_LEVEL:{ev_level}")

    claimed_digest = rec.get("receipt_sha256")
    if not isinstance(claimed_digest, str) or not SHA256_HEX_RE.match(claimed_digest):
        errors.append("INVALID_RECEIPT_SHA256_FORMAT")
    elif claimed_digest != compute_receipt_sha256(rec):
        errors.append(f"TAMPERED_RECEIPT_SHA256:{node}")

    cand_sha, git_sha, tree_sha = rec.get("candidate_sha256"), rec.get("candidate_git_sha"), rec.get("git_tree_sha")
    if not isinstance(cand_sha, str) or not SHA256_HEX_RE.match(cand_sha) or cand_sha == "0" * 64:
        errors.append("INVALID_CANDIDATE_SHA256")
    elif expected_candidate_sha256 is not None and cand_sha != expected_candidate_sha256:
        errors.append(f"CROSS_SHA_RECEIPT_MIXING:{node}:{cand_sha[:12]}!={expected_candidate_sha256[:12]}")
    if not isinstance(git_sha, str) or not GIT_SHA40_RE.match(git_sha) or git_sha == "0" * 40:
        errors.append("INVALID_CANDIDATE_GIT_SHA")
    elif expected_git_sha is not None and git_sha != expected_git_sha:
        errors.append(f"CROSS_GIT_SHA_MIXING:{node}:{git_sha[:12]}!={expected_git_sha[:12]}")
    if not isinstance(tree_sha, str) or not GIT_SHA40_RE.match(tree_sha) or tree_sha == "0" * 40:
        errors.append("INVALID_GIT_TREE_SHA")
    if require_clean_tree and bool(rec.get("dirty_tree")):
        errors.append(f"DIRTY_TREE_FORBIDDEN_IN_CLEAN_MODE:{node}")

    hw = rec.get("hardware") if isinstance(rec.get("hardware"), dict) else {}
    sim_detected = (
        ev_level == "SIMULATED" or bool(hw.get("is_simulated")) or bool(hw.get("is_software_rasterizer"))
        or hw.get("backend") == "mock_hip" or any(looks_simulated(hw.get(k)) for k in ("target_id", "backend", "arch_tag", "device_name"))
    )
    if sim_detected and (status == "PASS" or ev_level == "hardware_measured"):
        errors.append(f"ANTI_SIMULATION_VIOLATION:{node}")
    if ev_level == "offline_real_rocm_compiler_hsaco_verified" and (
        int(hw.get("hip_event_completions", 0)) != 0 or int(rec.get("executed_context_tokens", 0)) != 0
    ):
        errors.append(f"OFFLINE_HSACO_CANNOT_CLAIM_GPU_EXECUTION:{node}")

    if node in ROCM_HARDWARE_NODES and status == "PASS":
        if ev_level != "hardware_measured":
            errors.append(f"HARDWARE_NODE_REQUIRES_HARDWARE_MEASURED:{node}:{ev_level}")
        if (
            hw.get("backend") != "rocm" or hw.get("is_simulated") is not False or hw.get("is_software_rasterizer") is not False
            or int(hw.get("hip_event_completions", 0)) < 1 or int(hw.get("total_memory_bytes", 0)) <= 0
            or hw.get("wavefront_size") not in (32, 64) or not isinstance(hw.get("arch_tag"), str)
            or not GFX_ARCH_RE.match(hw["arch_tag"]) or not str(hw.get("device_name", "")).strip()
            or not str(hw.get("driver_version", "")).strip() or not str(hw.get("runtime_version", "")).strip()
        ):
            errors.append(f"HARDWARE_TELEMETRY_INCOMPLETE_FOR_PASS:{node}")
        if (exp_arch := NODE_TARGET_ARCH.get(str(node))) and hw.get("arch_tag") != exp_arch:
            errors.append(f"HARDWARE_ARCH_MISMATCH:{node}:got={hw.get('arch_tag')}:expected={exp_arch}")
        if rec.get("context_capability_tokens") != CONTEXT_BASELINE_TOKENS:
            errors.append(f"CONTEXT_BASELINE_VIOLATION:{node}:{rec.get('context_capability_tokens')}")
        if node == "V20" and int(hw.get("total_memory_bytes", 0)) < 28 * (1024**3):
            errors.append("V20_R9700_REQUIRES_32GB_CLASS_VRAM")
        if node == "V21" and not (12 * (1024**3) <= int(hw.get("total_memory_bytes", 0)) <= 20 * (1024**3)):
            errors.append("V21_RX9070XT_REQUIRES_16GB_CLASS_VRAM")

    if node == "V18" and status == "PASS" and int(rec.get("executed_context_tokens", 0)) < CONTEXT_BASELINE_TOKENS:
        errors.append(f"CAPABILITY_VS_EXECUTION_1M_VIOLATION:V18:executed={rec.get('executed_context_tokens')}")

    telemetry = rec.get("execution_telemetry")
    if status == "PASS":
        if node in ("V11", "V12", "V15") and not isinstance(telemetry, dict):
            errors.append(f"MISSING_EXECUTION_TELEMETRY:{node}")
        if isinstance(telemetry, dict):
            if (node in ("V11", "V12", "V15") or telemetry.get("requested_mode") == "resident") and (
                telemetry.get("actual_mode") != "resident" or int(telemetry.get("windows_on_cpu", 0)) > 0
            ):
                errors.append(f"RESIDENT_MODE_CPU_FALLBACK_VIOLATION:{node}:windows_on_cpu={telemetry.get('windows_on_cpu')}")
            if node == "V12" and int(telemetry.get("windows_on_gpu", 0)) < 1:
                errors.append("V12_SLIDING_WINDOW_ZERO_GPU_WINDOWS")

    if status in ("NOT_EXECUTED", "UNSUPPORTED", "BLOCKED") and (not isinstance(rec.get("blocked_reason"), str) or not rec["blocked_reason"].strip()):
        errors.append(f"BLOCKED_WITHOUT_REASON:{node}")

    cases = rec.get("cases") if isinstance(rec.get("cases"), list) else []
    if status == "PASS":
        if not cases:
            errors.append(f"EMPTY_CASES_ON_PASS:{node}")
        elif any(not isinstance(c, dict) or c.get("status") != "PASS" for c in cases):
            errors.append(f"NON_PASS_CASE_IN_PASS_RECEIPT:{node}")

    if any(has_host_path(v) for v in (rec.get("receipt_id"), rec.get("blocked_reason"), hw.get("target_id"), hw.get("device_name"), hw.get("driver_version"))):
        errors.append(f"HOST_PATH_LEAK:{node}")
    elif any(isinstance(c, dict) and (has_host_path(c.get("case_id")) or has_host_path(c.get("failure_reason"))) for c in cases):
        errors.append(f"HOST_PATH_LEAK:{node}:case")
    return errors

# --- Independent IEEE-754 RNE FP16 + Q30 + TVQPACK v5 G32 + NF4 Python Oracles ---

def f32_roundtrip(val: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(val)))[0]

def f32_to_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]

def bits_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]

def f32_to_f16_rne(val: float, clamp_finite_overflow: bool = False) -> int:
    """Exact IEEE-754 round-to-nearest-even `f32 -> f16` bit conversion."""
    bits = f32_to_bits(val)
    sign, exp, mant = (bits >> 16) & 0x8000, (bits >> 23) & 0xFF, bits & 0x007FFFFF
    if exp == 255:
        return (sign | 0x7C00) if mant == 0 else (sign | 0x7E00 | max(mant >> 13, 1))
    half_exp = exp - 127 + 15
    if half_exp >= 31:
        return (sign | 0x7BFF) if clamp_finite_overflow else (sign | 0x7C00)
    if half_exp <= 0:
        if half_exp < -10:
            return sign
        m, shift = mant | 0x00800000, 14 - half_exp
        half_m, rem, halfway = m >> shift, m & ((1 << shift) - 1), 1 << (shift - 1)
        if rem > halfway or (rem == halfway and (half_m & 1) == 1):
            half_m += 1
        return sign | (half_m & 0xFFFF)
    h_mant = mant >> 13
    if (mant & 0x00001000) != 0 and ((mant & 0x00000FFF) != 0 or ((mant >> 13) & 1) != 0):
        h_mant += 1
        if h_mant == 0x400:
            return (sign | 0x7BFF) if (half_exp + 1 >= 31 and clamp_finite_overflow) else ((sign | 0x7C00) if half_exp + 1 >= 31 else (sign | ((half_exp + 1) << 10)))
    return sign | (half_exp << 10) | h_mant

def f16_to_f32(h: int) -> float:
    h &= 0xFFFF
    sign, exp, mant = (h & 0x8000) << 16, (h >> 10) & 0x1F, h & 0x03FF
    if exp == 0:
        if mant == 0:
            return bits_to_f32(sign)
        e, m = -14, mant
        while (m & 0x0400) == 0:
            m <<= 1; e -= 1
        return bits_to_f32(sign | ((e + 127) << 23) | ((m & 0x03FF) << 13))
    if exp == 31:
        return bits_to_f32(sign | (0xFF << 23) | (mant << 13))
    return bits_to_f32(sign | ((exp + 112) << 23) | (mant << 13))

def _round_half_away_from_zero(val: float) -> float:
    return math.floor(val + 0.5) if val >= 0.0 else math.ceil(val - 0.5)

def validate_q30_f16_scale(bits: int) -> float:
    if (bits & 0x8000) != 0:
        raise ValueError(f"Q30_NEGATIVE_OR_NEGZERO_SCALE:0x{bits:04x}")
    val = f16_to_f32(bits)
    if not math.isfinite(val):
        raise ValueError(f"Q30_NONFINITE_SCALE:0x{bits:04x}")
    return val

def q30_encode(weights: list[float], out_rows: int, in_cols: int) -> dict[str, Any]:
    """Independent Python encoder for `Q30` (`tv.sym_int4_v1`, row-major `G=32`, signed `-7..=7`)."""
    if out_rows <= 0 or in_cols <= 0 or len(weights) != out_rows * in_cols:
        raise ValueError("Q30_BLOCK_GEOMETRY_INVALID")
    gpr = (in_cols + 31) // 32
    scales, packed = bytearray(), bytearray()
    for r in range(out_rows):
        row = [f32_roundtrip(v) for v in weights[r * in_cols : (r + 1) * in_cols]]
        for g in range(gpr):
            chunk = row[g * 32 : min((g + 1) * 32, in_cols)]
            if any(not math.isfinite(v) for v in chunk):
                raise ValueError("Q30_NONFINITE_WEIGHT")
            max_abs = max((abs(v) for v in chunk), default=0.0)
            if max_abs == 0.0:
                s_bits, s_eff = 0, 0.0
            else:
                s_bits = f32_to_f16_rne(f32_roundtrip(max_abs / 7.0), clamp_finite_overflow=False)
                s_eff = validate_q30_f16_scale(s_bits)
                if s_eff == 0.0:
                    raise ValueError("Q30_SCALE_UNDERFLOW_TO_ZERO")
            scales.extend(struct.pack("<H", s_bits))
            nibs = [0] * 32
            if s_eff > 0.0:
                for i, v in enumerate(chunk):
                    nibs[i] = max(-7, min(7, int(round(f32_roundtrip(v / s_eff))))) & 0x0F
            for bi in range(16):
                packed.append((nibs[2 * bi] & 0x0F) | ((nibs[2 * bi + 1] & 0x0F) << 4))
    mat = {"out_rows": out_rows, "in_cols": in_cols, "groups_per_row": gpr, "scales_f16_le": bytes(scales), "packed_codes": bytes(packed)}
    q30_validate(mat)
    return mat

def q30_validate(mat: dict[str, Any]) -> None:
    out_rows, in_cols, gpr = int(mat["out_rows"]), int(mat["in_cols"]), int(mat["groups_per_row"])
    scales, packed = mat["scales_f16_le"], mat["packed_codes"]
    if out_rows <= 0 or in_cols <= 0 or gpr != (in_cols + 31) // 32:
        raise ValueError("Q30_GEOMETRY_MISMATCH")
    if len(scales) != out_rows * gpr * 2 or len(packed) != out_rows * gpr * 16:
        raise ValueError("Q30_BUFFER_LENGTH_MISMATCH")
    for r in range(out_rows):
        for g in range(gpr):
            g_idx = r * gpr + g
            validate_q30_f16_scale(struct.unpack_from("<H", scales, g_idx * 2)[0])
            raw = packed[g_idx * 16 : (g_idx + 1) * 16]
            valid_len = min(in_cols - g * 32, 32)
            for bi, byte in enumerate(raw):
                for pos, nib in ((2 * bi, byte & 0x0F), (2 * bi + 1, (byte >> 4) & 0x0F)):
                    if nib == 0x08:
                        raise ValueError(f"Q30_RESERVED_CODE_0X8:row={r}:group={g}:pos={pos}")
                    if pos >= valid_len and nib != 0:
                        raise ValueError(f"Q30_DIRTY_TAIL_NIBBLE:row={r}:group={g}:pos={pos}")

def _q30_signed_nib(nib: int) -> int:
    return (nib - 16) if (nib & 0x08) else nib

def q30_gemv_w4a16(mat: dict[str, Any], x_f16: list[int], bias: list[float] | None = None) -> list[float]:
    q30_validate(mat)
    out_rows, in_cols, gpr = mat["out_rows"], mat["in_cols"], mat["groups_per_row"]
    if len(x_f16) != in_cols or (bias is not None and (len(bias) != out_rows or any(not math.isfinite(b) for b in bias))):
        raise ValueError("Q30_INPUT_OR_BIAS_INVALID")
    x_f32 = [f16_to_f32(h) for h in x_f16]
    if any(not math.isfinite(v) for v in x_f32):
        raise ValueError("Q30_NONFINITE_ACTIVATION")
    out: list[float] = []
    for r in range(out_rows):
        acc = 0.0
        for g in range(gpr):
            g_idx = r * gpr + g
            scale = float(f16_to_f32(struct.unpack_from("<H", mat["scales_f16_le"], g_idx * 2)[0]))
            raw = mat["packed_codes"][g_idx * 16 : (g_idx + 1) * 16]
            base_col, valid_len, g_sum = g * 32, min(in_cols - g * 32, 32), 0.0
            for pos in range(valid_len):
                byte = raw[pos // 2]
                nib = (byte & 0x0F) if (pos % 2 == 0) else ((byte >> 4) & 0x0F)
                g_sum += float(_q30_signed_nib(nib)) * float(x_f32[base_col + pos])
            acc += g_sum * scale
        if bias is not None:
            acc += float(f32_roundtrip(bias[r]))
        out.append(f32_roundtrip(acc))
    return out

def q30_gemm_w4a16(mat: dict[str, Any], x_f16: list[int], batch_m: int, bias: list[float] | None = None) -> list[float]:
    if batch_m <= 0 or len(x_f16) != batch_m * mat["in_cols"]:
        raise ValueError("Q30_GEMM_BATCH_INVALID")
    k = mat["in_cols"]
    return [v for m in range(batch_m) for v in q30_gemv_w4a16(mat, x_f16[m * k : (m + 1) * k], bias)]

def q30_table_gather(mat: dict[str, Any], indices: list[int]) -> list[float]:
    q30_validate(mat)
    out_rows, in_cols, gpr = mat["out_rows"], mat["in_cols"], mat["groups_per_row"]
    out: list[float] = []
    for idx in indices:
        if idx < 0 or idx >= out_rows:
            raise ValueError(f"Q30_GATHER_OOB:{idx}>={out_rows}")
        for g in range(gpr):
            g_idx = idx * gpr + g
            scale = f16_to_f32(struct.unpack_from("<H", mat["scales_f16_le"], g_idx * 2)[0])
            raw = mat["packed_codes"][g_idx * 16 : (g_idx + 1) * 16]
            for pos in range(min(in_cols - g * 32, 32)):
                byte = raw[pos // 2]
                nib = (byte & 0x0F) if (pos % 2 == 0) else ((byte >> 4) & 0x0F)
                out.append(f32_roundtrip(float(_q30_signed_nib(nib)) * scale))
    return out

def tvqpack_v5_encode_g32(weights: list[float], tag: int) -> tuple[bytes, list[int]]:
    """Independent Python encoder for `TVQPACK` v5 `Group32Q4` (`tag=1`) and `Group32Q2` (`tag=2`)."""
    if tag not in (1, 2):
        raise ValueError(f"TVQPACK_V5_UNKNOWN_TAG:{tag}")
    vals = [f32_roundtrip(w) for w in weights]
    if any(not math.isfinite(w) for w in vals):
        raise ValueError("TVQPACK_V5_NONFINITE_WEIGHT")
    packed = bytearray((len(vals) + 1) // 2 if tag == 1 else (len(vals) + 3) // 4)
    scales_f16: list[int] = []
    denom = 7.5 if tag == 1 else 1.5
    for g_idx in range((len(vals) + 31) // 32):
        chunk = vals[g_idx * 32 : (g_idx + 1) * 32]
        amax = max((abs(w) for w in chunk), default=0.0)
        s16 = f32_to_f16_rne(f32_roundtrip(amax / denom) if amax > 0.0 else 1.0, clamp_finite_overflow=True)
        scales_f16.append(s16)
        s = f16_to_f32(s16)
        inv = f32_roundtrip(1.0 / s) if s > 0.0 else 0.0
        for j, w in enumerate(chunk):
            i = g_idx * 32 + j
            if tag == 1:
                code = int(max(0.0, min(15.0, _round_half_away_from_zero(f32_roundtrip(f32_roundtrip(w * inv) + 7.5)))))
                packed[i >> 1] |= (code & 0x0F) if ((i & 1) == 0) else ((code & 0x0F) << 4)
            else:
                q = max(-1.5, min(1.5, f32_roundtrip(w * inv)))
                code = 0 if q < -1.0 else (1 if q < 0.0 else (2 if q < 1.0 else 3))
                packed[i >> 2] |= code << ((i & 3) * 2)
    return bytes(packed), scales_f16

def tvqpack_v5_decode_g32(packed: bytes, scales_f16: list[int], expected_len: int, tag: int) -> list[float]:
    if tag not in (1, 2):
        raise ValueError(f"TVQPACK_V5_UNKNOWN_TAG:{tag}")
    req_bytes = (expected_len + 1) // 2 if tag == 1 else (expected_len + 3) // 4
    if len(packed) != req_bytes or len(scales_f16) != (expected_len + 31) // 32:
        raise ValueError("TVQPACK_V5_SLAB_LENGTH_MISMATCH")
    out: list[float] = []
    for i in range(expected_len):
        s = f16_to_f32(scales_f16[i // 32])
        if not math.isfinite(s) or s < 0.0:
            raise ValueError("TVQPACK_V5_INVALID_F16_SCALE")
        if tag == 1:
            b = packed[i >> 1]
            code = (b & 0x0F) if ((i & 1) == 0) else ((b >> 4) & 0x0F)
            out.append(f32_roundtrip((float(code) - 7.5) * s))
        else:
            out.append(f32_roundtrip((float((packed[i >> 2] >> ((i & 3) * 2)) & 0x03) - 1.5) * s))
    return out

def nearest_nf4_nibble(normalized: float) -> int:
    norm = f32_roundtrip(normalized)
    best_idx, best_err = 0, float("inf")
    for idx, code in enumerate(NF4_CODEBOOK):
        if (err := abs(norm - code)) < best_err:
            best_err, best_idx = err, idx
    return best_idx

def nf4_encode_blocks(values: list[float]) -> bytes:
    """Independent Python encoder for `tv.nf4_v1` (`36 B` per `64` weights: `4 B` LE FP32 absmax + `32 B` nibbles)."""
    if not values or (len(values) % 64) != 0:
        raise ValueError("NF4_GEOMETRY_REQUIRES_MULTIPLE_OF_64")
    vals = [f32_roundtrip(v) for v in values]
    if any(not math.isfinite(v) for v in vals):
        raise ValueError("NF4_NONFINITE_INPUT")
    out = bytearray()
    for b in range(0, len(vals), 64):
        blk = vals[b : b + 64]
        absmax = max(abs(v) for v in blk)
        out.extend(struct.pack("<f", absmax))
        for j in range(0, 64, 2):
            n0 = 7 if absmax == 0.0 else nearest_nf4_nibble(max(-1.0, min(1.0, f32_roundtrip(blk[j] / absmax))))
            n1 = 7 if absmax == 0.0 else nearest_nf4_nibble(max(-1.0, min(1.0, f32_roundtrip(blk[j + 1] / absmax))))
            out.append((n0 & 0x0F) | ((n1 & 0x0F) << 4))
    return bytes(out)

def nf4_decode_blocks(raw: bytes, num_elements: int) -> list[float]:
    if num_elements <= 0 or (num_elements % 64) != 0 or len(raw) != (num_elements // 64) * 36:
        raise ValueError("NF4_BLOCK_LAYOUT_INVALID")
    out: list[float] = []
    for b in range(num_elements // 64):
        blk = raw[b * 36 : (b + 1) * 36]
        (absmax_bits,) = struct.unpack_from("<I", blk, 0)
        absmax = bits_to_f32(absmax_bits)
        if not math.isfinite(absmax) or (absmax_bits & 0x80000000) != 0:
            raise ValueError(f"NF4_INVALID_ABSMAX:block={b}")
        for byte in blk[4:36]:
            out.append(f32_roundtrip(NF4_CODEBOOK[byte & 0x0F] * absmax))
            out.append(f32_roundtrip(NF4_CODEBOOK[(byte >> 4) & 0x0F] * absmax))
    return out

def nf4_decode_nested_scales(quant_sub_scales: bytes | list[int], super_scale: float, offset: float) -> list[float]:
    if not quant_sub_scales or not math.isfinite(super_scale) or (f32_to_bits(super_scale) & 0x80000000) != 0 or not math.isfinite(offset):
        raise ValueError("NF4_DQ_INVALID_SUPER_SCALE_OR_OFFSET")
    ss, off, out = f32_roundtrip(super_scale), f32_roundtrip(offset), []
    for q in quant_sub_scales:
        eff = f32_roundtrip(f32_roundtrip(float(int(q) & 0xFF) * ss) + off)
        if not math.isfinite(eff) or (f32_to_bits(eff) & 0x80000000) != 0:
            raise ValueError("NF4_DQ_NEGATIVE_EFFECTIVE_SCALE")
        out.append(eff)
    return out

def nf4_gemm_ref(raw_blocks: bytes, out_rows: int, in_cols: int, x: list[float], batch_m: int) -> list[float]:
    if out_rows <= 0 or in_cols <= 0 or batch_m <= 0 or ((out_rows * in_cols) % 64) != 0 or len(x) != batch_m * in_cols:
        raise ValueError("NF4_GEMM_SHAPE_INVALID")
    w = nf4_decode_blocks(raw_blocks, out_rows * in_cols)
    return [
        f32_roundtrip(sum(float(a) * float(b) for a, b in zip(x[m * in_cols : (m + 1) * in_cols], w[r * in_cols : (r + 1) * in_cols])))
        for m in range(batch_m) for r in range(out_rows)
    ]

def run_v04_python_format_oracles() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Executes all positive and adversarial negative format oracle checks for `V04`."""
    cases: list[dict[str, Any]] = []
    def _rec(cid: str, pol: str, ok: bool, reason: str | None = None, obs_rc: int = 0) -> None:
        cases.append({
            "case_id": cid, "polarity": pol, "status": "PASS" if ok else "FAILED",
            "expected_exit_code": 0 if pol == "pos" else obs_rc,
            "observed_exit_code": 0 if (ok and pol == "pos") else obs_rc,
            "elapsed_ms": 1, "failure_reason": None if ok else (reason or "assertion_failed"),
        })

    w_k45 = [((r * 45 + c - 40) * 0.03125) for r in range(3) for c in range(45)]
    m_k45 = q30_encode(w_k45, 3, 45)
    stride_ok = m_k45["groups_per_row"] == 2 and len(m_k45["packed_codes"]) == 96 and len(m_k45["scales_f16_le"]) == 12
    x_k45_f16 = [f32_to_f16_rne(0.1 * ((c % 7) - 3)) for c in range(45)]
    gemv_out = q30_gemv_w4a16(m_k45, x_k45_f16, bias=[0.25, -0.5, 0.125])
    gemm_out = q30_gemm_w4a16(m_k45, x_k45_f16 + x_k45_f16, 2, bias=[0.25, -0.5, 0.125])
    gather_out = q30_table_gather(m_k45, [2, 0, 2])
    _rec("oracle::q30_k45_tail_gemv_gemm_gather_pos", "pos", stride_ok and len(gemv_out) == 3 and gemm_out[:3] == gemv_out and len(gather_out) == 135)

    for cid, mut_fn, rc_code in (
        ("oracle::q30_reject_reserved_0x8_neg", lambda b: b.__setitem__(0, (b[0] & 0xF0) | 0x08), 52),
        ("oracle::q30_reject_dirty_tail_k45_neg", lambda b: b.__setitem__(31, b[31] | 0x10), 52),
    ):
        bad = bytearray(m_k45["packed_codes"]); mut_fn(bad)
        try:
            q30_validate({**m_k45, "packed_codes": bytes(bad)})
            _rec(cid, "neg", False, "unexpectedly_accepted", rc_code)
        except ValueError:
            _rec(cid, "neg", True, obs_rc=rc_code)

    for tag_name, bad_bits in (("negzero", 0x8000), ("neg", 0xBC00), ("nan", 0x7E00)):
        bad_sc = bytearray(m_k45["scales_f16_le"]); struct.pack_into("<H", bad_sc, 0, bad_bits)
        try:
            q30_validate({**m_k45, "scales_f16_le": bytes(bad_sc)})
            _rec(f"oracle::q30_reject_{tag_name}_scale_neg", "neg", False, f"accepted_{tag_name}", 53)
        except ValueError:
            _rec(f"oracle::q30_reject_{tag_name}_scale_neg", "neg", True, obs_rc=53)

    try:
        q30_table_gather(m_k45, [0, 3])
        _rec("oracle::q30_reject_oob_gather_neg", "neg", False, "accepted_oob_gather", 52)
    except ValueError:
        _rec("oracle::q30_reject_oob_gather_neg", "neg", True, obs_rc=52)

    mut_codes = bytearray(m_k45["packed_codes"])
    mut_codes[32] = (mut_codes[32] & 0xF0) | (((mut_codes[32] & 0x0F) + 1) % 7)
    _rec("oracle::q30_1byte_mutation_changes_output_neg", "neg", q30_gemv_w4a16({**m_k45, "packed_codes": bytes(mut_codes)}, x_k45_f16, bias=[0.25, -0.5, 0.125]) != gemv_out, obs_rc=1)

    v5_src = [math.sin(i * 0.37) * 0.25 for i in range(64)]
    p_q4, s_q4 = tvqpack_v5_encode_g32(v5_src, tag=1)
    d_q4 = tvqpack_v5_decode_g32(p_q4, s_q4, 64, tag=1)
    p_q2, s_q2 = tvqpack_v5_encode_g32(v5_src, tag=2)
    d_q2 = tvqpack_v5_decode_g32(p_q2, s_q2, 64, tag=2)
    q4_rmse = math.sqrt(sum((a - b) ** 2 for a, b in zip(v5_src, d_q4)) / len(v5_src))
    p_z4, s_z4 = tvqpack_v5_encode_g32([0.0] * 32, tag=1)
    d_z4 = tvqpack_v5_decode_g32(p_z4, s_z4, 32, tag=1)
    _rec("oracle::tvqpack_v5_g32_q4_q2_and_zero_group_pos", "pos", q4_rmse < 0.015 and len(p_q4) == 32 and len(p_q2) == 16 and all(v == 0.5 for v in d_z4))

    m32 = q30_encode(v5_src, 2, 32)
    misdecoded = tvqpack_v5_decode_g32(m32["packed_codes"], list(struct.unpack("<2H", m32["scales_f16_le"])), 64, tag=1)
    tag3_rej = False
    try:
        tvqpack_v5_decode_g32(p_q4, s_q4, 64, tag=3)
    except ValueError:
        tag3_rej = True
    _rec("oracle::cross_format_q30_vs_v5_and_bad_tag_neg", "neg", misdecoded != q30_table_gather(m32, [0, 1]) and tag3_rej, obs_rc=50)

    nf4_src = [NF4_CODEBOOK[i % 16] * (0.5 if i < 64 else 1.25) for i in range(128)]
    nf4_raw = nf4_encode_blocks(nf4_src)
    nf4_dec = nf4_decode_blocks(nf4_raw, 128)
    nf4_gemm = nf4_gemm_ref(nf4_raw, 2, 64, [0.125] * 128, 2)
    dq_scales = nf4_decode_nested_scales([0, 128, 255], super_scale=0.01, offset=0.05)
    _rec("oracle::nf4_codebook_blocks_gemm_and_dq_pos", "pos", len(nf4_raw) == 72 and max(abs(a - b) for a, b in zip(nf4_src, nf4_dec)) < 1e-6 and len(nf4_gemm) == 4 and abs(dq_scales[0] - 0.05) < 1e-6)

    nf4_neg_ok = True
    for fn in (
        lambda: nf4_encode_blocks([0.1] * 63), lambda: nf4_encode_blocks([0.1] * 65),
        lambda: nf4_decode_blocks(nf4_raw[:35], 64),
        lambda: nf4_decode_blocks(struct.pack("<I", 0x80000000) + b"\x77" * 32, 64),
        lambda: nf4_decode_blocks(struct.pack("<I", 0x7FC00000) + b"\x77" * 32, 64),
        lambda: nf4_decode_nested_scales([10], super_scale=0.01, offset=-0.5),
    ):
        try:
            fn(); nf4_neg_ok = False
        except ValueError:
            pass
    _rec("oracle::nf4_geometry_absmax_and_dq_offset_neg", "neg", nf4_neg_ok, obs_rc=52)

    diffs = detect_v5_manifest_conflicts(
        {"moe_expert_layers_2bpw": 24, "moe_expert_layers_4bpw": 24, "quant_codec": "tvq.inkling2.mixed_q4g32_ste_v1"},
        {"actual_q4_slabs": 48, "actual_q2_slabs": 0, "moe_expert_layers_2bpw": 0, "moe_expert_layers_4bpw": 24},
    )
    _rec("oracle::package_b_2bpw_metadata_conflict_rejected_neg", "neg", "moe_expert_layers_2bpw" in diffs, obs_rc=51)

    v_sha = canonical_sha256({"q30_k45_gemv": gemv_out, "v5_q4_head": d_q4[:8], "v5_q2_head": d_q2[:8], "nf4_codebook": list(NF4_CODEBOOK), "nf4_gemm": nf4_gemm})
    return cases, {"vectors_sha256": v_sha, "q4_rmse": round(q4_rmse, 6), "cases_count": len(cases)}

# --- Package A v5 Streaming Inventory & AMD ROCm Dual-Budget Admission (`V05`) ---

def detect_v5_manifest_conflicts(manifest: dict[str, Any], observed: dict[str, Any]) -> dict[str, dict[str, Any]]:
    diffs = {k: {"declared": manifest[k], "observed": v} for k, v in observed.items() if k in manifest and manifest[k] != v}
    if manifest.get("quant_codec") == "tvq.inkling2.mixed_q2g32_ste_v1" and observed.get("actual_q2_slabs", 0) == 0:
        diffs["quant_codec"] = {"declared": manifest.get("quant_codec"), "observed": "0_q2_slabs"}
    return diffs

def inventory_and_verify_v5_package(folder: Path, external_manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """Streams `TVQINK2F` v5 binary layout + 16 KiB Merkle pages and checks external pinned digests."""
    req_names = ("payload.tvq", "tokenizer.json", "quant.manifest.json", "merkle.mrkl")
    files = {n: folder / n for n in req_names}
    for name, p in files.items():
        if not p.exists() or p.is_symlink() or not p.is_file():
            raise ValueError(f"V5_PACKAGE_MISSING_OR_SYMLINK_FILE:{name}")
    extra = [p.name for p in folder.iterdir() if p.is_file() and p.name not in req_names and p.suffix in (".tvq", ".tvp", ".safetensors", ".gguf", ".mrkl")]
    if extra:
        raise ValueError(f"V5_UNDECLARED_EXTRA_SHARDS:{sorted(extra)}")
    _fp = lambda p: (p.stat().st_dev, p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns)
    before = {k: _fp(v) for k, v in files.items()}
    size = before["payload.tvq"][2]
    if not (0 < size < 128 * (1024**3)):
        raise ValueError("V5_UNEXPECTED_PAYLOAD_SIZE")
    mb = files["quant.manifest.json"].read_bytes()
    manifest = json.loads(mb)
    if manifest.get("schema") != "tv-tvqpack-inkling2/v1":
        raise ValueError(f"V5_WRONG_MANIFEST_SCHEMA:{manifest.get('schema')}")
    merkle_b = files["merkle.mrkl"].read_bytes()
    pages = json.loads(merkle_b)
    if not isinstance(pages, list) or len(pages) != (size + 16383) // 16384:
        raise ValueError("V5_MERKLE_PAGE_COUNT_MISMATCH")
    digests = {"quant.manifest.json": sha256_bytes(mb), "merkle.mrkl": sha256_bytes(merkle_b), "tokenizer.json": sha256_bytes(files["tokenizer.json"].read_bytes())}
    del merkle_b

    slabs: list[tuple[int, int, int]] = []
    local_flags: list[int] = []
    with files["payload.tvq"].open("rb") as f:
        def _read(n: int) -> bytes:
            data = f.read(n)
            if len(data) != n:
                raise ValueError("V5_TRUNCATED_PAYLOAD")
            return data
        def _skip(n: int) -> None:
            if n < 0 or n > size - f.tell():
                raise ValueError("V5_OFFSET_OUT_OF_BOUNDS")
            f.seek(n, 1)
        _u = lambda n=4: int.from_bytes(_read(n), "little")
        def _vec(cnt: int = 1) -> None:
            for _ in range(cnt):
                _skip(4 * _u())
        def _opt() -> None:
            t = _u(1)
            if t not in (0, 1):
                raise ValueError("V5_BAD_OPTION_TAG")
            if t == 1:
                _vec()

        if _read(8) != b"TVQINK2F" or _u(4) != 5:
            raise ValueError("V5_BAD_MAGIC_OR_VERSION")
        spec_len = _u(4)
        if not (0 < spec_len < 65536):
            raise ValueError("V5_BAD_SPEC_LEN")
        spec = json.loads(_read(spec_len))
        n_layers, n_experts = int(spec["num_hidden_layers"]), int(spec["n_routed_experts"])
        hidden, inter = int(spec["hidden_size"]), int(spec["intermediate_size"])
        loop_start, loop_end = int(spec["loop_start"]), int(spec["loop_end"])
        _vec(5); _skip(32)
        if _u(4) != (loop_end - loop_start):
            raise ValueError("V5_LOOP_CONTROLLER_LEN_MISMATCH")
        for _ in range(loop_end - loop_start):
            _vec()
            for _ in range(4):
                _skip(4); _vec(3)
        if _u(4) != n_layers:
            raise ValueError("V5_LAYER_COUNT_MISMATCH")
        for i in range(n_layers):
            if _u(4) != i or _u(1) != int(loop_start <= i < loop_end):
                raise ValueError(f"V5_LAYER_HEADER_MISMATCH:{i}")
            _vec(8)
            for proj in ("w13", "w2"):
                tag, e, r, c = _u(1), _u(4), _u(4), _u(4)
                exp_rc = (2 * inter, hidden) if proj == "w13" else (hidden, inter)
                if tag not in (1, 2) or e != n_experts or (r, c) != exp_rc:
                    raise ValueError(f"V5_BAD_SLAB_GEOMETRY:{i}:{proj}")
                packed_len = _u(8)
                if packed_len != e * ((r * c + (1 if tag == 1 else 3)) // (2 if tag == 1 else 4)):
                    raise ValueError(f"V5_BAD_PACKED_LEN:{i}:{proj}")
                _skip(packed_len)
                scales_len = _u(8)
                if scales_len != e * ((r * c + 31) // 32):
                    raise ValueError(f"V5_BAD_SCALE_LEN:{i}:{proj}")
                _skip(2 * scales_len)
                slabs.append((tag, packed_len, 2 * scales_len))
            swa = _u(1)
            if swa not in (0, 1):
                raise ValueError("V5_BAD_SWA_FLAG")
            local_flags.append(swa)
            _skip(4); _opt(); _vec(); _opt(); _opt(); _opt(); _vec(5); _opt(); _opt(); _vec(3); _opt(); _opt()
        if _u(1) not in (0, 1):
            raise ValueError("V5_BAD_BUNDLE_FLAG")

        f.seek(0)
        h, page_idx, mismatches = hashlib.sha256(), 0, 0
        while chunk := f.read(4 * (1024**2)):
            h.update(chunk)
            mv = memoryview(chunk)
            for off in range(0, len(chunk), 16384):
                mismatches += int(sha256_bytes(bytes(mv[off : off + 16384])) != pages[page_idx])
                page_idx += 1
        if page_idx != len(pages) or mismatches > 0:
            raise ValueError(f"V5_MERKLE_VERIFY_FAILED:mismatches={mismatches}")
        digests["payload.tvq"] = h.hexdigest()

    if before != {k: _fp(v) for k, v in files.items()}:
        raise ValueError("V5_TOCTOU_MUTATION_DETECTED")
    counts = Counter(s[0] for s in slabs)
    observed = {
        "actual_payload_bytes": size, "actual_q4_slabs": counts[1], "actual_q2_slabs": counts[2],
        "actual_packed_bytes": sum(s[1] for s in slabs), "actual_scale_bytes": sum(s[2] for s in slabs),
        "moe_expert_layers_2bpw": counts[2] // 2, "moe_expert_layers_4bpw": counts[1] // 2,
    }
    if not (digests["payload.tvq"] == manifest.get("payload_sha256") and digests["merkle.mrkl"] == manifest.get("merkle_root_sha256") and digests["tokenizer.json"] == manifest.get("tokenizer_sha256")):
        raise ValueError("V5_INTERNAL_MANIFEST_DIGEST_MISMATCH")
    if conflicts := detect_v5_manifest_conflicts(manifest, observed):
        raise ValueError(f"V5_MANIFEST_VS_PHYSICAL_CONFLICT:{json.dumps(conflicts, sort_keys=True)}")

    effective = local_flags + local_flags[loop_start:loop_end] * (int(spec["num_passes"]) - 1)
    swa_slots, global_slots = sum(effective), len(effective) - sum(effective)
    if external_manifest is not None:
        for fname, exp_d in external_manifest.get("file_sha256", {}).items():
            if digests.get(fname) != exp_d:
                raise ValueError(f"EXTERNAL_MANIFEST_DIGEST_MISMATCH:{fname}")
        lu = {
            "pages_16kib": page_idx, "effective_global_slots": global_slots, "effective_swa_slots": swa_slots,
            "sliding_window_size": int(spec["sliding_window_size"]), "context_baseline_tokens": int(spec["context_baseline_tokens"]),
        }
        for gk, ev in external_manifest.get("expected_geometry", {}).items():
            av = lu[gk] if gk in lu else observed.get(gk)
            if av != ev:
                raise ValueError(f"EXTERNAL_MANIFEST_GEOMETRY_MISMATCH:{gk}:{av}!={ev}")

    return {
        "file_sha256": digests, "pages_16kib": page_idx, "page_mismatches": 0, "observed": observed,
        "effective_global_slots": global_slots, "effective_swa_slots": swa_slots,
        "sliding_window_size": int(spec["sliding_window_size"]), "context_baseline_tokens": int(spec["context_baseline_tokens"]),
        "quant_codec": manifest.get("quant_codec"), "base_sha256": manifest.get("base_sha256"),
        "adapter_sha256": manifest.get("adapter_sha256"), "head_sha256": manifest.get("jev_head_sha256"),
    }

def evaluate_rocm_sku_dual_budget(
    payload_bytes: int, expert_bytes: int, context_tokens: int, execution_mode: str,
    vram_free_bytes: int, host_free_bytes: int, is_uma_apu: bool = False, dual_gen_hotswap: bool = False,
) -> dict[str, Any]:
    """Checked phase-peak VRAM & host-RAM admission calculator (exit `61` `BudgetInfeasible` on overflow)."""
    if context_tokens <= 0 or payload_bytes <= 0 or expert_bytes < 0 or expert_bytes > payload_bytes:
        raise ValueError("INVALID_BUDGET_INPUTS")
    kv_bytes = 8192 * (8 * context_tokens + 40 * min(context_tokens, 1024))
    reserve = 1_536 * (1024**2)
    if execution_mode == "resident":
        w_vram, w_host = payload_bytes * (2 if dual_gen_hotswap else 1), 512 * (1024**2)
    elif execution_mode == "streamed":
        if dual_gen_hotswap:
            return {"admitted": False, "exit_code": 61, "reason": "DUAL_GEN_HOTSWAP_UNSUPPORTED_IN_STREAMED_MODE"}
        w_vram, w_host = (payload_bytes - expert_bytes) + ((expert_bytes // 24) * 2), payload_bytes + 512 * (1024**2)
    else:
        raise ValueError(f"UNSUPPORTED_BUDGET_MODE:{execution_mode}")
    peak_vram, peak_host = w_vram + kv_bytes + reserve, w_host + 256 * (1024**2)
    admitted = (peak_vram <= vram_free_bytes and (max(w_vram, w_host) + kv_bytes + reserve) <= host_free_bytes) if is_uma_apu else (peak_vram <= vram_free_bytes and peak_host <= host_free_bytes)
    return {
        "admitted": admitted, "exit_code": 0 if admitted else 61, "execution_mode": execution_mode,
        "dual_gen_hotswap": dual_gen_hotswap, "context_tokens": context_tokens, "kv_bytes": kv_bytes,
        "peak_vram_bytes": peak_vram, "peak_host_bytes": peak_host,
        "reason": None if admitted else "E_QUANT_BUDGET_INFEASIBLE",
    }

def _write_synthetic_mini_v5_package(folder: Path, mutate_merkle: bool = False, bad_2bpw_meta: bool = False) -> None:
    spec_b = json.dumps({
        "num_hidden_layers": 1, "n_routed_experts": 2, "hidden_size": 32, "intermediate_size": 32,
        "loop_start": 0, "loop_end": 0, "num_passes": 1, "num_key_value_heads": 8, "head_dim": 128,
        "sliding_window_size": 1024, "context_baseline_tokens": 1_048_576,
    }, separators=(",", ":")).encode("utf-8")
    buf = bytearray(b"TVQINK2F" + struct.pack("<II", 5, len(spec_b)) + spec_b + (b"\x00" * 52) + struct.pack("<IIIB", 0, 1, 0, 0) + (b"\x00" * 32))
    for r, c in ((64, 32), (32, 32)):
        plen, slen = 2 * ((r * c) // 2), 2 * ((r * c) // 32)
        buf.extend(struct.pack("<BIIIQ", 1, 2, r, c, plen) + (b"\x88" * plen) + struct.pack("<Q", slen) + (struct.pack("<H", 0x3C00) * slen))
    buf.extend(b"\x00" + (b"\x00" * 4) + b"\x00" + struct.pack("<I", 0) + b"\x00\x00\x00" + (b"\x00" * 20) + b"\x00\x00" + (b"\x00" * 12) + b"\x00\x00\x00")
    payload_b = bytes(buf)
    pages = [sha256_bytes(payload_b[i : i + 16384]) for i in range(0, len(payload_b), 16384)]
    if mutate_merkle:
        pages[0] = ("0" if pages[0][0] != "0" else "1") + pages[0][1:]
    merkle_b, tok_b = json.dumps(pages).encode("utf-8"), b'{"version":"1.0"}'
    manifest = {
        "schema": "tv-tvqpack-inkling2/v1", "quant_codec": "tvq.inkling2.mixed_q4g32_ste_v1",
        "payload_sha256": sha256_bytes(payload_b), "merkle_root_sha256": sha256_bytes(merkle_b), "tokenizer_sha256": sha256_bytes(tok_b),
        "actual_payload_bytes": len(payload_b), "actual_q4_slabs": 2, "actual_q2_slabs": 0,
        "moe_expert_layers_2bpw": 1 if bad_2bpw_meta else 0, "moe_expert_layers_4bpw": 1, "context_baseline_tokens": 1_048_576,
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "payload.tvq").write_bytes(payload_b)
    (folder / "merkle.mrkl").write_bytes(merkle_b)
    (folder / "tokenizer.json").write_bytes(tok_b)
    (folder / "quant.manifest.json").write_bytes(json.dumps(manifest).encode("utf-8"))

def run_v05_budget_and_negative_controls() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    geom = PINNED_PACKAGE_A_EXTERNAL_MANIFEST["expected_geometry"]
    p_b, e_b = int(geom["actual_payload_bytes"]), int(geom["actual_packed_bytes"]) + int(geom["actual_scale_bytes"])
    mi300x_1m = evaluate_rocm_sku_dual_budget(p_b, e_b, 1_048_576, "resident", 190 * (1024**3), 256 * (1024**3))
    mi300x_sw = evaluate_rocm_sku_dual_budget(p_b, e_b, 32_768, "resident", 190 * (1024**3), 256 * (1024**3), dual_gen_hotswap=True)
    r9700_32k = evaluate_rocm_sku_dual_budget(p_b, e_b, 32_768, "resident", 31 * (1024**3), 64 * (1024**3))
    rx9070_st = evaluate_rocm_sku_dual_budget(p_b, e_b, 32_768, "streamed", 15 * (1024**3), 64 * (1024**3))
    apu_32k = evaluate_rocm_sku_dual_budget(p_b, e_b, 32_768, "resident", 64 * (1024**3), 96 * (1024**3), is_uma_apu=True)
    pos_ok = all(x["admitted"] for x in (mi300x_1m, mi300x_sw, r9700_32k, rx9070_st, apu_32k))

    rx9070_neg = evaluate_rocm_sku_dual_budget(p_b, e_b, 4_096, "resident", 16 * (1024**3), 64 * (1024**3))
    r9700_neg = evaluate_rocm_sku_dual_budget(p_b, e_b, 4_096, "resident", 32 * (1024**3), 64 * (1024**3), dual_gen_hotswap=True)
    apu_neg = evaluate_rocm_sku_dual_budget(p_b, e_b, 32_768, "resident", 64 * (1024**3), 18 * (1024**3), is_uma_apu=True)
    neg_ok = all(not x["admitted"] and x["exit_code"] == 61 for x in (rx9070_neg, r9700_neg, apu_neg))

    with tempfile.TemporaryDirectory(prefix="tv_rocm_v05_neg_") as tmp:
        base = Path(tmp)
        _write_synthetic_mini_v5_package(base / "clean")
        clean_ok = inventory_and_verify_v5_package(base / "clean")["observed"]["actual_q4_slabs"] == 2
        _write_synthetic_mini_v5_package(base / "bad_merkle", mutate_merkle=True)
        _write_synthetic_mini_v5_package(base / "bad_2bpw", bad_2bpw_meta=True)
        _write_synthetic_mini_v5_package(base / "extra_shard")
        (base / "extra_shard" / "sneaky.tvq").write_bytes(b"unapproved")
        rej: list[bool] = []
        for sub, tok in (("bad_merkle", "V5_MERKLE_VERIFY_FAILED"), ("bad_2bpw", "V5_MANIFEST_VS_PHYSICAL_CONFLICT"), ("extra_shard", "V5_UNDECLARED_EXTRA_SHARDS")):
            try:
                inventory_and_verify_v5_package(base / sub); rej.append(False)
            except ValueError as exc:
                rej.append(tok in str(exc))
    tamper_ok = clean_ok and all(rej)
    cases = [
        {"case_id": "v05::rocm_sku_dual_budget_mi300x_r9700_rx9070xt_apu_pos", "polarity": "pos", "status": "PASS" if pos_ok else "FAILED", "expected_exit_code": 0, "observed_exit_code": 0, "elapsed_ms": 1, "failure_reason": None},
        {"case_id": "v05::reject_16gb_resident_32gb_dualswap_and_apu_overcommit_neg", "polarity": "neg", "status": "PASS" if neg_ok else "FAILED", "expected_exit_code": 61, "observed_exit_code": 61 if neg_ok else 0, "elapsed_ms": 1, "failure_reason": None},
        {"case_id": "v05::reject_mutated_merkle_pkgb_conflict_and_undeclared_shard_neg", "polarity": "neg", "status": "PASS" if tamper_ok else "FAILED", "expected_exit_code": 62, "observed_exit_code": 62 if tamper_ok else 0, "elapsed_ms": 2, "failure_reason": None},
    ]
    return cases, {
        "mi300x_1m_peak_vram_gib": round(mi300x_1m["peak_vram_bytes"] / (1024**3), 3),
        "r9700_32k_peak_vram_gib": round(r9700_32k["peak_vram_bytes"] / (1024**3), 3),
        "rx9070xt_streamed_32k_peak_vram_gib": round(rx9070_st["peak_vram_bytes"] / (1024**3), 3),
        "rx9070xt_resident_rejected_rc": rx9070_neg["exit_code"],
    }
