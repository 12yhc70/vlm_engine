"""
Pack Qwen2.5-VL-3B-Instruct LLM weights into a single 256-byte aligned W4A16
binary file matching include/vlm/core/weight_format.hpp.

Quantization scheme:
  - Symmetric group-wise INT4 (group_size = 128) stored with +8 unsigned offset:
      q_u4 in [0, 15],  w_hat = (q_u4 - 8) * scale_fp16
  - Packed along K (in_features): 8 consecutive nibbles per little-endian uint32:
      word = sum_{i=0..7} ((q_u4[n, 8*j + i] & 0xF) << (4 * i))
  - Non-linear weights (embed_tokens, RMSNorm weights, QKV biases) stay in FP16.
  - All visual.* weights are skipped (deployed via TensorRT ViT engine).

Usage (PowerShell):
    D:\\Anaconda3\\envs\\deep-learning\\python.exe D:\\vlm_engine\\python\\04_pack_llm_w4a16.py
"""

import argparse
import json
import os
import struct
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
from safetensors import safe_open

MAGIC = b"VLMW4A16"
FORMAT_VERSION = 1
HEADER_SIZE = 256
ENTRY_SIZE = 128
ALIGNMENT = 256

DTYPE_FP16 = 0
DTYPE_FP32 = 1
DTYPE_BF16 = 2
DTYPE_UINT32_W4 = 3

QUANT_SYMMETRIC_INT4_OFFSET8 = 0

HEADER_STRUCT = struct.Struct("<8s4I3Q10I2f3I6I124x")
ENTRY_STRUCT = struct.Struct("<64s2I4I4I3Q")

assert HEADER_STRUCT.size == HEADER_SIZE, f"Header size mismatch: {HEADER_STRUCT.size}"
assert ENTRY_STRUCT.size == ENTRY_SIZE, f"Entry size mismatch: {ENTRY_STRUCT.size}"

LINEAR_PROJS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def align_up(val: int, alignment: int = ALIGNMENT) -> int:
    return (val + alignment - 1) & ~(alignment - 1)


def quantize_w4_sym_offset8(
    weight: torch.Tensor, group_size: int = 128
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Quantize a 2D linear weight [N, K] into:
      - qweight: uint32 numpy array [N, K // 8] (8 nibbles/word, +8 offset)
      - scales : float16 numpy array [N, K // group_size]
    Also returns (cos_sim, rmse) of dequantized weight vs FP32 original.
    """
    assert weight.ndim == 2, f"Expected 2D weight, got {weight.shape}"
    N, K = weight.shape
    assert K % group_size == 0, f"K={K} not divisible by group_size={group_size}"
    assert group_size % 8 == 0, f"group_size={group_size} not divisible by 8"

    w_fp32 = weight.float()
    num_groups = K // group_size
    w_grp = w_fp32.view(N, num_groups, group_size)

    # Symmetric per-group max-abs quantization: q_signed in [-8, 7], scale = amax / 7
    amax = w_grp.abs().amax(dim=-1, keepdim=True)  # [N, num_groups, 1]
    scales_fp32 = (amax / 7.0).clamp(min=1e-8)
    # Quantize scales to FP16 first so q values align with actual FP16 dequant scale
    scales_fp16 = scales_fp32.to(torch.float16)
    scales_eff = scales_fp16.float()

    q_signed = torch.round(w_grp / scales_eff).clamp(-8.0, 7.0).to(torch.int32)
    q_u4 = q_signed + 8  # [N, num_groups, group_size], values in [0, 15]

    # Measure reconstruction error (CosSim & RMSE)
    w_hat = (q_u4.float() - 8.0) * scales_eff
    diff = w_hat - w_grp
    rmse = torch.sqrt((diff * diff).mean()).item()
    cos_sim = (
        (w_hat * w_grp).sum()
        / (w_hat.norm() * w_grp.norm()).clamp(min=1e-12)
    ).item()

    # Pack 8 consecutive K nibbles into one little-endian uint32
    q_flat = q_u4.view(N, K // 8, 8).to(torch.int64)
    shifts = torch.arange(0, 32, 4, dtype=torch.int64, device=weight.device)
    packed_i64 = (q_flat << shifts).sum(dim=-1)  # [N, K // 8]
    qweight_np = packed_i64.cpu().numpy().astype(np.uint32, copy=False)
    scales_np = scales_fp16.squeeze(-1).cpu().numpy().astype(np.float16, copy=False)

    return np.ascontiguousarray(qweight_np), np.ascontiguousarray(scales_np), cos_sim, rmse


class ShardLoader:
    """Lazy loader over safetensors shards using model.safetensors.index.json."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        index_path = os.path.join(model_dir, "model.safetensors.index.json")
        with open(index_path, "r", encoding="utf-8") as f:
            self.weight_map: Dict[str, str] = json.load(f)["weight_map"]
        self._handles: Dict[str, object] = {}

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def get(self, key: str, device: str) -> torch.Tensor:
        shard = self.weight_map[key]
        if shard not in self._handles:
            shard_path = os.path.join(self.model_dir, shard)
            self._handles[shard] = safe_open(shard_path, framework="pt", device="cpu")
        t = self._handles[shard].get_tensor(key)
        return t.to(device) if device != "cpu" else t


def build_tensor_plan(cfg: dict, loader: ShardLoader, group_size: int) -> List[dict]:
    """
    Build deterministic list of output tensors (name, kind, source_key, dtype, shape, ...).
    """
    plan: List[dict] = []
    num_layers = cfg["num_hidden_layers"]
    hidden = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    vocab = cfg["vocab_size"]
    head_dim = hidden // cfg["num_attention_heads"]
    kv_dim = cfg["num_key_value_heads"] * head_dim

    def add_fp16(name: str, shape: Tuple[int, ...]):
        plan.append(
            {
                "name": name,
                "src_key": name,
                "kind": "fp16",
                "dtype": DTYPE_FP16,
                "shape": list(shape),
                "orig_rows": 0,
                "orig_cols": 0,
                "group_size": 0,
                "nbytes": int(np.prod(shape)) * 2,
            }
        )

    def add_w4(prefix: str, out_f: int, in_f: int):
        assert in_f % group_size == 0
        plan.append(
            {
                "name": f"{prefix}.qweight",
                "src_key": f"{prefix}.weight",
                "kind": "w4_qweight",
                "pair_scales": f"{prefix}.scales",
                "dtype": DTYPE_UINT32_W4,
                "shape": [out_f, in_f // 8],
                "orig_rows": out_f,
                "orig_cols": in_f,
                "group_size": group_size,
                "nbytes": out_f * (in_f // 8) * 4,
            }
        )
        plan.append(
            {
                "name": f"{prefix}.scales",
                "src_key": f"{prefix}.weight",
                "kind": "w4_scales",
                "dtype": DTYPE_FP16,
                "shape": [out_f, in_f // group_size],
                "orig_rows": out_f,
                "orig_cols": in_f,
                "group_size": group_size,
                "nbytes": out_f * (in_f // group_size) * 2,
            }
        )

    # 1. Token embeddings (tied with lm_head)
    add_fp16("model.embed_tokens.weight", (vocab, hidden))

    # 2. Transformer layers 0..35
    proj_dims = {
        "self_attn.q_proj": (hidden, hidden),
        "self_attn.k_proj": (kv_dim, hidden),
        "self_attn.v_proj": (kv_dim, hidden),
        "self_attn.o_proj": (hidden, hidden),
        "mlp.gate_proj": (inter, hidden),
        "mlp.up_proj": (inter, hidden),
        "mlp.down_proj": (hidden, inter),
    }

    for i in range(num_layers):
        p = f"model.layers.{i}"
        add_fp16(f"{p}.input_layernorm.weight", (hidden,))
        add_fp16(f"{p}.post_attention_layernorm.weight", (hidden,))

        for proj in LINEAR_PROJS:
            out_f, in_f = proj_dims[proj]
            add_w4(f"{p}.{proj}", out_f, in_f)
            bias_key = f"{p}.{proj}.bias"
            if loader.has(bias_key):
                add_fp16(bias_key, (out_f,))

    # 3. Final RMSNorm
    add_fp16("model.norm.weight", (hidden,))

    # 4. Separate lm_head if not tied
    if not cfg.get("tie_word_embeddings", True) and loader.has("lm_head.weight"):
        add_fp16("lm_head.weight", (vocab, hidden))

    return plan


def pack_llm_w4a16(model_dir: str, output_path: str, group_size: int = 128) -> None:
    t0 = time.perf_counter()
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Model dir : {model_dir}")
    print(f"[INFO] Output    : {output_path}")
    print(f"[INFO] Quant dev : {device} | group_size={group_size}")

    loader = ShardLoader(model_dir)
    plan = build_tensor_plan(cfg, loader, group_size)
    num_tensors = len(plan)

    tensor_table_offset = HEADER_SIZE
    data_section_offset = align_up(tensor_table_offset + num_tensors * ENTRY_SIZE, ALIGNMENT)

    # Pre-compute 256-byte aligned offsets for every tensor
    cursor = data_section_offset
    for item in plan:
        assert len(item["name"].encode("ascii")) < 64, f"Name too long: {item['name']}"
        assert cursor % ALIGNMENT == 0
        item["data_offset"] = cursor
        cursor = align_up(cursor + item["nbytes"], ALIGNMENT)
    total_file_size = cursor

    print(
        f"[INFO] Planned {num_tensors} tensors | "
        f"data_offset={data_section_offset} | "
        f"total_size={total_file_size / (1024**3):.3f} GiB ({total_file_size:,} bytes)"
    )

    # Build Header
    mrope = cfg.get("rope_scaling", {}).get("mrope_section", [16, 24, 24])
    head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]
    header_bytes = HEADER_STRUCT.pack(
        MAGIC,
        FORMAT_VERSION,
        HEADER_SIZE,
        ALIGNMENT,
        num_tensors,
        tensor_table_offset,
        data_section_offset,
        total_file_size,
        cfg["vocab_size"],
        cfg["hidden_size"],
        cfg["intermediate_size"],
        cfg["num_hidden_layers"],
        cfg["num_attention_heads"],
        cfg["num_key_value_heads"],
        head_dim,
        group_size,
        QUANT_SYMMETRIC_INT4_OFFSET8,
        1 if cfg.get("tie_word_embeddings", True) else 0,
        float(cfg["rms_norm_eps"]),
        float(cfg["rope_theta"]),
        int(mrope[0]),
        int(mrope[1]),
        int(mrope[2]),
        int(cfg["bos_token_id"]),
        int(cfg["eos_token_id"]),
        int(cfg["vision_start_token_id"]),
        int(cfg["vision_end_token_id"]),
        int(cfg["image_token_id"]),
        int(cfg["video_token_id"]),
    )

    # Build Tensor Directory Table
    table_chunks = []
    for item in plan:
        shape4 = item["shape"] + [0] * (4 - len(item["shape"]))
        name_bytes = item["name"].encode("ascii")
        table_chunks.append(
            ENTRY_STRUCT.pack(
                name_bytes,
                item["dtype"],
                len(item["shape"]),
                shape4[0],
                shape4[1],
                shape4[2],
                shape4[3],
                item["orig_rows"],
                item["orig_cols"],
                item["group_size"],
                0,
                item["data_offset"],
                item["nbytes"],
                0,
            )
        )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    cached_scales: Dict[str, np.ndarray] = {}
    cos_sims: List[float] = []
    rmses: List[float] = []

    with open(output_path, "wb") as f:
        f.write(header_bytes)
        for chunk in table_chunks:
            f.write(chunk)
        # Pad header + table to data_section_offset
        pad = data_section_offset - f.tell()
        if pad > 0:
            f.write(b"\x00" * pad)

        for idx, item in enumerate(plan):
            assert f.tell() == item["data_offset"], (
                f"Offset mismatch for {item['name']}: tell={f.tell()} vs {item['data_offset']}"
            )
            kind = item["kind"]
            if kind == "fp16":
                t = loader.get(item["src_key"], "cpu").to(torch.float16).contiguous()
                arr = t.numpy()
                assert list(arr.shape) == item["shape"], f"{item['name']}: {arr.shape} != {item['shape']}"
                raw = arr.tobytes()
            elif kind == "w4_qweight":
                t = loader.get(item["src_key"], device)
                qweight_np, scales_np, cos_sim, rmse = quantize_w4_sym_offset8(t, group_size)
                assert list(qweight_np.shape) == item["shape"]
                cached_scales[item["pair_scales"]] = scales_np
                cos_sims.append(cos_sim)
                rmses.append(rmse)
                raw = qweight_np.tobytes()
                del t
            elif kind == "w4_scales":
                scales_np = cached_scales.pop(item["name"])
                assert list(scales_np.shape) == item["shape"]
                raw = scales_np.tobytes()
            else:
                raise ValueError(f"Unknown kind: {kind}")

            assert len(raw) == item["nbytes"], f"nbytes mismatch for {item['name']}"
            f.write(raw)
            next_pos = align_up(f.tell(), ALIGNMENT)
            if next_pos > f.tell():
                f.write(b"\x00" * (next_pos - f.tell()))

            if (idx + 1) % 60 == 0 or (idx + 1) == num_tensors:
                print(f"  [{idx + 1:3d}/{num_tensors}] wrote {item['name']}")

        assert f.tell() == total_file_size

    elapsed = time.perf_counter() - t0
    print(f"\n[OK] Packed W4A16 weights in {elapsed:.1f}s -> {output_path}")
    print(
        f"     Quantized {len(cos_sims)} linear matrices | "
        f"Weight CosSim: min={min(cos_sims):.6f}, mean={np.mean(cos_sims):.6f} | "
        f"RMSE: mean={np.mean(rmses):.6f}"
    )

    verify_packed_file(output_path, loader, group_size)


def verify_packed_file(bin_path: str, loader: ShardLoader, group_size: int) -> None:
    """Read back header, verify all 256B alignments, and spot-check W4 dequantization."""
    print("\n[VERIFY] Reading back binary header & spot-checking layer 0 q_proj...")
    file_size = os.path.getsize(bin_path)
    with open(bin_path, "rb") as f:
        hdr = HEADER_STRUCT.unpack(f.read(HEADER_SIZE))
        magic, ver, hdr_sz, align, num_tensors, tbl_off, data_off, total_sz = hdr[:8]
        assert magic == MAGIC, f"Bad magic: {magic}"
        assert ver == FORMAT_VERSION and hdr_sz == HEADER_SIZE and align == ALIGNMENT
        assert total_sz == file_size, f"Size mismatch: hdr={total_sz}, actual={file_size}"
        assert data_off % ALIGNMENT == 0

        entries = {}
        f.seek(tbl_off)
        for _ in range(num_tensors):
            e = ENTRY_STRUCT.unpack(f.read(ENTRY_SIZE))
            name = e[0].split(b"\x00", 1)[0].decode("ascii")
            dtype, ndim = e[1], e[2]
            shape = list(e[3:3 + ndim])
            orig_rows, orig_cols, gsize = e[7], e[8], e[9]
            offset, nbytes = e[11], e[12]
            assert offset % ALIGNMENT == 0, f"Unaligned tensor {name}: offset={offset}"
            assert offset + nbytes <= file_size
            entries[name] = (dtype, shape, orig_rows, orig_cols, gsize, offset, nbytes)

        # Spot-check layer 0 q_proj round-trip
        qw_info = entries["model.layers.0.self_attn.q_proj.qweight"]
        sc_info = entries["model.layers.0.self_attn.q_proj.scales"]
        f.seek(qw_info[5])
        qw = np.frombuffer(f.read(qw_info[6]), dtype=np.uint32).reshape(qw_info[1])
        f.seek(sc_info[5])
        sc = np.frombuffer(f.read(sc_info[6]), dtype=np.float16).reshape(sc_info[1])

    # Unpack nibbles on CPU and compare against original safetensors tensor
    N, K_pack = qw.shape
    K = K_pack * 8
    unpacked = np.empty((N, K_pack, 8), dtype=np.float32)
    for i in range(8):
        unpacked[:, :, i] = ((qw >> (4 * i)) & 0xF).astype(np.float32) - 8.0
    w_hat = unpacked.reshape(N, K // group_size, group_size) * sc.astype(np.float32)[:, :, None]
    w_hat = w_hat.reshape(N, K)

    w_ref = loader.get("model.layers.0.self_attn.q_proj.weight", "cpu").float().numpy()
    cos = float(np.sum(w_hat * w_ref) / (np.linalg.norm(w_hat) * np.linalg.norm(w_ref)))
    max_err = float(np.max(np.abs(w_hat - w_ref)))
    print(
        f"[VERIFY PASS] {num_tensors} entries all 256B-aligned | "
        f"layer0.q_proj round-trip CosSim={cos:.6f}, MaxAbsErr={max_err:.5f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model-dir",
        default=r"D:\vlm_engine\models\Qwen2.5-VL-3B-Instruct",
        help="Local Qwen2.5-VL-3B-Instruct directory",
    )
    ap.add_argument(
        "--output",
        default=r"D:\vlm_engine\artifacts\qwen2_5_vl_3b_llm_w4a16_g128.bin",
        help="Output W4A16 binary path",
    )
    ap.add_argument("--group-size", type=int, default=128)
    args = ap.parse_args()
    pack_llm_w4a16(args.model_dir, args.output, group_size=args.group_size)


if __name__ == "__main__":
    main()
