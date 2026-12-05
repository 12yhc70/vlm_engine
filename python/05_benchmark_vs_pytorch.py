"""
同硬件（RTX 4060）横向对比基准：
使用原生 PyTorch FP16 运行 Qwen2.5-VL-3B-Instruct，加载与 vlm_infer.exe 完全一致的
448x448 测试图与 Prompt，实测显存占用、TTFT、Decode tokens/s 与输出文本。
"""

import json
import os
import time
import numpy as np
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

MODEL_DIR = r"D:\vlm_engine\models\Qwen2.5-VL-3B-Instruct"
PIXEL_BIN = r"D:\vlm_engine\artifacts\golden\vit_pixel_values.bin"


def main() -> None:
    assert torch.cuda.is_available(), "需要 CUDA GPU"
    device = "cuda"

    torch.cuda.reset_peak_memory_stats()
    free0, total_mem = torch.cuda.mem_get_info()

    print("[INFO] Loading Qwen2.5-VL-3B-Instruct (PyTorch FP16)...")
    t_load0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        dtype=torch.float16,
        device_map="cuda",
        use_kernels=False,
    )
    model.eval()
    torch.cuda.synchronize()
    print(f"[INFO] Loaded in {time.perf_counter() - t_load0:.2f}s")

    # 读取与 C++ vlm_infer.exe 完全相同的 [1024, 1176] 图像 patch 输入
    pixel_values = torch.from_numpy(
        np.fromfile(PIXEL_BIN, dtype=np.float32).reshape(1024, 1176).copy()
    ).to(device=device, dtype=torch.float16)
    image_grid_thw = torch.tensor([[1, 32, 32]], dtype=torch.long, device=device)

    # 构造与 C++ vlm_infer.exe 完全相同的 271 token 输入序列
    prefix_ids = [151644, 872, 198, 151652]
    image_ids = [151655] * 256
    suffix_ids = [151653, 74785, 419, 2168, 26753, 13, 151645, 198, 151644, 77091, 198]
    input_ids = torch.tensor([prefix_ids + image_ids + suffix_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    eos_id = 151645  # <|im_end|>

    @torch.inference_mode()
    def run_once():
        # 1. Prefill（含 ViT + 271 token LLM Prefill → 预测首 token）
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            use_cache=True,
        )
        next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
        past_kv = out.past_key_values
        torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        # 2. 自回归 Decode
        generated = [next_tok]
        cur_mask = attention_mask
        t1 = time.perf_counter()
        for _ in range(1, 64):
            if next_tok == eos_id:
                break
            step_ids = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            cur_mask = torch.cat(
                [cur_mask, torch.ones((1, 1), dtype=torch.long, device=device)], dim=1
            )
            out = model(
                input_ids=step_ids,
                attention_mask=cur_mask,
                past_key_values=past_kv,
                use_cache=True,
            )
            next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
            past_kv = out.past_key_values
            generated.append(next_tok)
        torch.cuda.synchronize()
        decode_ms = (time.perf_counter() - t1) * 1000.0
        return ttft_ms, decode_ms, generated

    # 1 次预热 + 1 次正式计时
    run_once()
    ttft_ms, decode_ms, generated = run_once()

    free1, _ = torch.cuda.mem_get_info()
    total_used_gib = (total_mem - free1) / (1024**3)
    peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024**3)
    dec_steps = len(generated) - 1
    tps = dec_steps / (decode_ms / 1000.0) if dec_steps > 0 else 0.0
    text = processor.tokenizer.decode(generated)

    print("\n=== PyTorch FP16 Baseline (RTX 4060, Same Image & Prompt) ===")
    print(f"[VRAM] Total Used (System+PyTorch) : {total_used_gib:.2f} / {total_mem / (1024**3):.2f} GiB")
    print(f"[VRAM] PyTorch Peak Allocated      : {peak_alloc_gib:.2f} GiB")
    print(f"Total TTFT (ViT + 271 Prefill)     : {ttft_ms:.2f} ms")
    print(f"LLM Decode ({dec_steps} tokens)            : {decode_ms:.2f} ms ({tps:.2f} tokens/s, {decode_ms / max(dec_steps, 1):.2f} ms/token)")
    print(f"Generated token IDs                : {generated}")
    print(f"Decoded Text                       : {text!r}")


if __name__ == "__main__":
    main()
