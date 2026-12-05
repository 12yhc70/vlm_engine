"""
任意真实图片端到端推理 Demo：
将任意本地 .jpg/.png 图片缩放到 448x448 并按 Qwen2.5-VL 规则预处理为 patch 二进制，
调用纯 C++17 + TensorRT 10 + CUDA 的 vlm_infer.exe 完成推理，并自动解码输出文字。

用法（PowerShell）：
    D:\\Anaconda3\\envs\\deep-learning\\python.exe D:\\vlm_engine\\python\\06_run_image_demo.py --image path\\to\\photo.jpg
"""

import argparse
import os
import re
import subprocess
import tempfile
import numpy as np
from PIL import Image
from transformers import AutoProcessor

MODEL_DIR = r"D:\vlm_engine\models\Qwen2.5-VL-3B-Instruct"
VLM_EXE = r"D:\vlm_engine\build\vlm_infer.exe"
VIT_ENGINE = r"D:\vlm_engine\artifacts\vit_448_fp16_safe.engine"
LLM_WEIGHTS = r"D:\vlm_engine\artifacts\qwen2_5_vl_3b_llm_w4a16_g128.bin"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="输入图片路径 (.jpg/.png)")
    ap.add_argument("--prompt", default="请用中文简要描述这张图片的内容。", help="自定义中英文提问")
    ap.add_argument("--max-tokens", type=int, default=128)
    args = ap.parse_args()

    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    suffix_text = f"<|vision_end|>{args.prompt}<|im_end|>\n<|im_start|>assistant\n"
    suffix_ids = processor.tokenizer.encode(suffix_text, add_special_tokens=False)
    suffix_csv = ",".join(str(x) for x in suffix_ids)

    img = Image.open(args.image).convert("RGB").resize((448, 448), Image.BICUBIC)
    inputs = processor.image_processor(images=img, return_tensors="np")
    pixel_values = np.ascontiguousarray(inputs["pixel_values"], dtype=np.float32)
    assert pixel_values.shape == (1024, 1176), f"Unexpected patch shape: {pixel_values.shape}"

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        pixel_values.tofile(tmp_path)
        env = os.environ.copy()
        env["PATH"] = r"D:\TRT\TensorRT-10.13.3.9\lib;D:\TRT\CUDA\bin;" + env.get("PATH", "")

        proc = subprocess.run(
            [VLM_EXE, VIT_ENGINE, LLM_WEIGHTS, tmp_path, str(args.max_tokens), suffix_csv],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        print(proc.stdout)

        # 提取 Mode B（CUDA Graph）生成的 token IDs 并解码
        matches = re.findall(r"Generated token IDs:\s*\[([^\]]+)\]", proc.stdout)
        if matches:
            ids = [int(x.strip()) for x in matches[-1].split(",") if x.strip()]
            text = processor.tokenizer.decode(ids, skip_special_tokens=True)
            print("=== Decoded Response ===")
            print(text)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    main()
