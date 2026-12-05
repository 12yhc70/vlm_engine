import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

MODEL_DIR = r"D:\vlm_engine\models\Qwen2.5-VL-3B-Instruct"
OUT_DIR = Path(r"D:\vlm_engine\artifacts\golden")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_or_load_test_frames(video_or_img_path: str | None = None, size: int = 448):
    """返回 2 张固定 448x448 的 RGB PIL 图像；未指定路径时生成带明确几何/文字特征的合成测试帧。"""
    if video_or_img_path and Path(video_or_img_path).exists():
        img = Image.open(video_or_img_path).convert("RGB").resize((size, size), Image.BICUBIC)
        return [img, img.copy()]

    frames = []
    for idx in range(2):
        img = Image.new("RGB", (size, size), (30, 40, 60))
        draw = ImageDraw.Draw(img)
        # 帧间平移一个红色方块，便于后续测试跨帧运动与 Token 剪枝
        x0 = 80 + idx * 40
        draw.rectangle([x0, 120, x0 + 120, 240], fill=(220, 50, 50), outline=(255, 255, 255), width=3)
        draw.ellipse([260, 260, 380, 380], fill=(50, 200, 100))
        frames.append(img)
    return frames


def get_visual_and_layer0(model):
    """兼容不同版本 transformers 的属性层级。"""
    visual = getattr(model, "visual", None) or getattr(model.model, "visual", None)
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        layer0 = model.model.language_model.layers[0]
    elif hasattr(model, "model") and hasattr(model.model, "layers"):
        layer0 = model.model.layers[0]
    else:
        raise RuntimeError("无法定位 LLM layers[0]，请打印 model 结构核对。")
    return visual, layer0


def save_bin(tensor: torch.Tensor, path: Path, dtype=np.float32):
    arr = tensor.detach().cpu().numpy().astype(dtype)
    arr.tofile(path)
    return list(arr.shape), str(arr.dtype)


def main():
    print(f"[1/4] 加载模型: {MODEL_DIR}")
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.float16,
        device_map="cuda",
        attn_implementation="eager",
        use_kernels=False,
        local_files_only=True,
    ).eval()

    # 如果你有现成街景图，可把路径传入 make_or_load_test_frames(r"D:\test.jpg")
    frames = make_or_load_test_frames(None, size=448)
    frames[0].save(OUT_DIR / "frame_0.png")
    frames[1].save(OUT_DIR / "frame_1.png")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": frames},
                {"type": "text", "text": "Describe the shapes, colors, and motion in these frames briefly."},
            ],
        }
    ]
    text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text_prompt],
        videos=[frames],
        padding=True,
        return_tensors="pt",
    ).to("cuda")

    # 挂载 Hook 截取黄金中间张量
    captured = {}
    visual_mod, layer0_mod = get_visual_and_layer0(model)

    # 挂载 Hook 截取黄金中间张量
    captured = {}
    visual_mod, layer0_mod = get_visual_and_layer0(model)

    def extract_vit_embeds(out):
        if isinstance(out, torch.Tensor):
            return out
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output
        if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
            return out.last_hidden_state
        if isinstance(out, (tuple, list)):
            return out[0]
        raise TypeError(f"无法提取视觉输出张量，当前类型: {type(out)}")

    h1 = visual_mod.register_forward_hook(
        lambda m, inp, out: captured.__setitem__("vit_embeds", extract_vit_embeds(out))
    )
    h2 = layer0_mod.register_forward_hook(
        lambda m, inp, out: captured.__setitem__("layer0_out", out[0] if isinstance(out, tuple) else out)
    )

    print("[2/4] 执行一次 Prefill 前向并抓取中间真值...")
    with torch.no_grad():
        outputs = model(**inputs, use_cache=False)

    h1.remove()
    h2.remove()

    # 兼容视频输入键名 pixel_values_videos / video_grid_thw
    pixel_values = inputs["pixel_values_videos"]
    grid_thw = inputs["video_grid_thw"]
    first_logits = outputs.logits[0, -1, :]  # [vocab_size]

    meta = {}
    meta["vit_pixel_values"] = save_bin(pixel_values, OUT_DIR / "vit_pixel_values.bin", np.float32)
    meta["video_grid_thw"] = save_bin(grid_thw, OUT_DIR / "video_grid_thw.bin", np.int64)
    meta["vit_embeds_ref"] = save_bin(captured["vit_embeds"], OUT_DIR / "vit_embeds_ref.bin", np.float32)
    meta["llm_input_ids"] = save_bin(inputs["input_ids"][0], OUT_DIR / "llm_input_ids.bin", np.int32)
    meta["llm_layer0_out_ref"] = save_bin(captured["layer0_out"][0], OUT_DIR / "llm_layer0_out_ref.bin", np.float32)
    meta["llm_first_logits_ref"] = save_bin(first_logits, OUT_DIR / "llm_first_logits_ref.bin", np.float32)

    print("[3/4] 执行贪心解码验证基线语义输出...")
    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    gen_trimmed = gen_ids[0, inputs["input_ids"].shape[1]:]
    reply = processor.decode(gen_trimmed, skip_special_tokens=True)
    meta["greedy_token_ids"] = gen_trimmed.cpu().tolist()
    meta["greedy_reply"] = reply

    with open(OUT_DIR / "golden_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("[4/4] 黄金基准落盘完成！关键张量维度：")
    for k in ["vit_pixel_values", "video_grid_thw", "vit_embeds_ref", "llm_input_ids", "llm_layer0_out_ref", "llm_first_logits_ref"]:
        print(f"  - {k:22s}: shape={meta[k][0]}, dtype={meta[k][1]}")
    print(f"  - 贪心生成首 Token ID : {meta['greedy_token_ids'][0]}")
    print(f"  - 模型回答            : {reply}")


if __name__ == "__main__":
    main()