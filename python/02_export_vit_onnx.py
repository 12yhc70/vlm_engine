import math
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen2_5_VLForConditionalGeneration

MODEL_DIR = r"D:\vlm_engine\models\Qwen2.5-VL-3B-Instruct"
GOLDEN_DIR = Path(r"D:\vlm_engine\artifacts\golden")
OUT_DIR = Path(r"D:\vlm_engine\artifacts\vit_448")
OUT_ONNX = OUT_DIR / "vit_448.onnx"


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def compute_window_index(
    grid_thw: torch.Tensor,
    window_size: int = 112,
    spatial_merge_size: int = 2,
    patch_size: int = 14,
):
    spatial_merge_unit = spatial_merge_size * spatial_merge_size
    vit_merger_window_size = window_size // spatial_merge_size // patch_size

    window_index = []
    cu_window_seqlens = [0]
    window_index_id = 0

    for grid_t, grid_h, grid_w in grid_thw.tolist():
        llm_grid_h = grid_h // spatial_merge_size
        llm_grid_w = grid_w // spatial_merge_size
        index = torch.arange(grid_t * llm_grid_h * llm_grid_w).reshape(grid_t, llm_grid_h, llm_grid_w)

        pad_h = vit_merger_window_size - llm_grid_h % vit_merger_window_size
        pad_w = vit_merger_window_size - llm_grid_w % vit_merger_window_size
        num_windows_h = (llm_grid_h + pad_h) // vit_merger_window_size
        num_windows_w = (llm_grid_w + pad_w) // vit_merger_window_size

        index_padded = F.pad(index, (0, pad_w, 0, pad_h), "constant", -100)
        index_padded = index_padded.reshape(
            grid_t,
            num_windows_h,
            vit_merger_window_size,
            num_windows_w,
            vit_merger_window_size,
        )
        index_padded = index_padded.permute(0, 1, 3, 2, 4).reshape(
            grid_t,
            num_windows_h * num_windows_w,
            vit_merger_window_size,
            vit_merger_window_size,
        )
        seqlens = (index_padded != -100).sum(dim=(2, 3)).reshape(-1)
        index_padded = index_padded.reshape(-1)
        index_new = index_padded[index_padded != -100]

        window_index.append(index_new + window_index_id)
        cu_seqlens_tmp = seqlens.cumsum(0) * spatial_merge_unit + cu_window_seqlens[-1]
        cu_window_seqlens.extend(cu_seqlens_tmp.tolist())
        window_index_id += grid_t * llm_grid_h * llm_grid_w

    return torch.cat(window_index, dim=0), cu_window_seqlens


def compute_rot_pos_emb(
    grid_thw: torch.Tensor,
    spatial_merge_size: int = 2,
    head_dim: int = 80,
    theta: float = 10000.0,
) -> torch.Tensor:
    pos_ids = []
    for t, h, w in grid_thw.tolist():
        hpos_ids = torch.arange(h).unsqueeze(1).expand(-1, w)
        hpos_ids = (
            hpos_ids.reshape(
                h // spatial_merge_size,
                spatial_merge_size,
                w // spatial_merge_size,
                spatial_merge_size,
            )
            .permute(0, 2, 1, 3)
            .flatten()
        )
        wpos_ids = torch.arange(w).unsqueeze(0).expand(h, -1)
        wpos_ids = (
            wpos_ids.reshape(
                h // spatial_merge_size,
                spatial_merge_size,
                w // spatial_merge_size,
                spatial_merge_size,
            )
            .permute(0, 2, 1, 3)
            .flatten()
        )
        pos_ids.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))

    pos_ids = torch.cat(pos_ids, dim=0)
    max_grid_size = int(grid_thw[:, 1:].max().item())

    dim = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    seq = torch.arange(max_grid_size, dtype=torch.float32)
    rotary_pos_emb_full = torch.outer(seq, inv_freq)
    return rotary_pos_emb_full[pos_ids].flatten(1)


class ExportableQwen25ViT(nn.Module):
    def __init__(self, visual: nn.Module, grid_thw: torch.Tensor):
        super().__init__()
        self.patch_embed = visual.patch_embed
        self.blocks = visual.blocks
        self.merger = visual.merger

        cfg = visual.config
        self.spatial_merge_size = getattr(visual, "spatial_merge_size", getattr(cfg, "spatial_merge_size", 2))
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size
        self.patch_size = getattr(visual, "patch_size", getattr(cfg, "patch_size", 14))
        self.window_size = getattr(visual, "window_size", getattr(cfg, "window_size", 112))
        self.num_heads = getattr(cfg, "num_heads", 16)
        self.hidden_size = getattr(cfg, "hidden_size", 1280)
        self.head_dim = self.hidden_size // self.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.fullatt_block_indexes = set(
            getattr(visual, "fullatt_block_indexes", getattr(cfg, "fullatt_block_indexes", [7, 15, 23, 31]))
        )

        with torch.no_grad():
            seq_len = int(grid_thw[0, 0] * grid_thw[0, 1] * grid_thw[0, 2])
            self.seq_len = seq_len

            window_index, cu_window_seqlens = compute_window_index(
                grid_thw,
                window_size=self.window_size,
                spatial_merge_size=self.spatial_merge_size,
                patch_size=self.patch_size,
            )
            cu_window_seqlens = torch.unique_consecutive(torch.tensor(cu_window_seqlens, dtype=torch.int32))
            win_lens = (cu_window_seqlens[1:] - cu_window_seqlens[:-1]).tolist()
            assert len(set(win_lens)) == 1, f"期望等长窗口，实际窗口长度分布: {win_lens}"
            self.win_len = int(win_lens[0])
            self.num_windows = seq_len // self.win_len

            patch_window_index = (
                window_index.unsqueeze(1) * self.spatial_merge_unit
                + torch.arange(self.spatial_merge_unit).unsqueeze(0)
            ).reshape(-1).long()
            reverse_indices = torch.argsort(window_index).long()

            rot = compute_rot_pos_emb(
                grid_thw,
                spatial_merge_size=self.spatial_merge_size,
                head_dim=self.head_dim,
            )
            rot = rot.reshape(seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1)
            rot = rot[window_index, :, :].reshape(seq_len, -1)
            emb = torch.cat((rot, rot), dim=-1)
            cos = emb.cos().unsqueeze(1).float()
            sin = emb.sin().unsqueeze(1).float()

            self.register_buffer("patch_window_index", patch_window_index)
            self.register_buffer("reverse_indices", reverse_indices)
            self.register_buffer("cos", cos)
            self.register_buffer("sin", sin)

    def _run_block(self, x: torch.Tensor, blk: nn.Module, is_full_attn: bool) -> torch.Tensor:
        residual = x
        h = blk.norm1(x)

        qkv = blk.attn.qkv(h).reshape(self.seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        q = (q * self.cos) + (rotate_half(q) * self.sin)
        k = (k * self.cos) + (rotate_half(k) * self.sin)

        if is_full_attn:
            qf = q.transpose(0, 1).unsqueeze(0)
            kf = k.transpose(0, 1).unsqueeze(0)
            vf = v.transpose(0, 1).unsqueeze(0)
            attn_weights = F.softmax(torch.matmul(qf, kf.transpose(-2, -1)) * self.scale, dim=-1)
            out = torch.matmul(attn_weights, vf).squeeze(0).transpose(0, 1)
        else:
            qw = q.reshape(self.num_windows, self.win_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            kw = k.reshape(self.num_windows, self.win_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            vw = v.reshape(self.num_windows, self.win_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            attn_weights = F.softmax(torch.matmul(qw, kw.transpose(-2, -1)) * self.scale, dim=-1)
            out = torch.matmul(attn_weights, vw).permute(0, 2, 1, 3).reshape(self.seq_len, self.num_heads, self.head_dim)

        x = residual + blk.attn.proj(out.reshape(self.seq_len, self.hidden_size))
        x = x + blk.mlp(blk.norm2(x))
        return x

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(pixel_values)
        x = x.index_select(0, self.patch_window_index)
        for idx, blk in enumerate(self.blocks):
            x = self._run_block(x, blk, is_full_attn=(idx in self.fullatt_block_indexes))
        x = self.merger(x)
        x = x.index_select(0, self.reverse_indices)
        return x


def calc_metrics(pred: np.ndarray, ref: np.ndarray):
    pred_f = pred.astype(np.float64).reshape(-1)
    ref_f = ref.astype(np.float64).reshape(-1)
    cos_sim = float(np.dot(pred_f, ref_f) / (np.linalg.norm(pred_f) * np.linalg.norm(ref_f) + 1e-12))
    max_err = float(np.max(np.abs(pred_f - ref_f)))
    mean_err = float(np.mean(np.abs(pred_f - ref_f)))
    return cos_sim, max_err, mean_err


def main():
    pixel_values_np = np.fromfile(GOLDEN_DIR / "vit_pixel_values.bin", dtype=np.float32).reshape(1024, 1176)
    grid_thw_np = np.fromfile(GOLDEN_DIR / "video_grid_thw.bin", dtype=np.int64).reshape(1, 3)
    ref_embeds_np = np.fromfile(GOLDEN_DIR / "vit_embeds_ref.bin", dtype=np.float32).reshape(256, 2048)
    print(f"[1/4] 读取黄金数据完成: grid_thw={grid_thw_np.tolist()}")

    print("[2/4] 加载视觉模块并构建静态导出包装器 (FP32)...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.float32,
        device_map="cpu",
        attn_implementation="eager",
        use_kernels=False,
        local_files_only=True,
    ).eval()

    visual = getattr(model, "visual", None) or model.model.visual
    wrapper = ExportableQwen25ViT(visual, torch.from_numpy(grid_thw_np)).eval().cuda()
    del model

    dummy_input = torch.from_numpy(pixel_values_np).cuda()
    with torch.no_grad():
        pt_out = wrapper(dummy_input).cpu().numpy()

    cos_pt, max_pt, mean_pt = calc_metrics(pt_out, ref_embeds_np)
    print(f"      PyTorch 包装器 vs 黄金真值 -> CosSim={cos_pt:.6f}, MaxAbsErr={max_pt:.5f}, MAE={mean_pt:.6f}")
    assert cos_pt > 0.999, "PyTorch 包装器与黄金基准误差过大，终止导出！"

    print(f"[3/4] 导出静态 ONNX 到 {OUT_ONNX} (opset 17)...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_input,),
            str(OUT_ONNX),
            input_names=["pixel_values"],
            output_names=["vit_embeds"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    onnx_model = onnx.load(str(OUT_ONNX), load_external_data=False)
    total_mb = sum(p.stat().st_size for p in OUT_DIR.iterdir() if p.is_file()) / (1024 * 1024)
    print(f"      ONNX 导出完成，目录总大小: {total_mb:.1f} MB, 图节点数: {len(onnx_model.graph.node)}")

    print("[4/4] 使用 ONNX Runtime 验证导出精度...")
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(OUT_ONNX), providers=providers)
    ort_out = sess.run(["vit_embeds"], {"pixel_values": pixel_values_np})[0]

    cos_ort, max_ort, mean_ort = calc_metrics(ort_out, ref_embeds_np)
    cos_self, max_self, _ = calc_metrics(ort_out, pt_out)
    print(f"      ONNX Runtime vs 黄金真值(FP16) -> CosSim={cos_ort:.6f}, MaxAbsErr={max_ort:.5f}, MAE={mean_ort:.6f}")
    print(f"      ONNX Runtime vs 包装器(FP32)   -> CosSim={cos_self:.6f}, MaxAbsErr={max_self:.6f}")


if __name__ == "__main__":
    main()
