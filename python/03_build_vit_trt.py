"""
Build TensorRT FP16 engine for Qwen2.5-VL ViT with FP32 precision forced on
RMSNorm (/norm*, /merger/ln_q/*) and Softmax/Reduce layers to prevent FP16
overflow (max 65504) while keeping GEMM/Attention/MLP in fast FP16.

Usage (PowerShell):
    $env:PATH = "D:\\TRT\\TensorRT-10.13.3.9\\lib;D:\\TRT\\CUDA\\bin;$env:PATH"
    D:\\TRT\\Python\\Scripts\\python.exe D:\\vlm_engine\\python\\03_build_vit_trt.py
"""

import argparse
import os
import time
import tensorrt as trt


SKIP_LAYER_TYPES = {
    trt.LayerType.CONSTANT,
    trt.LayerType.SHAPE,
    trt.LayerType.SHUFFLE,
    trt.LayerType.SLICE,
    trt.LayerType.GATHER,
    trt.LayerType.CONCATENATION,
    trt.LayerType.CAST,
}


def should_force_fp32(layer: trt.ILayer) -> bool:
    if layer.type in SKIP_LAYER_TYPES:
        return False

    name = layer.name or ""
    # All RMSNorm subgraphs (/norm1_*, /norm2_*, /merger/ln_q/*), Softmax, Pow/Sqrt/Div
    if any(
        k in name
        for k in ("/norm", "/merger/ln_q/", "Softmax", "/Pow", "/Sqrt", "/Div")
    ):
        return True

    # Safety net by layer type
    if layer.type in (
        trt.LayerType.REDUCE,
        trt.LayerType.SOFTMAX,
        trt.LayerType.NORMALIZATION,
    ):
        return True

    return False


def build_engine(onnx_path: str, engine_path: str, verbose: bool = False) -> None:
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)

    print(f"[INFO] Parsing ONNX: {onnx_path}")
    # parse_from_file is required so external weight files in the same directory are resolved
    if not parser.parse_from_file(onnx_path):
        for i in range(parser.num_errors):
            print(f"[ERROR] ONNX parse error {i}: {parser.get_error(i)}")
        raise RuntimeError("Failed to parse ONNX model")

    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)

    forced_count = 0
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if not should_force_fp32(layer):
            continue

        # Only force FP32 on layers with floating-point outputs
        has_float_out = any(
            layer.get_output(j).dtype in (trt.float32, trt.float16, trt.bfloat16)
            for j in range(layer.num_outputs)
        )
        if not has_float_out:
            continue

        layer.precision = trt.float32
        for j in range(layer.num_outputs):
            if layer.get_output(j).dtype in (trt.float32, trt.float16, trt.bfloat16):
                layer.set_output_type(j, trt.float32)
        forced_count += 1

    print(
        f"[INFO] Network layers: {network.num_layers}, "
        f"forced FP32 (RMSNorm/Reduce/Softmax): {forced_count}"
    )

    # Keep network I/O in FP32 to match C++ verify_vit_trt.exe
    for i in range(network.num_inputs):
        network.get_input(i).dtype = trt.float32
    for i in range(network.num_outputs):
        network.get_output(i).dtype = trt.float32

    print("[INFO] Building TensorRT engine (FP16 + FP32 RMSNorm)...")
    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("Failed to build TensorRT engine")
    elapsed = time.perf_counter() - t0

    os.makedirs(os.path.dirname(os.path.abspath(engine_path)), exist_ok=True)
    with open(engine_path, "wb") as f:
        f.write(serialized)

    size_mb = os.path.getsize(engine_path) / (1024 * 1024)
    print(f"[OK] Saved engine to {engine_path} ({size_mb:.1f} MB) in {elapsed:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--onnx",
        default=r"D:\vlm_engine\artifacts\vit_448\vit_448.onnx",
        help="Input ONNX path",
    )
    ap.add_argument(
        "--engine",
        default=r"D:\vlm_engine\artifacts\vit_448_fp16_safe.engine",
        help="Output TensorRT engine path",
    )
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    build_engine(args.onnx, args.engine, verbose=args.verbose)


if __name__ == "__main__":
    main()
