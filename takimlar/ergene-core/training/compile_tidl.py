#!/usr/bin/env python3
"""YOLOX-s-lite ONNX modelini uint8 giris + 16-bit karma hassasiyetle TI AM67A TIDL'a derler.

Gereksinimler (x86_64 derleme ortami):
- TI edgeai-tidl-tools 11_00_06_00 (TIDL_TOOLS_PATH tanimli)
- onnx, onnxruntime (TI TIDL derleme destekli), numpy, opencv-python
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort

# Ilk konvolusyon ve 9 tespit basi cikis katmani (conv_cls/conv_reg/conv_obj) icin 16-bit karma hassasiyet listesi
MIXED_PRECISION_16BIT_LAYERS = [
    "1",
    "165",
    "166",
    "164",
    "179",
    "180",
    "178",
    "192",
    "193",
    "191",
]


def wrap_onnx_uint8_input(src_onnx: Path, dst_onnx: Path) -> None:
    """FP32 girisli ONNX grafisinin basina uint8 -> float32 Cast dugumu ekler."""
    model = onnx.load(str(src_onnx))
    graph = model.graph
    orig_input = graph.input[0]
    if orig_input.type.tensor_type.elem_type == TensorProto.UINT8:
        shutil.copy2(src_onnx, dst_onnx)
        return

    orig_name = orig_input.name
    cast_out = f"{orig_name}_f32"
    orig_input.type.tensor_type.elem_type = TensorProto.UINT8

    for node in graph.node:
        for idx, inp in enumerate(node.input):
            if inp == orig_name:
                node.input[idx] = cast_out

    cast_node = helper.make_node(
        "Cast",
        inputs=[orig_name],
        outputs=[cast_out],
        to=TensorProto.FLOAT,
        name="InputCast_uint8_to_f32",
    )
    graph.node.insert(0, cast_node)
    onnx.checker.check_model(model)
    onnx.save(model, str(dst_onnx))


def preprocess_calibration_image(img_path: Path, size: int = 416) -> np.ndarray:
    img = cv2.imread(str(img_path))
    if img is None:
        raise RuntimeError(f"Kalibrasyon goruntusu okunamadi: {img_path}")
    h, w = img.shape[:2]
    scale = min(size / float(h), size / float(w))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(np.transpose(canvas, (2, 0, 1))[None])


def main() -> None:
    parser = argparse.ArgumentParser(description="TI AM67A (J722S) TIDL INT8 + 16-bit derleme betigi.")
    parser.add_argument("--src-onnx", type=Path, required=True, help="edgeai-mmdetection cikti ONNX modeli")
    parser.add_argument("--out-onnx", type=Path, required=True, help="uint8 girisli nihai model.onnx yolu")
    parser.add_argument("--prototxt", type=Path, required=True, help="TIDL Meta-Arch 6 model.prototxt yolu")
    parser.add_argument("--calib-dir", type=Path, required=True, help="64 katmanli kalibrasyon goruntuleri klasoru")
    parser.add_argument("--artifacts-dir", type=Path, required=True, help="TIDL artifact cikti klasoru")
    parser.add_argument("--calib-frames", type=int, default=64)
    parser.add_argument("--calib-iterations", type=int, default=25)
    args = parser.parse_args()

    tidl_tools = os.environ.get("TIDL_TOOLS_PATH")
    if not tidl_tools:
        raise RuntimeError("TIDL_TOOLS_PATH ortam degiskeni tanimli olmalidir (edgeai-tidl-tools 11_00_06_00).")

    args.out_onnx.parent.mkdir(parents=True, exist_ok=True)
    wrap_onnx_uint8_input(args.src_onnx, args.out_onnx)

    if args.artifacts_dir.exists():
        shutil.rmtree(args.artifacts_dir)
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)

    calib_imgs = sorted(
        list(args.calib_dir.glob("*.jpg"))
        + list(args.calib_dir.glob("*.jpeg"))
        + list(args.calib_dir.glob("*.png"))
    )[: args.calib_frames]
    if not calib_imgs:
        raise RuntimeError(f"Kalibrasyon goruntusu bulunamadi: {args.calib_dir}")

    compile_options = {
        "tidl_tools_path": tidl_tools,
        "artifacts_folder": str(args.artifacts_dir),
        "tensor_bits": 8,
        "accuracy_level": 1,
        "advanced_options:calibration_frames": len(calib_imgs),
        "advanced_options:calibration_iterations": args.calib_iterations,
        "advanced_options:quantization_scale_type": 4,
        "advanced_options:output_feature_16bit_names_list": ",".join(MIXED_PRECISION_16BIT_LAYERS),
        "advanced_options:c7x_firmware_version": "11_00_00_00",
        "object_detection:meta_layers_names_list": str(args.prototxt),
        "object_detection:meta_arch_type": 6,
        "platform": "J7",
        "version": "11.1",
        "debug_level": 0,
    }

    sess_options = ort.SessionOptions()
    sess = ort.InferenceSession(
        str(args.out_onnx),
        providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[compile_options, {}],
        sess_options=sess_options,
    )
    input_name = sess.get_inputs()[0].name
    for idx, img_p in enumerate(calib_imgs, 1):
        tensor = preprocess_calibration_image(img_p, size=416)
        sess.run(None, {input_name: tensor})
        if idx % 16 == 0 or idx == len(calib_imgs):
            print(f"Kalibrasyon ilerleme: {idx}/{len(calib_imgs)}")

    print(f"TIDL derlemesi tamamlandi: {args.artifacts_dir}")


if __name__ == "__main__":
    main()
