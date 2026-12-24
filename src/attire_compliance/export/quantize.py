"""Konversi FP16 (keep_io_types=True) & kuantisasi Static QDQ INT8 untuk EfficientNetV2-S."""

from __future__ import annotations

import random
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnxconverter_common import float16 as occ_float16
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

from attire_compliance.classification.model import letterbox_rgb

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def preprocess_classifier_web_input(img: Image.Image, imgsz: int = 224) -> np.ndarray:
    """Letterbox RGB -> float32 `[0, 1]` bentuk `[1, 3, H, W]` (norm tertanam di ONNX)."""
    lb = letterbox_rgb(img, size=imgsz, fill_color=(114, 114, 114))
    arr = np.asarray(lb, dtype=np.float32) / 255.0  # HWC
    chw = np.transpose(arr, (2, 0, 1))  # CHW
    return np.ascontiguousarray(chw[None, :, :, :], dtype=np.float32)


def _find_sensitive_classifier_nodes(
    model: onnx.ModelProto,
    *,
    exclude_head_linear: bool = True,
) -> list[str]:
    """Identifikasi node sensitif normalisasi input (`Sub`/`Div`) & ekor (`Softmax` + head linear).

    Mengecualikan node-node ini menjaga kestabilan kalibrasi probabilitas dan mencegah
    penurunan parity ROC-AUC/prob_sesuai pada model INT8 Static QDQ.
    """
    excluded: list[str] = []
    seen: set[str] = set()

    def _add(name: str) -> None:
        if name and name not in seen:
            seen.add(name)
            excluded.append(name)

    graph = model.graph
    input_names = {inp.name for inp in graph.input}
    producer_by_tensor: dict[str, onnx.NodeProto] = {}
    for node in graph.node:
        for out_name in node.output:
            producer_by_tensor[out_name] = node

    # 1. Node normalisasi awal yang langsung terhubung dari input graf (Sub -> Div)
    norm_frontier = set(input_names)
    for _ in range(3):
        next_frontier: set[str] = set()
        for node in graph.node:
            if node.op_type in ("Sub", "Div", "Mul", "Add") and any(
                inp in norm_frontier for inp in node.input
            ):
                _add(node.name)
                next_frontier.update(node.output)
        if not next_frontier:
            break
        norm_frontier = next_frontier

    # 2. Node Softmax dan (opsional) layer linear/Gemm/MatMul tepat sebelum Softmax
    for node in graph.node:
        if node.op_type == "Softmax":
            _add(node.name)
            if exclude_head_linear:
                for inp in node.input:
                    prev = producer_by_tensor.get(inp)
                    if prev is not None and prev.op_type in ("Gemm", "MatMul", "Add"):
                        _add(prev.name)
                        # Jika pola MatMul -> Add -> Softmax, kecualikan MatMul induknya juga
                        if prev.op_type == "Add":
                            for pinp in prev.input:
                                pprev = producer_by_tensor.get(pinp)
                                if pprev is not None and pprev.op_type in ("MatMul", "Gemm"):
                                    _add(pprev.name)

    return excluded


def convert_classifier_to_fp16(
    fp32_onnx: Path,
    fp16_onnx: Path,
) -> dict[str, Any]:
    """Konversi EfficientNetV2-S ONNX ke FP16 dengan `keep_io_types=True` (I/O tetap float32)."""
    model = onnx.load(str(fp32_onnx))
    fp16_model = occ_float16.convert_float_to_float16(
        model,
        keep_io_types=True,
    )
    fp16_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(fp16_model, str(fp16_onnx))
    onnx.checker.check_model(str(fp16_onnx))

    # Pastikan keras I/O tetap FLOAT32 (sesuai persyaratan JS Float32Array)
    checked = onnx.load(str(fp16_onnx))
    for vi in list(checked.graph.input) + list(checked.graph.output):
        if vi.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
            raise RuntimeError(
                f"I/O {vi.name} pada {fp16_onnx.name} bukan float32! "
                f"(elem_type={vi.type.tensor_type.elem_type})"
            )

    # Smoke test bebas NaN
    sess = ort.InferenceSession(str(fp16_onnx), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    in_shape = sess.get_inputs()[0].shape
    dummy = np.full(tuple(int(d) for d in in_shape), 0.5, dtype=np.float32)
    out = sess.run(None, {in_name: dummy})[0]
    if not np.isfinite(out).all():
        raise RuntimeError(f"Output smoke test FP16 {fp16_onnx.name} mengandung NaN/Inf!")

    return {
        "keep_io_types": True,
        "op_block_list": "default",
    }


class _ClassifierCalibrationReader(CalibrationDataReader):
    """DataReader kalibrasi INT8 Static QDQ menggunakan crop seimbang dari train/val."""

    def __init__(self, image_paths: list[Path], input_name: str, imgsz: int = 224) -> None:
        self._paths = image_paths
        self._input_name = input_name
        self._imgsz = imgsz
        self._iter = iter(self._paths)

    def get_next(self) -> dict[str, np.ndarray] | None:
        path = next(self._iter, None)
        if path is None:
            return None
        with Image.open(path) as img:
            tensor = preprocess_classifier_web_input(img, imgsz=self._imgsz)
        return {self._input_name: tensor}

    def rewind(self) -> None:
        self._iter = iter(self._paths)


def _collect_calibration_images(
    calibration_dir: Path,
    *,
    max_samples: int = 200,
    seed: int = 42,
) -> list[Path]:
    """Kumpulkan sampel kalibrasi seimbang dari split `train` & `val` (tidak pernah `test`)."""
    rng = random.Random(seed)
    by_class: dict[str, list[Path]] = {"sesuai": [], "tidak_sesuai": []}

    for split_name in ("train", "val"):
        split_dir = calibration_dir / split_name
        if not split_dir.is_dir():
            continue
        for cls_name in by_class:
            cls_dir = split_dir / cls_name
            if not cls_dir.is_dir():
                continue
            imgs = sorted(
                p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
            by_class[cls_name].extend(imgs)

    if not any(by_class.values()):
        raise FileNotFoundError(
            "Tidak menemukan gambar kalibrasi di "
            f"{calibration_dir}/(train|val)/(sesuai|tidak_sesuai)"
        )

    for paths in by_class.values():
        rng.shuffle(paths)

    half = max(1, max_samples // 2)
    selected: list[Path] = []
    # Utamakan komposisi seimbang 50/50 antara sesuai & tidak_sesuai
    selected.extend(by_class["sesuai"][:half])
    selected.extend(by_class["tidak_sesuai"][: max_samples - len(selected)])
    if len(selected) < max_samples:
        leftovers = by_class["sesuai"][half:] + by_class["tidak_sesuai"][max_samples - half :]
        selected.extend(leftovers[: max_samples - len(selected)])
    rng.shuffle(selected)
    return selected


def quantize_classifier_int8_qdq(
    fp32_onnx: Path,
    int8_onnx: Path,
    *,
    calibration_dir: Path,
    imgsz: int = 224,
    max_samples: int = 200,
    seed: int = 42,
    exclude_head_linear: bool = True,
) -> dict[str, Any]:
    """Kuantisasi EfficientNetV2-S ke INT8 Static QDQ dengan proteksi norm/Softmax."""
    cal_images = _collect_calibration_images(calibration_dir, max_samples=max_samples, seed=seed)

    int8_onnx.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="attire_int8_prep_") as tmp_dir:
        preproc_path = Path(tmp_dir) / "preprocessed.onnx"
        quant_pre_process(
            input_model=str(fp32_onnx),
            output_model_path=str(preproc_path),
            skip_symbolic_shape=False,
        )

        prep_model = onnx.load(str(preproc_path))
        input_name = prep_model.graph.input[0].name
        excluded_nodes = _find_sensitive_classifier_nodes(
            prep_model, exclude_head_linear=exclude_head_linear
        )

        reader = _ClassifierCalibrationReader(cal_images, input_name=input_name, imgsz=imgsz)
        quantize_static(
            model_input=str(preproc_path),
            model_output=str(int8_onnx),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            nodes_to_exclude=excluded_nodes,
            calibrate_method=CalibrationMethod.MinMax,
            extra_options={
                "ActivationSymmetric": False,
                "WeightSymmetric": True,
                "CalibMovingAverage": True,
                "CalibMovingAverageConstant": 0.05,
            },
        )

    onnx.checker.check_model(str(int8_onnx))

    # Smoke test bebas NaN & verifikasi I/O tetap float32
    checked = onnx.load(str(int8_onnx))
    for vi in list(checked.graph.input) + list(checked.graph.output):
        if vi.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
            raise RuntimeError(f"I/O {vi.name} pada {int8_onnx.name} bukan float32!")

    sess = ort.InferenceSession(str(int8_onnx), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    dummy = np.full((1, 3, imgsz, imgsz), 0.5, dtype=np.float32)
    out = sess.run(None, {in_name: dummy})[0]
    if not np.isfinite(out).all():
        raise RuntimeError(f"Output smoke test INT8 {int8_onnx.name} mengandung NaN/Inf!")

    return {
        "format": "QDQ",
        "activation_type": "QUInt8",
        "weight_type": "QInt8",
        "per_channel": True,
        "calibration_method": "MinMax(CalibMovingAverage=0.05)",
        "calibration_splits": ["train", "val"],
        "calibration_samples": len(cal_images),
        "excluded_sensitive_nodes": excluded_nodes,
    }
