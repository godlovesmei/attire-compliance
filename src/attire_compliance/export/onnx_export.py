"""Ekspor model YOLOv12 (Stage 0 & 1) dan EfficientNetV2-S (Stage 2) ke ONNX static shape."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from attire_compliance.classification.model import load_classifier_checkpoint
from attire_compliance.config import load_all_configs
from attire_compliance.export.quantize import (
    convert_classifier_to_fp16,
    quantize_classifier_int8_qdq,
)
from attire_compliance.paths import configure_runtime_env, resolve_project_path

_DTYPE_NAMES: dict[int, str] = {
    onnx.TensorProto.FLOAT: "float32",
    onnx.TensorProto.FLOAT16: "float16",
    onnx.TensorProto.UINT8: "uint8",
    onnx.TensorProto.INT8: "int8",
    onnx.TensorProto.INT32: "int32",
    onnx.TensorProto.INT64: "int64",
    onnx.TensorProto.BOOL: "bool",
}


class EfficientNetV2WebWrapper(nn.Module):
    """Wrapper EfficientNetV2-S dengan normalisasi (x - mean)/std dan Softmax tertanam di ONNX.

    Input diharapkan berupa tensor RGB `[1, 3, H, W]` bertipe `float32` dalam rentang `[0.0, 1.0]`
    (sudah di-letterbox dengan warna latar `(114, 114, 114)`). Output berupa probabilitas softmax
    `[1, num_classes]` bertipe `float32`.
    """

    def __init__(
        self,
        backbone_model: nn.Module,
        mean: tuple[float, ...],
        std: tuple[float, ...],
    ) -> None:
        super().__init__()
        self.backbone = backbone_model
        mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("norm_mean", mean_t)
        self.register_buffer("norm_std", std_t)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        normalized = (images - self.norm_mean) / self.norm_std
        logits = self.backbone(normalized)
        return torch.softmax(logits, dim=-1)


def sha256_file(path: Path) -> str:
    """Hitung checksum SHA-256 berkas secara streaming."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _parse_value_info(vi: onnx.ValueInfoProto) -> dict[str, Any]:
    ttype = vi.type.tensor_type
    dims: list[int | str] = []
    for dim in ttype.shape.dim:
        if dim.HasField("dim_value"):
            dims.append(int(dim.dim_value))
        elif dim.HasField("dim_param"):
            dims.append(str(dim.dim_param))
        else:
            dims.append("?")
    return {
        "name": vi.name,
        "dtype": _DTYPE_NAMES.get(ttype.elem_type, f"enum_{ttype.elem_type}"),
        "shape": dims,
    }


def inspect_onnx_model(path: Path) -> dict[str, Any]:
    """Validasi struktur ONNX dengan `onnx.checker` dan ekstrak metadata input/output."""
    onnx.checker.check_model(str(path))
    model = onnx.load(str(path))
    inputs = [_parse_value_info(vi) for vi in model.graph.input]
    outputs = [_parse_value_info(vi) for vi in model.graph.output]
    opset = max(
        (op.version for op in model.opset_import if op.domain in ("", "ai.onnx")),
        default=0,
    )
    size_bytes = path.stat().st_size
    return {
        "file": path.name,
        "opset": int(opset),
        "size_bytes": int(size_bytes),
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "sha256": sha256_file(path),
        "inputs": inputs,
        "outputs": outputs,
        "node_count": len(model.graph.node),
    }


def export_yolo_onnx(
    weights_path: Path,
    output_path: Path,
    *,
    imgsz: int,
    opset: int = 17,
    simplify: bool = True,
) -> dict[str, Any]:
    """Ekspor model Ultralytics YOLOv12 `.pt` ke ONNX static shape (`dynamic=False`, FP32)."""
    configure_runtime_env()
    from ultralytics import YOLO

    if not weights_path.is_file():
        raise FileNotFoundError(f"Bobot YOLO tidak ditemukan: {weights_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Salin bobot ke folder sementara agar Ultralytics tidak meninggalkan .onnx liar di folder asal
    with tempfile.TemporaryDirectory(prefix="attire_yolo_onnx_") as tmp_dir:
        tmp_pt = Path(tmp_dir) / weights_path.name
        shutil.copy2(weights_path, tmp_pt)
        model = YOLO(str(tmp_pt))
        exported = Path(
            model.export(
                format="onnx",
                imgsz=imgsz,
                opset=opset,
                dynamic=False,
                simplify=simplify,
                device="cpu",
            )
        )
        if not exported.is_file():
            raise RuntimeError(f"Ultralytics tidak menghasilkan berkas ONNX untuk {weights_path}")
        shutil.copy2(exported, output_path)

    info = inspect_onnx_model(output_path)
    # Smoke test cepat dengan onnxruntime CPU untuk memastikan bebas NaN
    sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    dummy = np.full((1, 3, imgsz, imgsz), 0.5, dtype=np.float32)
    out = sess.run(None, {in_name: dummy})[0]
    if not np.isfinite(out).all():
        raise RuntimeError(f"Output smoke test {output_path.name} mengandung NaN/Inf!")
    info["smoke_test_ok"] = True
    info["imgsz"] = int(imgsz)
    return info


def export_classifier_fp32_onnx(
    checkpoint_path: Path,
    output_path: Path,
    *,
    opset: int = 17,
    simplify: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Ekspor EfficientNetV2-S `.pt` ke ONNX FP32 static shape dengan norm + softmax tertanam."""
    configure_runtime_env()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint classifier tidak ditemukan: {checkpoint_path}")

    model, meta = load_classifier_checkpoint(checkpoint_path, map_location="cpu")
    imgsz = int(meta["imgsz"])
    mean = tuple(float(v) for v in meta["mean"])
    std = tuple(float(v) for v in meta["std"])

    wrapper = EfficientNetV2WebWrapper(model, mean=mean, std=std).eval()
    dummy = torch.rand((1, 3, imgsz, imgsz), dtype=torch.float32)

    with torch.inference_mode():
        pt_ref = wrapper(dummy).numpy()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(output_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["images"],
            output_names=["probs"],
            dynamo=False,
        )

    if simplify:
        try:
            import onnxslim

            slimmed = onnxslim.slim(str(output_path))
            if slimmed is not None:
                onnx.save(slimmed, str(output_path))
        except Exception as exc:
            print(f"[warn] onnxslim dilewati untuk {output_path.name}: {exc}")

    # Tanamkan metadata deskriptif pada ModelProto
    proto = onnx.load(str(output_path))
    meta_props = {
        "backbone": str(meta["backbone"]),
        "class_names": json.dumps(meta["class_names"]),
        "imgsz": str(imgsz),
        "letterbox": str(meta["letterbox"]),
        "letterbox_fill": "114",
        "baked_normalization": "true",
        "norm_mean": json.dumps(list(mean)),
        "norm_std": json.dumps(list(std)),
        "baked_softmax": "true",
    }
    for k, v in meta_props.items():
        entry = proto.metadata_props.add()
        entry.key = k
        entry.value = v
    onnx.save(proto, str(output_path))

    info = inspect_onnx_model(output_path)
    # Verifikasi smoke parity langsung terhadap PyTorch wrapper
    sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"images": dummy.numpy()})[0]
    if not np.isfinite(ort_out).all():
        raise RuntimeError(f"Output smoke test {output_path.name} mengandung NaN/Inf!")
    max_diff = float(np.max(np.abs(pt_ref - ort_out)))
    if max_diff > 1e-4:
        raise RuntimeError(
            f"Selisih smoke parity classifier FP32 terlalu besar: {max_diff:.6f} (> 1e-4)"
        )
    info["smoke_test_ok"] = True
    info["smoke_max_abs_diff"] = round(max_diff, 8)
    info["imgsz"] = imgsz
    return info, meta


def export_all_onnx(
    *,
    output_dir: Path | None = None,
    person_sizes: tuple[int, ...] = (320, 416, 640),
    attribute_imgsz: int = 640,
    opset: int = 17,
    simplify: bool = True,
    calibration_samples: int = 200,
    calibration_dir: Path | None = None,
    configs_dir: Path | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Ekspor seluruh model Phase 0 (Stage 0, 1, 2 FP32/FP16/INT8) dan tulis `manifest.json`."""
    configure_runtime_env(project_root)
    cfgs = load_all_configs(configs_dir)

    out_dir = (
        output_dir.resolve()
        if output_dir is not None
        else resolve_project_path("models/onnx", project_root)
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    person_pt = resolve_project_path(cfgs.app.models.person_detector, project_root)
    attr_pt = resolve_project_path(cfgs.app.models.attribute_detector, project_root)
    clf_pt = resolve_project_path(cfgs.app.models.classifier, project_root)
    cal_dir = (
        calibration_dir.resolve()
        if calibration_dir is not None
        else resolve_project_path(cfgs.classifier.data_dir, project_root)
    )

    exported_models: dict[str, dict[str, Any]] = {}

    # Stage 0: YOLOv12n COCO person (320 & 416 kandidat Phase 0)
    for psz in person_sizes:
        key = f"person_{psz}"
        dst = out_dir / f"yolo12n_person_{psz}.onnx"
        info = export_yolo_onnx(person_pt, dst, imgsz=psz, opset=opset, simplify=simplify)
        info["stage"] = "stage0_person"
        info["precision"] = "fp32"
        info["source_weights"] = person_pt.name
        exported_models[key] = info

    # Stage 1: YOLOv12n Attire 6 kelas (640, FP32)
    attr_dst = out_dir / f"yolo12n_attire_v1_{attribute_imgsz}.onnx"
    attr_info = export_yolo_onnx(
        attr_pt, attr_dst, imgsz=attribute_imgsz, opset=opset, simplify=simplify
    )
    attr_info["stage"] = "stage1_attribute"
    attr_info["precision"] = "fp32"
    attr_info["source_weights"] = attr_pt.name
    exported_models[f"attribute_{attribute_imgsz}"] = attr_info

    # Stage 2: EfficientNetV2-S FP32 (dengan normalisasi + softmax tertanam)
    clf_fp32_dst = out_dir / "effnetv2s_compliance_v1_224_fp32.onnx"
    clf_fp32_info, clf_meta = export_classifier_fp32_onnx(
        clf_pt, clf_fp32_dst, opset=opset, simplify=simplify
    )
    clf_fp32_info["stage"] = "stage2_classifier"
    clf_fp32_info["precision"] = "fp32"
    clf_fp32_info["source_weights"] = clf_pt.name
    clf_fp32_info["baked_normalization"] = True
    clf_fp32_info["baked_softmax"] = True
    exported_models["classifier_fp32"] = clf_fp32_info

    # Stage 2: EfficientNetV2-S FP16 (keep_io_types=True wajib untuk JS Float32Array)
    clf_fp16_dst = out_dir / "effnetv2s_compliance_v1_224_fp16.onnx"
    fp16_quant_meta = convert_classifier_to_fp16(clf_fp32_dst, clf_fp16_dst)
    clf_fp16_info = inspect_onnx_model(clf_fp16_dst)
    clf_fp16_info.update(
        {
            "stage": "stage2_classifier",
            "precision": "fp16",
            "imgsz": int(clf_meta["imgsz"]),
            "source_weights": clf_pt.name,
            "baked_normalization": True,
            "baked_softmax": True,
            "quantization": fp16_quant_meta,
        }
    )
    exported_models["classifier_fp16"] = clf_fp16_info

    # Stage 2: EfficientNetV2-S INT8 Static QDQ (kalibrasi train/val, exclude norm & softmax/head)
    clf_int8_dst = out_dir / "effnetv2s_compliance_v1_224_int8.onnx"
    int8_quant_meta = quantize_classifier_int8_qdq(
        clf_fp32_dst,
        clf_int8_dst,
        calibration_dir=cal_dir,
        imgsz=int(clf_meta["imgsz"]),
        max_samples=calibration_samples,
    )
    clf_int8_info = inspect_onnx_model(clf_int8_dst)
    clf_int8_info.update(
        {
            "stage": "stage2_classifier",
            "precision": "int8_qdq",
            "imgsz": int(clf_meta["imgsz"]),
            "source_weights": clf_pt.name,
            "baked_normalization": True,
            "baked_softmax": True,
            "quantization": int8_quant_meta,
        }
    )
    exported_models["classifier_int8"] = clf_int8_info

    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "model_version": "v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "opset": int(opset),
        "classes": [
            {
                "id": c.id,
                "name": c.name,
                "display_name": c.display_name,
                "role": c.role,
            }
            for c in cfgs.classes.classes
        ],
        "classifier": {
            "backbone": str(clf_meta["backbone"]),
            "class_names": list(clf_meta["class_names"]),
            "idx_sesuai": list(clf_meta["class_names"]).index("sesuai"),
            "idx_tidak_sesuai": list(clf_meta["class_names"]).index("tidak_sesuai"),
            "imgsz": int(clf_meta["imgsz"]),
            "letterbox": bool(clf_meta["letterbox"]),
            "letterbox_fill": 114,
            "baked_normalization": True,
            "baked_softmax": True,
            "norm_mean": list(clf_meta["mean"]),
            "norm_std": list(clf_meta["std"]),
        },
        "thresholds": {
            "person_conf": cfgs.app.thresholds.person_conf,
            "attribute_conf_default": cfgs.app.thresholds.attribute_conf_default,
            "iou_nms": cfgs.app.thresholds.iou_nms,
            "association_min_ioa": cfgs.app.thresholds.association_min_ioa,
            "per_class": dict(cfgs.app.thresholds.per_class),
        },
        "fusion": {
            "mode": cfgs.app.fusion.mode,
            "classifier_veto_threshold": cfgs.app.fusion.classifier_veto_threshold,
            "almamater_overrides_tshirt": cfgs.app.fusion.almamater_overrides_tshirt,
            "smoothing_window": cfgs.app.fusion.smoothing_window,
            "bottom_edge_margin_px": cfgs.app.fusion.bottom_edge_margin_px,
            "person_pad_ratio": cfgs.app.inference.person_pad_ratio,
        },
        "models": exported_models,
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest
