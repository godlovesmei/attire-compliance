"""Validasi parity akurasi Python ORT vs PyTorch & pembangkit sampel browser benchmark."""

from __future__ import annotations

import json
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from attire_compliance.classification.model import (
    build_classifier_transforms,
    load_classifier_checkpoint,
)
from attire_compliance.classification.train import BinaryAttireDataset
from attire_compliance.config import load_all_configs
from attire_compliance.data.geometry import BBox, box_area, intersection_area
from attire_compliance.data.merge import IMAGE_EXTS
from attire_compliance.detection.predictor import AttributeDetector
from attire_compliance.device import resolve_torch_device
from attire_compliance.evaluation.classifier import compute_detailed_binary_metrics
from attire_compliance.evaluation.detector import _build_local_subset_yaml, _extract_val_metrics
from attire_compliance.evaluation.end_to_end import evaluate_end_to_end
from attire_compliance.export.quantize import preprocess_classifier_web_input
from attire_compliance.paths import configure_runtime_env, resolve_project_path
from attire_compliance.pipeline.pipeline import AttireCompliancePipeline


def _box_iou(a: BBox, b: BBox) -> float:
    inter = intersection_area(a, b)
    if inter <= 0.0:
        return 0.0
    union = box_area(a) + box_area(b) - inter
    return (inter / union) if union > 0.0 else 0.0


def letterbox_bgr_to_nchw(
    frame_bgr: np.ndarray,
    imgsz: int,
    fill_value: int = 114,
) -> tuple[np.ndarray, float, int, int]:
    """Letterbox BGR -> float32 RGB `[1, 3, imgsz, imgsz]` `[0, 1]` identik dengan pipeline web."""
    img_h, img_w = frame_bgr.shape[:2]
    scale = min(imgsz / max(1, img_w), imgsz / max(1, img_h))
    new_w = max(1, int(round(img_w * scale)))
    new_h = max(1, int(round(img_h * scale)))
    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_x = (imgsz - new_w) // 2
    pad_y = (imgsz - new_h) // 2
    canvas = np.full((imgsz, imgsz, 3), fill_value, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))
    return np.ascontiguousarray(chw[None, :, :, :], dtype=np.float32), scale, pad_x, pad_y


def _greedy_nms_boxes(
    boxes: list[dict[str, Any]],
    iou_threshold: float = 0.50,
) -> list[dict[str, Any]]:
    """NMS per kelas yang identik dengan implementasi TypeScript Phase 1."""
    by_cls: dict[int, list[dict[str, Any]]] = {}
    for item in boxes:
        by_cls.setdefault(int(item["class_id"]), []).append(item)

    kept: list[dict[str, Any]] = []
    for items in by_cls.values():
        ordered = sorted(items, key=lambda d: float(d["confidence"]), reverse=True)
        selected: list[dict[str, Any]] = []
        for cand in ordered:
            cb = tuple(cand["bbox"])
            if all(_box_iou(cb, tuple(prev["bbox"])) < iou_threshold for prev in selected):
                selected.append(cand)
        kept.extend(selected)
    kept.sort(key=lambda d: float(d["confidence"]), reverse=True)
    return kept


def decode_yolo_onnx_output(
    raw: np.ndarray,
    *,
    img_w: int,
    img_h: int,
    scale: float,
    pad_x: int,
    pad_y: int,
    conf_threshold: float,
    iou_threshold: float = 0.50,
    target_class_ids: set[int] | None = None,
    per_class_thresholds: dict[int, float] | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Decode output Ultralytics YOLO ONNX `[1, 4+C, N]` menjadi daftar box piksel asli."""
    if not np.isfinite(raw).all():
        return [], False

    arr = raw[0] if raw.ndim == 3 else raw
    # Output standar Ultralytics ONNX selalu [1, 4+C, N] -> transpose menjadi (N, 4+C)
    arr = arr.T

    boxes_xywh = arr[:, :4]
    cls_scores = arr[:, 4:]

    candidates: list[dict[str, Any]] = []
    if target_class_ids is not None and len(target_class_ids) == 1:
        cid = next(iter(target_class_ids))
        scores = cls_scores[:, cid]
        thr = (
            per_class_thresholds.get(cid, conf_threshold)
            if per_class_thresholds
            else conf_threshold
        )
        idxs = np.where(scores >= thr)[0]
        for idx in idxs:
            cx, cy, bw, bh = (float(v) for v in boxes_xywh[idx])
            x1 = max(0.0, min(float(img_w), (cx - bw * 0.5 - pad_x) / scale))
            y1 = max(0.0, min(float(img_h), (cy - bh * 0.5 - pad_y) / scale))
            x2 = max(0.0, min(float(img_w), (cx + bw * 0.5 - pad_x) / scale))
            y2 = max(0.0, min(float(img_h), (cy + bh * 0.5 - pad_y) / scale))
            if x2 > x1 and y2 > y1:
                candidates.append(
                    {
                        "class_id": cid,
                        "confidence": round(float(scores[idx]), 5),
                        "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    }
                )
    else:
        best_cids = np.argmax(cls_scores, axis=1)
        best_scores = cls_scores[np.arange(len(cls_scores)), best_cids]
        min_thr = conf_threshold
        if per_class_thresholds:
            min_thr = min(conf_threshold, *per_class_thresholds.values())
        idxs = np.where(best_scores >= min_thr)[0]
        for idx in idxs:
            cid = int(best_cids[idx])
            if target_class_ids is not None and cid not in target_class_ids:
                continue
            thr = (
                per_class_thresholds.get(cid, conf_threshold)
                if per_class_thresholds
                else conf_threshold
            )
            score = float(best_scores[idx])
            if score < thr:
                continue
            cx, cy, bw, bh = (float(v) for v in boxes_xywh[idx])
            x1 = max(0.0, min(float(img_w), (cx - bw * 0.5 - pad_x) / scale))
            y1 = max(0.0, min(float(img_h), (cy - bh * 0.5 - pad_y) / scale))
            x2 = max(0.0, min(float(img_w), (cx + bw * 0.5 - pad_x) / scale))
            y2 = max(0.0, min(float(img_h), (cy + bh * 0.5 - pad_y) / scale))
            if x2 > x1 and y2 > y1:
                candidates.append(
                    {
                        "class_id": cid,
                        "confidence": round(score, 5),
                        "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    }
                )

    return _greedy_nms_boxes(candidates, iou_threshold=iou_threshold), True


def _match_boxes_iou(
    ref_boxes: list[dict[str, Any]],
    pred_boxes: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.50,
    match_class: bool = True,
) -> tuple[int, list[float]]:
    used_pred: set[int] = set()
    matched_ious: list[float] = []
    for ref in ref_boxes:
        rb = tuple(ref["bbox"])
        rcid = int(ref["class_id"])
        best_j = -1
        best_iou = 0.0
        for j, pred in enumerate(pred_boxes):
            if j in used_pred:
                continue
            if match_class and int(pred["class_id"]) != rcid:
                continue
            val = _box_iou(rb, tuple(pred["bbox"]))
            if val >= iou_threshold and val > best_iou:
                best_iou = val
                best_j = j
        if best_j >= 0:
            used_pred.add(best_j)
            matched_ious.append(best_iou)
    return len(matched_ious), matched_ious


def _latency_summary(times_ms: list[float]) -> dict[str, float]:
    if not times_ms:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "fps_mean": 0.0}
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps_mean": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def _select_detection_eval_images(
    test_img_dir: Path,
    *,
    public_limit: int = 30,
) -> tuple[list[Path], list[Path]]:
    all_imgs = sorted(
        p for p in test_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    local_imgs = [p for p in all_imgs if p.name.startswith("local_")]
    public_imgs = [p for p in all_imgs if not p.name.startswith("local_")]
    # Ambil sampel public tersebar merata agar representatif
    if len(public_imgs) > public_limit > 0:
        indices = np.linspace(0, len(public_imgs) - 1, public_limit).round().astype(int)
        public_selected = [public_imgs[int(i)] for i in indices]
    else:
        public_selected = public_imgs[:public_limit]
    return local_imgs, public_selected


def evaluate_stage0_person_parity(
    person_pt: Path,
    onnx_paths_by_size: dict[int, Path],
    test_img_dir: Path,
    *,
    person_conf: float = 0.50,
    iou_nms: float = 0.50,
    public_limit: int = 30,
) -> dict[str, Any]:
    """Bandingkan recall deteksi `person` YOLOv12n ONNX (320 / 416) terhadap PyTorch 640px."""
    from ultralytics import YOLO

    local_imgs, public_imgs = _select_detection_eval_images(test_img_dir, public_limit=public_limit)
    eval_imgs = local_imgs + public_imgs

    pt_model = YOLO(str(person_pt))
    ref_by_file: dict[str, list[dict[str, Any]]] = {}
    frames_cache: dict[str, np.ndarray] = {}

    for img_path in eval_imgs:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        frames_cache[img_path.name] = frame
        res = pt_model.predict(
            frame, classes=[0], conf=person_conf, iou=iou_nms, imgsz=640, verbose=False
        )
        boxes_out: list[dict[str, Any]] = []
        if res and res[0].boxes is not None and len(res[0].boxes) > 0:
            xyxy = res[0].boxes.xyxy.detach().cpu().numpy()
            confs = res[0].boxes.conf.detach().cpu().numpy()
            for coords, score in zip(xyxy, confs, strict=True):
                boxes_out.append(
                    {
                        "class_id": 0,
                        "confidence": round(float(score), 5),
                        "bbox": [round(float(v), 2) for v in coords],
                    }
                )
        ref_by_file[img_path.name] = boxes_out

    results: dict[str, Any] = {
        "reference_model": f"{person_pt.name} (PyTorch 640px)",
        "local_images": len(local_imgs),
        "public_images": len(public_imgs),
        "variants": {},
    }

    for imgsz, onnx_path in sorted(onnx_paths_by_size.items()):
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name

        # Warmup 3 kali
        dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
        for _ in range(3):
            sess.run(None, {in_name: dummy})

        stats_bucket: dict[str, dict[str, Any]] = {
            "local_polibatam": {"ref": 0, "pred": 0, "matched": 0, "ious": []},
            "overall": {"ref": 0, "pred": 0, "matched": 0, "ious": []},
        }
        times_ms: list[float] = []
        nan_count = 0

        for img_path in eval_imgs:
            frame = frames_cache.get(img_path.name)
            if frame is None:
                continue
            h, w = frame.shape[:2]
            tensor, scale, pad_x, pad_y = letterbox_bgr_to_nchw(frame, imgsz=imgsz)

            t0 = time.perf_counter()
            raw = sess.run(None, {in_name: tensor})[0]
            times_ms.append((time.perf_counter() - t0) * 1000.0)

            preds, finite_ok = decode_yolo_onnx_output(
                raw,
                img_w=w,
                img_h=h,
                scale=scale,
                pad_x=pad_x,
                pad_y=pad_y,
                conf_threshold=person_conf,
                iou_threshold=iou_nms,
                target_class_ids={0},
            )
            if not finite_ok:
                nan_count += 1

            refs = ref_by_file[img_path.name]
            matched, ious = _match_boxes_iou(refs, preds, iou_threshold=0.50, match_class=False)

            scopes = ["overall"]
            if img_path.name.startswith("local_"):
                scopes.append("local_polibatam")
            for sc in scopes:
                stats_bucket[sc]["ref"] += len(refs)
                stats_bucket[sc]["pred"] += len(preds)
                stats_bucket[sc]["matched"] += matched
                stats_bucket[sc]["ious"].extend(ious)

        summary_scopes: dict[str, Any] = {}
        for sc, b in stats_bucket.items():
            recall = (b["matched"] / b["ref"]) if b["ref"] > 0 else 1.0
            mean_iou = float(np.mean(b["ious"])) if b["ious"] else 0.0
            summary_scopes[sc] = {
                "ref_persons": b["ref"],
                "onnx_persons": b["pred"],
                "matched_persons": b["matched"],
                "recall_vs_pt640": round(recall, 4),
                "mean_matched_iou": round(mean_iou, 4),
            }

        results["variants"][f"person_{imgsz}"] = {
            "file": onnx_path.name,
            "imgsz": imgsz,
            "nan_or_inf_frames": nan_count,
            "cpu_ort_latency": _latency_summary(times_ms),
            **summary_scopes,
        }

    return results


def evaluate_stage1_attribute_parity(
    attr_pt: Path,
    attr_onnx: Path,
    data_yaml: Path,
    id_to_name: dict[int, str],
    per_class_thresholds: dict[str, float],
    *,
    imgsz: int = 640,
    default_conf: float = 0.45,
    iou_nms: float = 0.50,
    run_full_val: bool = True,
    output_tmp_dir: Path,
) -> dict[str, Any]:
    """Uji parity `yolo12n_attire_v1` ONNX (mAP@50, manual ORT decoder, & crop vs full-frame)."""
    from ultralytics import YOLO

    report: dict[str, Any] = {
        "pt_weights": attr_pt.name,
        "onnx_file": attr_onnx.name,
        "imgsz": imgsz,
    }

    # 1. Validasi mAP@50 resmi Ultralytics pada berkas ONNX (batch=1 karena static shape)
    if run_full_val:
        onnx_yolo = YOLO(str(attr_onnx), task="detect")
        val_res = onnx_yolo.val(
            data=str(data_yaml),
            split="test",
            imgsz=imgsz,
            batch=1,
            device="cpu",
            plots=False,
            verbose=False,
        )
        overall_onnx, per_class_onnx = _extract_val_metrics(val_res, id_to_name)
        report["onnx_val_overall"] = overall_onnx
        report["onnx_val_per_class"] = per_class_onnx

        # Subset lokal Polibatam (21 gambar)
        subset_yaml, local_count = _build_local_subset_yaml(
            data_yaml, "test", output_tmp_dir / "_phase0_local_yaml"
        )
        if subset_yaml is not None and local_count > 0:
            loc_res = onnx_yolo.val(
                data=str(subset_yaml),
                split="test",
                imgsz=imgsz,
                batch=1,
                device="cpu",
                plots=False,
                verbose=False,
            )
            loc_overall, loc_per_class = _extract_val_metrics(loc_res, id_to_name)
            report["onnx_val_local_subset"] = {
                "images": local_count,
                "overall": loc_overall,
                "per_class": loc_per_class,
            }

        # Bandingkan terhadap baseline detector_metrics.json Bab 4 bila tersedia
        bab4_det = resolve_project_path(
            "outputs/reports/20261122_235356_v1_bab4/detector/detector_metrics.json"
        )
        if bab4_det.is_file():
            base = json.loads(bab4_det.read_text(encoding="utf-8"))
            base_map50 = float(base["overall"]["mAP50"])
            report["pt_baseline_overall"] = base["overall"]
            report["delta_mAP50_vs_pt"] = round(overall_onnx["mAP50"] - base_map50, 4)

    # 2. Validasi manual ORT decoder (yang akan di-port ke JS) vs AttributeDetector PyTorch
    test_img_dir = data_yaml.parent / "images" / "test"
    local_imgs, public_imgs = _select_detection_eval_images(test_img_dir, public_limit=30)
    eval_imgs = local_imgs + public_imgs

    pt_det = AttributeDetector(attr_pt, id_to_name, device="cpu", half=False, imgsz=imgsz)
    sess = ort.InferenceSession(str(attr_onnx), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    name_to_id = {v: k for k, v in id_to_name.items()}
    per_cls_by_id = {
        name_to_id[k]: float(v) for k, v in per_class_thresholds.items() if k in name_to_id
    }

    # Warmup 2x
    dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    for _ in range(2):
        sess.run(None, {in_name: dummy})

    ref_total = 0
    pred_total = 0
    matched_total = 0
    all_ious: list[float] = []
    times_ms: list[float] = []
    nan_count = 0

    for img_path in eval_imgs:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        pt_boxes = [
            {
                "class_id": d.class_id,
                "confidence": round(d.confidence, 5),
                "bbox": [round(v, 2) for v in d.bbox],
            }
            for d in pt_det.predict(
                frame,
                conf=default_conf,
                iou=iou_nms,
                per_class_thresholds=per_class_thresholds,
            )
        ]

        tensor, scale, pad_x, pad_y = letterbox_bgr_to_nchw(frame, imgsz=imgsz)
        t0 = time.perf_counter()
        raw = sess.run(None, {in_name: tensor})[0]
        times_ms.append((time.perf_counter() - t0) * 1000.0)

        ort_boxes, finite_ok = decode_yolo_onnx_output(
            raw,
            img_w=w,
            img_h=h,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            conf_threshold=default_conf,
            iou_threshold=iou_nms,
            per_class_thresholds=per_cls_by_id,
        )
        if not finite_ok:
            nan_count += 1

        matched, ious = _match_boxes_iou(pt_boxes, ort_boxes, iou_threshold=0.50, match_class=True)
        ref_total += len(pt_boxes)
        pred_total += len(ort_boxes)
        matched_total += matched
        all_ious.extend(ious)

    report["manual_ort_decoder_parity"] = {
        "images_evaluated": len(eval_imgs),
        "nan_or_inf_frames": nan_count,
        "pt_boxes": ref_total,
        "ort_boxes": pred_total,
        "matched_boxes": matched_total,
        "recall_vs_pt": round(matched_total / ref_total, 4) if ref_total > 0 else 1.0,
        "mean_matched_iou": round(float(np.mean(all_ious)), 4) if all_ious else 0.0,
        "cpu_ort_latency": _latency_summary(times_ms),
    }

    # 3. Verifikasi empiris person_crop_attributes=True vs False pada 21 frame lokal Polibatam
    local_e2e_dir = output_tmp_dir / "_phase0_crop_vs_full"
    local_subset_root = local_e2e_dir / "ds"
    (local_subset_root / "images" / "test").mkdir(parents=True, exist_ok=True)
    (local_subset_root / "labels" / "test").mkdir(parents=True, exist_ok=True)
    lbl_src_dir = data_yaml.parent / "labels" / "test"
    for lp in local_imgs:
        shutil.copy2(lp, local_subset_root / "images" / "test" / lp.name)
        lbl_p = lbl_src_dir / f"{lp.stem}.txt"
        if lbl_p.is_file():
            shutil.copy2(lbl_p, local_subset_root / "labels" / "test" / lbl_p.name)

    crop_comparison: dict[str, Any] = {}
    for flag_name, flag_val in (("per_crop_true", True), ("full_frame_false", False)):
        pipe = AttireCompliancePipeline(person_crop_attributes=flag_val)
        pipe.warmup()
        e2e = evaluate_end_to_end(
            pipe,
            detection_dir=local_subset_root,
            split="test",
            output_dir=local_e2e_dir / flag_name,
        )
        # Hitung juga jumlah deteksi sepatu/sandal yang terasosiasi pada 21 gambar lokal
        sepatu_persons = 0
        total_persons = 0
        for lp in local_imgs:
            fr = cv2.imread(str(lp))
            if fr is None:
                continue
            res = pipe.process_frame(fr, track=False, use_smoothing=False, allow_incomplete=False)
            for p in res.persons:
                total_persons += 1
                if any(a.class_name == "sepatu" for a in p.attributes):
                    sepatu_persons += 1
        crop_comparison[flag_name] = {
            "fusion_metrics": e2e["ablation_local"]["fusion"],
            "rule_only_metrics": e2e["ablation_local"]["rule_only"],
            "total_detected_persons": total_persons,
            "persons_with_sepatu_detected": sepatu_persons,
            "sepatu_detection_rate": round(sepatu_persons / total_persons, 4)
            if total_persons > 0
            else 0.0,
        }
    report["local_crop_vs_full_frame_ablation"] = crop_comparison
    return report


def evaluate_stage2_classifier_parity(
    clf_pt: Path,
    onnx_variants: dict[str, Path],
    data_dir: Path,
    *,
    split: str = "test",
) -> dict[str, Any]:
    """Uji parity EfficientNetV2-S ONNX (FP32, FP16, INT8) vs PyTorch pada test crops."""
    split_dir = data_dir / split
    torch_dev, _ = resolve_torch_device("cuda")
    model, meta = load_classifier_checkpoint(clf_pt, map_location=torch_dev)
    model = model.to(torch_dev).eval()
    class_names: list[str] = list(meta["class_names"])
    pos_idx = class_names.index("sesuai")
    imgsz = int(meta["imgsz"])

    eval_tf = build_classifier_transforms(
        imgsz,
        tuple(meta["mean"]),
        tuple(meta["std"]),
        is_train=False,
        use_letterbox=bool(meta["letterbox"]),
    )
    ds = BinaryAttireDataset(split_dir, class_names, eval_tf)

    # 1. Baseline PyTorch FP32 (referensi akurat)
    y_true: list[int] = []
    pt_preds: list[int] = []
    pt_probs_sesuai: list[float] = []
    web_tensors: list[np.ndarray] = []

    with torch.inference_mode():
        for path, target in ds.samples:
            with Image.open(path) as img:
                t_pt = eval_tf(img.convert("RGB")).unsqueeze(0).to(torch_dev)
                logits = model(t_pt)
                probs = torch.softmax(logits.float(), dim=1).cpu().numpy()[0]
                web_tensors.append(preprocess_classifier_web_input(img, imgsz=imgsz))
            y_true.append(int(target))
            pt_preds.append(int(np.argmax(probs)))
            pt_probs_sesuai.append(float(probs[pos_idx]))

    pt_metrics = compute_detailed_binary_metrics(
        y_true, pt_preds, pt_probs_sesuai, pos_label=pos_idx
    )
    pt_probs_arr = np.asarray(pt_probs_sesuai, dtype=np.float64)
    pt_preds_arr = np.asarray(pt_preds, dtype=np.int64)

    variants_report: dict[str, Any] = {}
    for variant_name, onnx_path in onnx_variants.items():
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name

        # Warmup 5x
        for _ in range(5):
            sess.run(None, {in_name: web_tensors[0]})

        ort_preds: list[int] = []
        ort_probs: list[float] = []
        times_ms: list[float] = []
        nan_count = 0

        for tensor in web_tensors:
            t0 = time.perf_counter()
            out = sess.run(None, {in_name: tensor})[0]
            times_ms.append((time.perf_counter() - t0) * 1000.0)

            if not np.isfinite(out).all():
                nan_count += 1
                ort_preds.append(0)
                ort_probs.append(0.0)
                continue
            row = out[0]
            ort_preds.append(int(np.argmax(row)))
            ort_probs.append(float(row[pos_idx]))

        metrics = compute_detailed_binary_metrics(y_true, ort_preds, ort_probs, pos_label=pos_idx)
        ort_probs_arr = np.asarray(ort_probs, dtype=np.float64)
        ort_preds_arr = np.asarray(ort_preds, dtype=np.int64)
        abs_diff = np.abs(pt_probs_arr - ort_probs_arr)

        delta_acc = round(metrics["accuracy"] - pt_metrics["accuracy"], 4)
        delta_auc = (
            round(metrics["roc_auc"] - pt_metrics["roc_auc"], 4)
            if metrics["roc_auc"] is not None and pt_metrics["roc_auc"] is not None
            else None
        )
        variants_report[variant_name] = {
            "file": onnx_path.name,
            "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
            "nan_or_inf_samples": nan_count,
            "metrics": metrics,
            "delta_accuracy_vs_pt": delta_acc,
            "delta_roc_auc_vs_pt": delta_auc,
            "prediction_agreement_vs_pt": round(float(np.mean(pt_preds_arr == ort_preds_arr)), 4),
            "mean_abs_prob_diff": round(float(np.mean(abs_diff)), 6),
            "p95_abs_prob_diff": round(float(np.percentile(abs_diff, 95)), 6),
            "max_abs_prob_diff": round(float(np.max(abs_diff)), 6),
            "cpu_ort_latency": _latency_summary(times_ms),
        }

    return {
        "split": split,
        "samples": len(y_true),
        "pytorch_baseline": pt_metrics,
        "variants": variants_report,
    }


def prepare_browser_bench_samples(
    *,
    onnx_dir: Path,
    det_test_img_dir: Path,
    clf_test_dir: Path,
    samples_dir: Path,
    person_conf: float = 0.50,
    attr_conf: float = 0.45,
    iou_nms: float = 0.50,
    per_class_thresholds: dict[int, float] | None = None,
    num_frames: int = 15,
    num_crops: int = 15,
) -> dict[str, Any]:
    """Siapkan 15 frame & 15 crop nyata beserta referensi Python ORT untuk browser harness."""
    frames_out = samples_dir / "frames"
    crops_out = samples_dir / "crops"
    if samples_dir.exists():
        shutil.rmtree(samples_dir)
    frames_out.mkdir(parents=True, exist_ok=True)
    crops_out.mkdir(parents=True, exist_ok=True)

    # Pilih 10 frame lokal Polibatam + 5 frame publik
    all_det = sorted(
        p for p in det_test_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    local_det = [p for p in all_det if p.name.startswith("local_")]
    pub_det = [p for p in all_det if not p.name.startswith("local_")]
    n_local = min(10, len(local_det), num_frames)
    n_pub = max(0, num_frames - n_local)
    sel_local = [
        local_det[int(i)] for i in np.linspace(0, len(local_det) - 1, n_local).round().astype(int)
    ] if n_local > 0 else []
    sel_pub = [
        pub_det[int(i)] for i in np.linspace(0, len(pub_det) - 1, n_pub).round().astype(int)
    ] if n_pub > 0 and pub_det else []
    selected_frames = sel_local + sel_pub

    # Pilih 15 crop seimbang (sesuai & tidak_sesuai, prioritaskan lokal)
    sesuai_dir = clf_test_dir / "sesuai"
    tidak_dir = clf_test_dir / "tidak_sesuai"
    sesuai_imgs = sorted(sesuai_dir.glob("*")) if sesuai_dir.is_dir() else []
    tidak_imgs = sorted(tidak_dir.glob("*")) if tidak_dir.is_dir() else []
    sesuai_imgs = [p for p in sesuai_imgs if p.suffix.lower() in IMAGE_EXTS]
    tidak_imgs = [p for p in tidak_imgs if p.suffix.lower() in IMAGE_EXTS]

    def _pick_local_first(paths: list[Path], k: int) -> list[Path]:
        loc = [p for p in paths if p.name.startswith("local_")]
        pub = [p for p in paths if not p.name.startswith("local_")]
        chosen = loc[: min(len(loc), max(1, k // 2))]
        rem = k - len(chosen)
        if rem > 0 and pub:
            idxs = np.linspace(0, len(pub) - 1, min(rem, len(pub))).round().astype(int)
            chosen.extend(pub[int(i)] for i in idxs)
        return chosen[:k]

    n_sesuai = num_crops // 2
    n_tidak = num_crops - n_sesuai
    selected_crops = [(p, "sesuai") for p in _pick_local_first(sesuai_imgs, n_sesuai)] + [
        (p, "tidak_sesuai") for p in _pick_local_first(tidak_imgs, n_tidak)
    ]

    # Muat sesi Python ORT untuk menghasilkan nilai referensi pasti pada file yang disalin
    cpu_ep = ["CPUExecutionProvider"]
    s_p320 = ort.InferenceSession(str(onnx_dir / "yolo12n_person_320.onnx"), providers=cpu_ep)
    s_p416 = ort.InferenceSession(str(onnx_dir / "yolo12n_person_416.onnx"), providers=cpu_ep)
    p640_path = onnx_dir / "yolo12n_person_640.onnx"
    s_p640 = ort.InferenceSession(str(p640_path), providers=cpu_ep) if p640_path.is_file() else None
    s_attr = ort.InferenceSession(str(onnx_dir / "yolo12n_attire_v1_640.onnx"), providers=cpu_ep)
    s_clf = {
        v: ort.InferenceSession(
            str(onnx_dir / f"effnetv2s_compliance_v1_224_{v}.onnx"), providers=cpu_ep
        )
        for v in ("fp32", "fp16", "int8")
    }

    frame_refs: list[dict[str, Any]] = []
    for idx, src in enumerate(selected_frames):
        frame = cv2.imread(str(src))
        if frame is None:
            continue
        # Resize max side 960px agar identik dengan stream webcam 720p/960p & cepat di-fetch
        h, w = frame.shape[:2]
        if max(h, w) > 960:
            sc = 960.0 / max(h, w)
            frame = cv2.resize(
                frame,
                (int(round(w * sc)), int(round(h * sc))),
                interpolation=cv2.INTER_AREA,
            )
            h, w = frame.shape[:2]
        fname = f"frame_{idx:02d}_{src.stem[:36]}.jpg"
        cv2.imwrite(str(frames_out / fname), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        # Baca ulang JPG terkompresi agar referensi Python 100% identik dengan piksel di browser!
        reloaded = cv2.imread(str(frames_out / fname))
        rh, rw = reloaded.shape[:2]

        t320, sc320, px320, py320 = letterbox_bgr_to_nchw(reloaded, 320)
        raw320 = s_p320.run(None, {s_p320.get_inputs()[0].name: t320})[0]
        b320, _ = decode_yolo_onnx_output(
            raw320, img_w=rw, img_h=rh, scale=sc320, pad_x=px320, pad_y=py320,
            conf_threshold=person_conf, iou_threshold=iou_nms, target_class_ids={0},
        )

        t416, sc416, px416, py416 = letterbox_bgr_to_nchw(reloaded, 416)
        raw416 = s_p416.run(None, {s_p416.get_inputs()[0].name: t416})[0]
        b416, _ = decode_yolo_onnx_output(
            raw416, img_w=rw, img_h=rh, scale=sc416, pad_x=px416, pad_y=py416,
            conf_threshold=person_conf, iou_threshold=iou_nms, target_class_ids={0},
        )

        b640_p: list[dict[str, Any]] = []
        if s_p640 is not None:
            tp640, scp640, pxp640, pyp640 = letterbox_bgr_to_nchw(reloaded, 640)
            rawp640 = s_p640.run(None, {s_p640.get_inputs()[0].name: tp640})[0]
            b640_p, _ = decode_yolo_onnx_output(
                rawp640, img_w=rw, img_h=rh, scale=scp640, pad_x=pxp640, pad_y=pyp640,
                conf_threshold=person_conf, iou_threshold=iou_nms, target_class_ids={0},
            )

        t640, sc640, px640, py640 = letterbox_bgr_to_nchw(reloaded, 640)
        raw640 = s_attr.run(None, {s_attr.get_inputs()[0].name: t640})[0]
        b640, _ = decode_yolo_onnx_output(
            raw640, img_w=rw, img_h=rh, scale=sc640, pad_x=px640, pad_y=py640,
            conf_threshold=attr_conf,
            iou_threshold=iou_nms,
            per_class_thresholds=per_class_thresholds,
        )

        frame_refs.append(
            {
                "id": fname,
                "url": f"/samples/frames/{fname}",
                "is_local": src.name.startswith("local_"),
                "width": rw,
                "height": rh,
                "ref_person_320": b320,
                "ref_person_416": b416,
                "ref_person_640": b640_p,
                "ref_attribute_640": b640,
            }
        )

    crop_refs: list[dict[str, Any]] = []
    for idx, (src, gt_label) in enumerate(selected_crops):
        cname = f"crop_{idx:02d}_{gt_label}_{src.stem[:28]}.jpg"
        with Image.open(src) as im:
            im.convert("RGB").save(crops_out / cname, format="JPEG", quality=94)
        with Image.open(crops_out / cname) as reloaded_im:
            tensor = preprocess_classifier_web_input(reloaded_im, imgsz=224)
        refs_probs: dict[str, list[float]] = {}
        for vname, sess in s_clf.items():
            out = sess.run(None, {sess.get_inputs()[0].name: tensor})[0][0]
            refs_probs[vname] = [round(float(out[0]), 6), round(float(out[1]), 6)]
        crop_refs.append(
            {
                "id": cname,
                "url": f"/samples/crops/{cname}",
                "gt_label": gt_label,
                "is_local": src.name.startswith("local_"),
                "ref_probs": refs_probs,
            }
        )

    ref_payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "person_conf": person_conf,
        "attr_conf": attr_conf,
        "iou_nms": iou_nms,
        "per_class_thresholds": {str(k): v for k, v in (per_class_thresholds or {}).items()},
        "frames": frame_refs,
        "crops": crop_refs,
    }
    (samples_dir / "reference.json").write_text(
        json.dumps(ref_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {"frames_prepared": len(frame_refs), "crops_prepared": len(crop_refs)}


def run_phase0_parity(
    *,
    onnx_dir: Path | None = None,
    output_report_path: Path | None = None,
    samples_dir: Path | None = None,
    run_full_detector_val: bool = True,
    configs_dir: Path | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Jalankan seluruh evaluasi parity Phase 0 (Stage 0, 1, 2) & siapkan sampel browser bench."""
    configure_runtime_env(project_root)
    cfgs = load_all_configs(configs_dir)

    resolved_onnx_dir = (
        onnx_dir.resolve()
        if onnx_dir is not None
        else resolve_project_path("models/onnx", project_root)
    )
    report_path = (
        output_report_path.resolve()
        if output_report_path is not None
        else resolve_project_path("outputs/reports/phase0_python_parity_report.json", project_root)
    )
    resolved_samples_dir = (
        samples_dir.resolve()
        if samples_dir is not None
        else resolve_project_path("tools/browser_bench/samples", project_root)
    )

    person_pt = resolve_project_path(cfgs.app.models.person_detector, project_root)
    attr_pt = resolve_project_path(cfgs.app.models.attribute_detector, project_root)
    clf_pt = resolve_project_path(cfgs.app.models.classifier, project_root)
    det_yaml = resolve_project_path(cfgs.detector.data_yaml, project_root)
    det_test_dir = det_yaml.parent / "images" / "test"
    clf_data_dir = resolve_project_path(cfgs.classifier.data_dir, project_root)

    person_onnx_map = {
        sz: resolved_onnx_dir / f"yolo12n_person_{sz}.onnx"
        for sz in (320, 416, 640)
        if (resolved_onnx_dir / f"yolo12n_person_{sz}.onnx").is_file()
    }
    attr_onnx = resolved_onnx_dir / "yolo12n_attire_v1_640.onnx"
    clf_onnx_map = {
        v: resolved_onnx_dir / f"effnetv2s_compliance_v1_224_{v}.onnx"
        for v in ("fp32", "fp16", "int8")
        if (resolved_onnx_dir / f"effnetv2s_compliance_v1_224_{v}.onnx").is_file()
    }

    stage0 = evaluate_stage0_person_parity(
        person_pt,
        person_onnx_map,
        det_test_dir,
        person_conf=cfgs.app.thresholds.person_conf,
        iou_nms=cfgs.app.thresholds.iou_nms,
    )

    stage1 = evaluate_stage1_attribute_parity(
        attr_pt,
        attr_onnx,
        det_yaml,
        cfgs.classes.id_to_name,
        dict(cfgs.app.thresholds.per_class),
        imgsz=640,
        default_conf=cfgs.app.thresholds.attribute_conf_default,
        iou_nms=cfgs.app.thresholds.iou_nms,
        run_full_val=run_full_detector_val,
        output_tmp_dir=report_path.parent / "_phase0_tmp",
    )

    stage2 = evaluate_stage2_classifier_parity(
        clf_pt,
        clf_onnx_map,
        clf_data_dir,
        split="test",
    )

    name_to_id = cfgs.classes.name_to_id
    per_cls_by_id = {
        name_to_id[k]: float(v)
        for k, v in cfgs.app.thresholds.per_class.items()
        if k in name_to_id
    }
    bench_prep = prepare_browser_bench_samples(
        onnx_dir=resolved_onnx_dir,
        det_test_img_dir=det_test_dir,
        clf_test_dir=clf_data_dir / "test",
        samples_dir=resolved_samples_dir,
        person_conf=cfgs.app.thresholds.person_conf,
        attr_conf=cfgs.app.thresholds.attribute_conf_default,
        iou_nms=cfgs.app.thresholds.iou_nms,
        per_class_thresholds=per_cls_by_id,
    )

    # Ringkasan gate checks Python
    p320_rec = (
        stage0["variants"]
        .get("person_320", {})
        .get("local_polibatam", {})
        .get("recall_vs_pt640", 0.0)
    )
    p416_rec = (
        stage0["variants"]
        .get("person_416", {})
        .get("local_polibatam", {})
        .get("recall_vs_pt640", 0.0)
    )
    p640_rec = (
        stage0["variants"]
        .get("person_640", {})
        .get("local_polibatam", {})
        .get("recall_vs_pt640", 0.0)
    )
    gate_checks = {
        "stage0_320_local_recall_ge_097": p320_rec >= 0.97,
        "stage0_416_local_recall_ge_097": p416_rec >= 0.97,
        "stage0_640_local_recall_ge_097": p640_rec >= 0.97,
        "stage1_delta_mAP50_le_0005": (
            abs(stage1.get("delta_mAP50_vs_pt", 0.0)) <= 0.005
            if "delta_mAP50_vs_pt" in stage1
            else None
        ),
        "stage2_fp16_delta_acc_le_0005_and_max_prob_le_001": (
            abs(stage2["variants"]["fp16"]["delta_accuracy_vs_pt"]) <= 0.005
            and stage2["variants"]["fp16"]["max_abs_prob_diff"] <= 0.01
            if "fp16" in stage2["variants"]
            else False
        ),
        "stage2_int8_acc_drop_le_0015_and_auc_drop_le_0015": (
            stage2["variants"]["int8"]["delta_accuracy_vs_pt"] >= -0.015
            and (stage2["variants"]["int8"]["delta_roc_auc_vs_pt"] or 0.0) >= -0.015
            if "int8" in stage2["variants"]
            else False
        ),
        "zero_nan_or_inf_python_ort": (
            all(v["nan_or_inf_frames"] == 0 for v in stage0["variants"].values())
            and stage1["manual_ort_decoder_parity"]["nan_or_inf_frames"] == 0
            and all(v["nan_or_inf_samples"] == 0 for v in stage2["variants"].values())
        ),
    }

    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "onnx_dir": str(resolved_onnx_dir),
        "gate_checks_python": gate_checks,
        "stage0_person": stage0,
        "stage1_attribute": stage1,
        "stage2_classifier": stage2,
        "browser_bench_samples": bench_prep,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report
