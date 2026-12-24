"""Generator & uji sinkronisasi golden parity fixtures Python -> TypeScript (Phase 1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from attire_compliance.config import load_all_configs
from attire_compliance.data.geometry import box_area, clip_bbox, intersection_area, ioa
from attire_compliance.detection.predictor import Detection
from attire_compliance.detection.prelabel import nms_detections
from attire_compliance.export.parity import decode_yolo_onnx_output
from attire_compliance.pipeline.association import (
    PersonBox,
    associate_attributes_to_persons,
    is_full_body_visible,
)
from attire_compliance.pipeline.fusion import fuse_decision
from attire_compliance.pipeline.rules import ComplianceStatus, evaluate_rules
from attire_compliance.pipeline.smoothing import TemporalSmoother

FIXTURES_PATH = Path(__file__).resolve().parent / "fixtures" / "pipeline_parity_fixtures.json"


def _round_float(val: float | None, digits: int = 6) -> float | None:
    return round(float(val), digits) if val is not None else None


def build_parity_fixtures() -> dict[str, Any]:
    """Bangun golden fixtures deterministik langsung dari pipeline Python aktif."""
    cfgs = load_all_configs()

    # 1. Config snapshot (single source of truth)
    config_snapshot = {
        "classes": [
            {
                "id": c.id,
                "name": c.name,
                "display_name": c.display_name,
                "role": c.role,
            }
            for c in cfgs.classes.classes
        ],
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
    }

    # 2. Geometry cases
    geo_pairs = [
        {
            "name": "partial_overlap",
            "a": [10.0, 20.0, 110.0, 120.0],
            "b": [60.0, 70.0, 160.0, 170.0],
        },
        {"name": "contained", "a": [40.0, 50.0, 80.0, 90.0], "b": [10.0, 10.0, 200.0, 200.0]},
        {"name": "disjoint", "a": [0.0, 0.0, 20.0, 20.0], "b": [30.0, 30.0, 50.0, 50.0]},
        {"name": "zero_area", "a": [10.0, 10.0, 10.0, 50.0], "b": [0.0, 0.0, 100.0, 100.0]},
    ]
    geometry_cases: list[dict[str, Any]] = []
    for item in geo_pairs:
        a = tuple(item["a"])
        b = tuple(item["b"])
        inter = intersection_area(a, b)
        union = box_area(a) + box_area(b) - inter
        iou_val = (inter / union) if union > 0.0 else 0.0
        geometry_cases.append(
            {
                "name": item["name"],
                "a": item["a"],
                "b": item["b"],
                "expected": {
                    "area_a": round(box_area(a), 6),
                    "area_b": round(box_area(b), 6),
                    "intersection": round(inter, 6),
                    "iou": round(iou_val, 6),
                    "ioa_a_in_b": round(ioa(a, b), 6),
                },
            }
        )

    clip_cases_raw = [
        {"bbox": [-10.0, -5.0, 100.0, 200.0], "img_w": 80, "img_h": 150, "min_px": 2.0},
        {"bbox": [10.0, 10.0, 11.0, 50.0], "img_w": 100, "img_h": 100, "min_px": 2.0},
        {"bbox": [5.0, 15.0, 55.0, 95.0], "img_w": 100, "img_h": 100, "min_px": 2.0},
    ]
    clip_cases = [
        {
            **c,
            "expected": (
                list(res)
                if (res := clip_bbox(tuple(c["bbox"]), c["img_w"], c["img_h"], c["min_px"]))
                is not None
                else None
            ),
        }
        for c in clip_cases_raw
    ]

    # 3. Class-wise NMS cases (1:1 nms_detections)
    nms_input = [
        Detection(0, "pakaian_berkerah", 0.90, (10.0, 10.0, 110.0, 110.0)),
        Detection(0, "pakaian_berkerah", 0.75, (14.0, 12.0, 112.0, 112.0)),  # suppressed (same cls)
        Detection(1, "jas_almamater", 0.85, (12.0, 11.0, 110.0, 110.0)),  # kept (diff cls)
        Detection(4, "sepatu", 0.62, (30.0, 300.0, 80.0, 340.0)),
        Detection(4, "sepatu", 0.80, (32.0, 302.0, 82.0, 342.0)),  # higher conf wins
        Detection(4, "sepatu", 0.55, (120.0, 300.0, 170.0, 340.0)),  # disjoint kept
    ]
    nms_out = nms_detections(nms_input, iou_threshold=0.50)
    nms_case = {
        "iou_threshold": 0.50,
        "input": [
            {
                "class_id": d.class_id,
                "class_name": d.class_name,
                "confidence": d.confidence,
                "bbox": list(d.bbox),
            }
            for d in nms_input
        ],
        "expected": [
            {
                "class_id": d.class_id,
                "class_name": d.class_name,
                "confidence": d.confidence,
                "bbox": list(d.bbox),
            }
            for d in nms_out
        ],
    }

    # 4. YOLO ONNX output decoder case ([1, 4+6, 5] multi-class + per-class thresholds)
    yolo_raw = np.zeros((1, 10, 5), dtype=np.float32)
    # Anchor 0: class 0 (pakaian_berkerah) score 0.88 at letterbox (160, 160, 80, 120)
    yolo_raw[0, :, 0] = [160.0, 160.0, 80.0, 120.0, 0.88, 0.05, 0.02, 0.01, 0.01, 0.01]
    # Anchor 1: overlapping class 0 score 0.65 (suppressed by NMS)
    yolo_raw[0, :, 1] = [163.0, 161.0, 80.0, 120.0, 0.65, 0.05, 0.02, 0.01, 0.01, 0.01]
    # Anchor 2: class 4 (sepatu) score 0.42 (>= per-class 0.40, < default 0.45 -> MUST BE KEPT!)
    yolo_raw[0, :, 2] = [160.0, 260.0, 40.0, 20.0, 0.02, 0.01, 0.01, 0.05, 0.42, 0.05]
    # Anchor 3: class 2 (kaos_oblong) score 0.43 (< per-class 0.45 -> MUST BE FILTERED!)
    yolo_raw[0, :, 3] = [100.0, 140.0, 60.0, 80.0, 0.01, 0.01, 0.43, 0.01, 0.01, 0.01]
    # Anchor 4: class 5 (sandal) score 0.51 at border (clamped to image bounds)
    yolo_raw[0, :, 4] = [310.0, 275.0, 40.0, 30.0, 0.01, 0.01, 0.01, 0.01, 0.02, 0.51]

    per_cls_id = {0: 0.45, 1: 0.45, 2: 0.45, 3: 0.45, 4: 0.40, 5: 0.40}
    decoded_boxes, decoded_ok = decode_yolo_onnx_output(
        yolo_raw,
        img_w=640,
        img_h=480,
        scale=0.5,
        pad_x=0,
        pad_y=40,
        conf_threshold=0.45,
        iou_threshold=0.50,
        per_class_thresholds=per_cls_id,
    )
    yolo_decode_case = {
        "dims": list(yolo_raw.shape),
        "raw_flat": [round(float(v), 5) for v in yolo_raw.flatten().tolist()],
        "img_w": 640,
        "img_h": 480,
        "scale": 0.5,
        "pad_x": 0,
        "pad_y": 40,
        "conf_threshold": 0.45,
        "iou_threshold": 0.50,
        "per_class_thresholds": {str(k): v for k, v in per_cls_id.items()},
        "expected_finite": decoded_ok,
        "expected_boxes": decoded_boxes,
    }

    # 5. Association & full-body visibility cases (1:1 association.py)
    persons = [
        PersonBox(track_id=1, bbox=(50.0, 20.0, 250.0, 460.0), confidence=0.95),
        PersonBox(track_id=2, bbox=(320.0, 20.0, 520.0, 460.0), confidence=0.93),
    ]
    assoc_dets = [
        Detection(0, "pakaian_berkerah", 0.85, (80.0, 100.0, 220.0, 240.0)),
        Detection(1, "jas_almamater", 0.90, (340.0, 90.0, 500.0, 260.0)),
        Detection(3, "bawahan_panjang", 0.88, (75.0, 240.0, 225.0, 420.0)),
        Detection(5, "sandal", 0.70, (580.0, 400.0, 620.0, 450.0)),  # unassigned
        # IoA dengan p1 = 15/60 = 0.25 < 0.50 -> unassigned
        Detection(4, "sepatu", 0.77, (235.0, 420.0, 295.0, 455.0)),
    ]
    per_person, unassigned = associate_attributes_to_persons(persons, assoc_dets, min_ioa=0.50)
    association_case = {
        "min_ioa": 0.50,
        "persons": [
            {"track_id": p.track_id, "bbox": list(p.bbox), "confidence": p.confidence}
            for p in persons
        ],
        "detections": [
            {
                "class_id": d.class_id,
                "class_name": d.class_name,
                "confidence": d.confidence,
                "bbox": list(d.bbox),
            }
            for d in assoc_dets
        ],
        "expected_per_person": {
            str(tid): [d.class_name for d in dets] for tid, dets in per_person.items()
        },
        "expected_unassigned": [d.class_name for d in unassigned],
        "visibility_cases": [
            {
                "bbox": [50.0, 20.0, 250.0, 450.0],
                "frame_height": 480,
                "margin_px": 10,
                "expected": is_full_body_visible(
                    (50.0, 20.0, 250.0, 450.0), 480, bottom_edge_margin_px=10
                ),
            },
            {
                "bbox": [50.0, 20.0, 250.0, 470.0],
                "frame_height": 480,
                "margin_px": 10,
                "expected": is_full_body_visible(
                    (50.0, 20.0, 250.0, 470.0), 480, bottom_edge_margin_px=10
                ),
            },
            {
                "bbox": [50.0, 20.0, 250.0, 475.0],
                "frame_height": 480,
                "margin_px": 10,
                "expected": is_full_body_visible(
                    (50.0, 20.0, 250.0, 475.0), 480, bottom_edge_margin_px=10
                ),
            },
            {
                "bbox": [50.0, 20.0, 250.0, 100.0],
                "frame_height": 0,
                "margin_px": 10,
                "expected": is_full_body_visible(
                    (50.0, 20.0, 250.0, 100.0), 0, bottom_edge_margin_px=10
                ),
            },
        ],
    }

    # 6. Rule Engine cases (1:1 rules.py — semua skenario test_rules.py + edge cases)
    rule_specs = [
        {
            "name": "compliant_collared",
            "classes": ["pakaian_berkerah", "bawahan_panjang", "sepatu"],
            "full_body_visible": True,
            "almamater_overrides_tshirt": True,
            "allow_incomplete": True,
        },
        {
            "name": "compliant_almamater_only",
            "classes": ["jas_almamater", "bawahan_panjang", "sepatu"],
            "full_body_visible": True,
            "almamater_overrides_tshirt": True,
            "allow_incomplete": True,
        },
        {
            "name": "compliant_almamater_over_tshirt",
            "classes": ["jas_almamater", "kaos_oblong", "bawahan_panjang", "sepatu"],
            "full_body_visible": True,
            "almamater_overrides_tshirt": True,
            "allow_incomplete": True,
        },
        {
            "name": "violation_tshirt_when_override_disabled",
            "classes": ["jas_almamater", "kaos_oblong", "bawahan_panjang", "sepatu"],
            "full_body_visible": True,
            "almamater_overrides_tshirt": False,
            "allow_incomplete": True,
        },
        {
            "name": "violation_tshirt_no_almamater",
            "classes": ["kaos_oblong", "bawahan_panjang", "sepatu"],
            "full_body_visible": True,
            "almamater_overrides_tshirt": True,
            "allow_incomplete": True,
        },
        {
            "name": "violation_sandal_with_almamater_and_sepatu",
            "classes": ["jas_almamater", "bawahan_panjang", "sandal", "sepatu"],
            "full_body_visible": True,
            "almamater_overrides_tshirt": True,
            "allow_incomplete": True,
        },
        {
            "name": "violation_both_sandal_and_tshirt",
            "classes": ["kaos_oblong", "sandal", "bawahan_panjang"],
            "full_body_visible": True,
            "almamater_overrides_tshirt": True,
            "allow_incomplete": True,
        },
        {
            "name": "belum_lengkap_body_clipped",
            "classes": ["pakaian_berkerah", "bawahan_panjang"],
            "full_body_visible": False,
            "almamater_overrides_tshirt": True,
            "allow_incomplete": True,
        },
        {
            "name": "tidak_sesuai_body_clipped_allow_incomplete_false",
            "classes": ["pakaian_berkerah", "bawahan_panjang"],
            "full_body_visible": False,
            "almamater_overrides_tshirt": True,
            "allow_incomplete": False,
        },
        {
            "name": "tidak_sesuai_missing_all_required",
            "classes": [],
            "full_body_visible": True,
            "almamater_overrides_tshirt": True,
            "allow_incomplete": True,
        },
        {
            "name": "violation_overrides_body_clipped",
            "classes": ["kaos_oblong"],
            "full_body_visible": False,
            "almamater_overrides_tshirt": True,
            "allow_incomplete": True,
        },
    ]
    rule_cases: list[dict[str, Any]] = []
    for spec in rule_specs:
        ev = evaluate_rules(
            spec["classes"],
            full_body_visible=spec["full_body_visible"],
            almamater_overrides_tshirt=spec["almamater_overrides_tshirt"],
            allow_incomplete=spec["allow_incomplete"],
        )
        rule_cases.append(
            {
                **spec,
                "expected": {
                    "status": ev.status,
                    "reason": ev.reason,
                    "active_violations": list(ev.active_violations),
                    "missing_required": list(ev.missing_required),
                    "top_ok": ev.top_ok,
                    "bottom_ok": ev.bottom_ok,
                    "foot_ok": ev.foot_ok,
                },
            }
        )

    # 7. Decision Fusion cases (1:1 fusion.py — 3 mode ablation + veto boundary)
    fusion_specs = [
        {
            "name": "fusion_accepts_compliant",
            "classes": ["pakaian_berkerah", "bawahan_panjang", "sepatu"],
            "prob_sesuai": 0.92,
            "mode": "fusion",
            "classifier_veto_threshold": 0.80,
            "full_body_visible": True,
            "allow_incomplete": True,
        },
        {
            "name": "fusion_vetoes_exact_boundary_020",
            "classes": ["pakaian_berkerah", "bawahan_panjang", "sepatu"],
            "prob_sesuai": 0.20,
            "mode": "fusion",
            "classifier_veto_threshold": 0.80,
            "full_body_visible": True,
            "allow_incomplete": True,
        },
        {
            "name": "fusion_vetoes_strong_rejection",
            "classes": ["pakaian_berkerah", "bawahan_panjang", "sepatu"],
            "prob_sesuai": 0.15,
            "mode": "fusion",
            "classifier_veto_threshold": 0.80,
            "full_body_visible": True,
            "allow_incomplete": True,
        },
        {
            "name": "fusion_hard_violation_overrides_high_prob",
            "classes": ["pakaian_berkerah", "bawahan_panjang", "sandal"],
            "prob_sesuai": 0.99,
            "mode": "fusion",
            "classifier_veto_threshold": 0.80,
            "full_body_visible": True,
            "allow_incomplete": True,
        },
        {
            "name": "fusion_fallback_classifier_none",
            "classes": ["jas_almamater", "bawahan_panjang", "sepatu"],
            "prob_sesuai": None,
            "mode": "fusion",
            "classifier_veto_threshold": 0.80,
            "full_body_visible": True,
            "allow_incomplete": True,
        },
        {
            "name": "fusion_missing_required_passes_rule_status",
            "classes": ["pakaian_berkerah", "bawahan_panjang"],
            "prob_sesuai": 0.95,
            "mode": "fusion",
            "classifier_veto_threshold": 0.80,
            "full_body_visible": False,
            "allow_incomplete": True,
        },
        {
            "name": "rule_only_ignores_low_prob",
            "classes": ["pakaian_berkerah", "bawahan_panjang", "sepatu"],
            "prob_sesuai": 0.05,
            "mode": "rule_only",
            "classifier_veto_threshold": 0.80,
            "full_body_visible": True,
            "allow_incomplete": True,
        },
        {
            "name": "classifier_only_accepts_at_050",
            "classes": ["kaos_oblong"],
            "prob_sesuai": 0.50,
            "mode": "classifier_only",
            "classifier_veto_threshold": 0.80,
            "full_body_visible": True,
            "allow_incomplete": True,
        },
        {
            "name": "classifier_only_rejects_below_050",
            "classes": ["pakaian_berkerah", "bawahan_panjang", "sepatu"],
            "prob_sesuai": 0.20,
            "mode": "classifier_only",
            "classifier_veto_threshold": 0.80,
            "full_body_visible": True,
            "allow_incomplete": True,
        },
        {
            "name": "classifier_only_incomplete_when_clipped",
            "classes": ["pakaian_berkerah", "bawahan_panjang", "sepatu"],
            "prob_sesuai": 0.90,
            "mode": "classifier_only",
            "classifier_veto_threshold": 0.80,
            "full_body_visible": False,
            "allow_incomplete": True,
        },
        {
            "name": "classifier_only_fallback_when_prob_none",
            "classes": ["pakaian_berkerah", "bawahan_panjang", "sepatu"],
            "prob_sesuai": None,
            "mode": "classifier_only",
            "classifier_veto_threshold": 0.80,
            "full_body_visible": True,
            "allow_incomplete": True,
        },
    ]
    fusion_cases: list[dict[str, Any]] = []
    for spec in fusion_specs:
        rev = evaluate_rules(
            spec["classes"],
            full_body_visible=spec["full_body_visible"],
            almamater_overrides_tshirt=True,
            allow_incomplete=spec["allow_incomplete"],
        )
        dec = fuse_decision(
            rev,
            prob_sesuai=spec["prob_sesuai"],
            mode=spec["mode"],
            classifier_veto_threshold=spec["classifier_veto_threshold"],
            full_body_visible=spec["full_body_visible"],
            allow_incomplete=spec["allow_incomplete"],
        )
        fusion_cases.append(
            {
                **spec,
                "expected": {
                    "status": dec.status,
                    "reason": dec.reason,
                    "mode": dec.mode,
                    "rule_status": dec.rule_status,
                    "prob_sesuai": _round_float(dec.prob_sesuai),
                    "prob_tidak_sesuai": _round_float(dec.prob_tidak_sesuai),
                    "active_violations": list(dec.active_violations),
                    "missing_required": list(dec.missing_required),
                },
            }
        )

    # 8. TemporalSmoother sequences (tie-breaker terbaru, tie-breaker non-terbaru, & eviction)
    smoother_specs: list[dict[str, Any]] = [
        {
            "name": "glitch_suppression_and_tie_breakers",
            "window_size": 4,
            "max_stale_frames": 5,
            "steps": [
                {"updates": [[1, "SESUAI"]]},
                {"updates": [[1, "SESUAI"]]},
                {"updates": [[1, "TIDAK SESUAI"]]},
                {"updates": [[1, "TIDAK SESUAI"]]},  # tie 2 vs 2 -> status terbaru menang!
                {"updates": [[1, "BELUM LENGKAP"]]},  # window=[S, TS, TS, BL] -> TS menang (2)
                {"updates": [[1, "SESUAI"]]},  # window=[TS, TS, BL, S] -> TS menang (2)
                # window=[TS, BL, S, BL] -> tie TS(1)? No BL(2) -> BL menang
                {"updates": [[1, "BELUM LENGKAP"]]},
                # window=[BL, S, BL, S] -> tie BL(2) & S(2) -> S terbaru menang
                {"updates": [[1, "SESUAI"]]},
            ],
        },
        {
            "name": "tie_without_latest_and_stale_eviction",
            "window_size": 5,
            "max_stale_frames": 3,
            "steps": [
                {"updates": [[1, "SESUAI"], [2, "TIDAK SESUAI"]]},
                {"updates": [[1, "SESUAI"]]},
                {"updates": [[1, "TIDAK SESUAI"]]},
                {"updates": [[1, "TIDAK SESUAI"]]},
                # window=[S, S, TS, TS, BL] -> seri S & TS, latest=BL bukan seri -> TS menang
                {"updates": [[1, "BELUM LENGKAP"]]},
                # Track 2 terakhir di frame 1; frame 6 (6 - 1 = 5 > max_stale 3) -> evicted
                {"updates": [[2, "SESUAI"]]},
            ],
        },
    ]
    smoother_cases: list[dict[str, Any]] = []
    for spec in smoother_specs:
        sm = TemporalSmoother(
            window_size=spec["window_size"], max_stale_frames=spec["max_stale_frames"]
        )
        expected_steps: list[list[list[Any]]] = []
        for step in spec["steps"]:
            sm.step_frame()
            step_out: list[list[Any]] = []
            for tid, raw_st in step["updates"]:
                st: ComplianceStatus = raw_st
                out = sm.update(int(tid), st)
                step_out.append([int(tid), out])
            expected_steps.append(step_out)
        smoother_cases.append({**spec, "expected_steps": expected_steps})

    return {
        "schema_version": "1.0.0",
        "config": config_snapshot,
        "geometry": geometry_cases,
        "clip_bbox": clip_cases,
        "nms": nms_case,
        "yolo_decode": yolo_decode_case,
        "association": association_case,
        "rules": rule_cases,
        "fusion": fusion_cases,
        "smoothing": smoother_cases,
    }


def write_parity_fixtures(path: Path = FIXTURES_PATH) -> Path:
    """Tulis berkas JSON golden parity fixtures secara deterministik."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_parity_fixtures()
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def test_parity_fixtures_file_is_in_sync_with_python_pipeline() -> None:
    """Pastikan golden fixtures JSON selalu sinkron 100% dengan implementasi Python aktif."""
    assert FIXTURES_PATH.is_file(), (
        f"Fixture tidak ditemukan: {FIXTURES_PATH}. "
        "Jalankan write_parity_fixtures() terlebih dulu."
    )
    stored = json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))
    fresh = build_parity_fixtures()
    assert stored == fresh, (
        "Golden parity fixtures tidak sinkron dengan pipeline Python! "
        "Regenerasi tests/fixtures/pipeline_parity_fixtures.json dan perbarui modul TS."
    )
