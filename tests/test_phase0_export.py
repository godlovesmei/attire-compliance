"""Unit test untuk modul ekspor ONNX, wrapper normalisasi, dan decoder YOLO Phase 0."""

from __future__ import annotations

import numpy as np
import torch
from onnx import TensorProto, helper
from torch import nn

from attire_compliance.export.onnx_export import EfficientNetV2WebWrapper
from attire_compliance.export.parity import decode_yolo_onnx_output, letterbox_bgr_to_nchw
from attire_compliance.export.quantize import _find_sensitive_classifier_nodes


class _DummyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(3, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.pool(x).flatten(1)
        return self.fc(feat)


def test_classifier_web_wrapper_bakes_normalization_and_softmax() -> None:
    torch.manual_seed(0)
    backbone = _DummyBackbone().eval()
    mean = (0.5, 0.5, 0.5)
    std = (0.5, 0.5, 0.5)
    wrapper = EfficientNetV2WebWrapper(backbone, mean=mean, std=std).eval()

    x = torch.rand((1, 3, 32, 32), dtype=torch.float32)
    with torch.inference_mode():
        wrapped_probs = wrapper(x)
        manual_norm = (x - 0.5) / 0.5
        manual_probs = torch.softmax(backbone(manual_norm), dim=-1)

    assert wrapped_probs.shape == (1, 2)
    assert torch.allclose(wrapped_probs, manual_probs, atol=1e-6)
    assert torch.allclose(wrapped_probs.sum(dim=-1), torch.ones(1), atol=1e-6)


def test_find_sensitive_classifier_nodes_detects_norm_head_and_softmax() -> None:
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 224, 224])
    y = helper.make_tensor_value_info("probs", TensorProto.FLOAT, [1, 2])
    n_sub = helper.make_node("Sub", ["images", "mean"], ["x1"], name="norm_sub")
    n_div = helper.make_node("Div", ["x1", "std"], ["x2"], name="norm_div")
    n_conv = helper.make_node("Conv", ["x2", "w"], ["feat"], name="body_conv")
    n_gemm = helper.make_node("Gemm", ["feat", "fc_w", "fc_b"], ["logits"], name="head_gemm")
    n_sm = helper.make_node("Softmax", ["logits"], ["probs"], name="tail_softmax")
    graph = helper.make_graph([n_sub, n_div, n_conv, n_gemm, n_sm], "test", [x], [y])
    model = helper.make_model(graph)

    excluded = _find_sensitive_classifier_nodes(model, exclude_head_linear=True)
    assert "norm_sub" in excluded
    assert "norm_div" in excluded
    assert "head_gemm" in excluded
    assert "tail_softmax" in excluded
    assert "body_conv" not in excluded


def test_letterbox_and_yolo_decoder_maps_coordinates_cleanly() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    tensor, scale, pad_x, pad_y = letterbox_bgr_to_nchw(frame, imgsz=320)
    assert tensor.shape == (1, 3, 320, 320)
    assert tensor.dtype == np.float32
    assert scale == 0.5
    assert pad_x == 0
    assert pad_y == 40  # (320 - 240) // 2

    # Buat output YOLO sintetis [1, 4+2, 2] dengan 2 box overlap di kelas 0
    raw = np.zeros((1, 6, 2), dtype=np.float32)
    # Anchor 0: box di koordinat letterbox (cx=160, cy=160, w=80, h=120), score cls 0 = 0.90
    raw[0, :, 0] = [160.0, 160.0, 80.0, 120.0, 0.90, 0.10]
    # Anchor 1: box hampir sama (harus di-suppress NMS), score cls 0 = 0.70
    raw[0, :, 1] = [162.0, 161.0, 80.0, 120.0, 0.70, 0.05]

    boxes, finite_ok = decode_yolo_onnx_output(
        raw,
        img_w=640,
        img_h=480,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        conf_threshold=0.50,
        iou_threshold=0.50,
    )
    assert finite_ok is True
    assert len(boxes) == 1
    assert boxes[0]["class_id"] == 0
    # x1=(120-0)/0.5=240, y1=(100-40)/0.5=120, x2=(200-0)/0.5=400, y2=(220-40)/0.5=360
    assert boxes[0]["bbox"] == [240.0, 120.0, 400.0, 360.0]

    # Cek deteksi NaN
    raw_nan = raw.copy()
    raw_nan[0, 4, 0] = np.nan
    boxes_nan, finite_nan = decode_yolo_onnx_output(
        raw_nan,
        img_w=640,
        img_h=480,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        conf_threshold=0.50,
    )
    assert finite_nan is False
    assert boxes_nan == []
