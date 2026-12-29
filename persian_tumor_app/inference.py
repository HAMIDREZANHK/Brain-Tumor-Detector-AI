"""
Lightweight CPU ONNX inference engine for brain tumor segmentation & classification.
Zero PyTorch or OpenCV dependency — uses only onnxruntime, numpy, and Pillow.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

CLASS_NAMES_FA: List[str] = [
    "سالم (بدون تومور)",
    "گلیوما (Glioma)",
    "مننژیوما (Meningioma)",
    "تومور هیپوفیز (Pituitary)",
]

CLASS_SHORT_FA: List[str] = [
    "سالم",
    "گلیوما",
    "مننژیوما",
    "هیپوفیز",
]


def get_resource_path(relative_path: str) -> Path:
    """Resolve resource path both in development and inside PyInstaller bundle."""
    if hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / relative_path
    return Path(__file__).resolve().parent / relative_path


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def _binary_contour(mask_bool: np.ndarray, thickness: int = 2) -> np.ndarray:
    """Compute outer/inner contour of a boolean mask using pure NumPy shifts."""
    if not mask_bool.any():
        return np.zeros_like(mask_bool, dtype=bool)
    eroded = mask_bool.copy()
    for _ in range(thickness):
        p = np.pad(eroded, 1, mode="constant", constant_values=False)
        eroded = (
            p[1:-1, 1:-1]
            & p[:-2, 1:-1]
            & p[2:, 1:-1]
            & p[1:-1, :-2]
            & p[1:-1, 2:]
        )
    return mask_bool & (~eroded)


def _apply_colormap(prob_map: np.ndarray) -> np.ndarray:
    """Map [0, 1] float32 array to RGB uint8 turbo/inferno-inspired clinical heatmap."""
    v = np.clip(prob_map, 0.0, 1.0)
    # Dark navy -> teal -> yellow -> bright red
    r = np.clip(np.where(v < 0.5, v * 0.4, (v - 0.5) * 2.0 * 0.8 + 0.2), 0.0, 1.0)
    g = np.clip(np.where(v < 0.5, v * 1.6, (1.0 - v) * 1.6), 0.0, 1.0)
    b = np.clip(np.where(v < 0.4, 0.12 + v * 1.2, np.maximum(0.0, 0.6 - (v - 0.4) * 1.0)), 0.0, 1.0)
    # Enhance high-probability tumor core to vivid red-orange-yellow
    high = np.clip((v - 0.5) * 2.0, 0.0, 1.0)
    r = np.clip(r + high * 0.75, 0.0, 1.0)
    g = np.clip(g * (1.0 - high * 0.45) + high * 0.25, 0.0, 1.0)
    b = np.clip(b * (1.0 - high * 0.85), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


@dataclass
class DetectionResult:
    orig_rgb: np.ndarray            # [H, W, 3] uint8
    prob_map: np.ndarray            # [H, W] float32 in [0, 1]
    cls_probs: np.ndarray           # [4] float32 summing to 1
    pred_cls_id: int                # 0..3
    elapsed_ms: float

    def build_visuals(self, threshold: float = 0.50) -> dict:
        """Render overlay, heatmap, bounding box, and summary metrics for a given threshold."""
        h, w = self.prob_map.shape
        mask_bin = self.prob_map >= threshold
        area_px = int(mask_bin.sum())
        area_pct = (area_px / float(h * w)) * 100.0 if (h * w) > 0 else 0.0
        max_prob = float(self.prob_map.max()) if self.prob_map.size > 0 else 0.0

        # Tumor presence decision: consistent with benchmark noise floor (>15 pixels at 256x256 scale)
        scale_factor = (h * w) / (256.0 * 256.0)
        min_pixels = max(15, int(round(15 * scale_factor)))
        has_tumor_mask = area_px > min_pixels

        # Overlay image
        overlay = self.orig_rgb.astype(np.float32).copy()
        bbox: Optional[Tuple[int, int, int, int]] = None

        if has_tumor_mask:
            # Semi-transparent crimson-orange fill
            alpha = np.clip(self.prob_map * 0.55, 0.25, 0.55)
            tint = np.array([255.0, 56.0, 56.0], dtype=np.float32)
            overlay[mask_bin] = (
                overlay[mask_bin] * (1.0 - alpha[mask_bin, None])
                + tint * alpha[mask_bin, None]
            )
            # Crisp cyan-yellow contour
            thickness = max(2, min(4, int(round(min(h, w) / 180.0))))
            contour = _binary_contour(mask_bin, thickness=thickness)
            overlay[contour] = np.array([0.0, 245.0, 255.0], dtype=np.float32)

            ys, xs = np.where(mask_bin)
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            pad = max(3, int(round(min(h, w) * 0.015)))
            bbox = (max(0, x1 - pad), max(0, y1 - pad), min(w - 1, x2 + pad), min(h - 1, y2 + pad))

        overlay_img = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
        if bbox is not None:
            draw = ImageDraw.Draw(overlay_img)
            line_w = max(2, int(round(min(h, w) / 200.0)))
            draw.rectangle(bbox, outline=(250, 204, 21), width=line_w)

        heatmap_rgb = _apply_colormap(self.prob_map)
        heatmap_img = Image.fromarray(heatmap_rgb)

        # Determine final reported diagnosis
        if has_tumor_mask:
            if self.pred_cls_id == 0:
                # Mask found a tumor region; pick highest non-healthy tumor subtype
                tumor_cls_id = int(np.argmax(self.cls_probs[1:]) + 1)
            else:
                tumor_cls_id = self.pred_cls_id
        else:
            tumor_cls_id = 0 if self.cls_probs[0] >= 0.35 else self.pred_cls_id

        return {
            "has_tumor": has_tumor_mask,
            "tumor_cls_id": tumor_cls_id,
            "tumor_cls_name_fa": CLASS_NAMES_FA[tumor_cls_id],
            "area_px": area_px,
            "area_pct": area_pct,
            "max_prob": max_prob,
            "bbox": bbox,
            "overlay_img": overlay_img,
            "heatmap_img": heatmap_img,
        }


class TumorDetectorEngine:
    """Singleton-friendly ONNX Runtime CPU engine for ResNet34-TransUNet."""

    def __init__(self, model_path: Optional[Path] = None):
        self.model_path = model_path or get_resource_path("models/resnet34_transunet.onnx")
        if not self.model_path.exists():
            raise FileNotFoundError(f"فایل مدل یافت نشد:\n{self.model_path}")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def predict_image(self, image_path: Path, use_tta: bool = True) -> DetectionResult:
        t0 = time.perf_counter()
        pil_orig = Image.open(image_path).convert("RGB")
        orig_w, orig_h = pil_orig.size
        orig_rgb = np.asarray(pil_orig, dtype=np.uint8)

        pil_256 = pil_orig.resize((256, 256), Image.Resampling.BILINEAR)
        arr_256 = np.asarray(pil_256, dtype=np.float32) / 255.0
        inp = np.transpose(arr_256, (2, 0, 1))[None, :, :, :].astype(np.float32)

        mask_logits, cls_logits = self.session.run(None, {self.input_name: inp})
        prob_256 = _sigmoid(mask_logits[0, 0])
        cls_l = cls_logits[0].astype(np.float64)

        if use_tta:
            inp_flip = np.ascontiguousarray(inp[:, :, :, ::-1])
            mask_logits_f, cls_logits_f = self.session.run(None, {self.input_name: inp_flip})
            prob_256_f = _sigmoid(mask_logits_f[0, 0])[:, ::-1]
            prob_256 = 0.5 * (prob_256 + prob_256_f)
            cls_l = 0.5 * (cls_l + cls_logits_f[0].astype(np.float64))

        cls_probs = _softmax(cls_l).astype(np.float32)
        pred_cls_id = int(np.argmax(cls_probs))

        # Resize probability map smoothly to original image resolution
        if (orig_h, orig_w) != (256, 256):
            prob_pil = Image.fromarray(prob_256.astype(np.float32), mode="F")
            prob_resized = prob_pil.resize((orig_w, orig_h), Image.Resampling.BILINEAR)
            prob_map = np.clip(np.asarray(prob_resized, dtype=np.float32), 0.0, 1.0)
        else:
            prob_map = prob_256.astype(np.float32)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DetectionResult(
            orig_rgb=orig_rgb,
            prob_map=prob_map,
            cls_probs=cls_probs,
            pred_cls_id=pred_cls_id,
            elapsed_ms=elapsed_ms,
        )
