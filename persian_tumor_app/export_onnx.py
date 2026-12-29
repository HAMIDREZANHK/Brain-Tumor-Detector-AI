"""
Export trained ResNet34-TransUNet PyTorch checkpoint to a single standalone ONNX file
and verify numerical parity between PyTorch and ONNX Runtime.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

WORKSPACE_DIR = Path(r"C:\Download\brain_tumor")
sys.path.insert(0, str(WORKSPACE_DIR))

from fast_tumor_nn.models import build_model

CKPT_PATH = WORKSPACE_DIR / "fast_tumor_nn" / "checkpoints" / "best_resnet34_transunet.pt"
OUT_DIR = WORKSPACE_DIR / "persian_tumor_app" / "models"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ONNX_PATH = OUT_DIR / "resnet34_transunet.onnx"


class InferenceWrapper(nn.Module):
    """Single-input wrapper returning (mask_logits, cls_logits) with zero clinical vector."""

    def __init__(self, core_model: nn.Module):
        super().__init__()
        self.core = core_model

    def forward(self, x: torch.Tensor):
        clin = torch.zeros(x.shape[0], 12, device=x.device, dtype=x.dtype)
        out = self.core(x, clin)
        return out["mask_logits"], out["cls_logits"]


def main():
    print(f"[1/4] Loading checkpoint: {CKPT_PATH}")
    model = build_model("resnet34_transunet", num_classes=4, pretrained=False)
    ckpt = torch.load(str(CKPT_PATH), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    wrapper = InferenceWrapper(model).eval()
    dummy = torch.randn(1, 3, 256, 256, dtype=torch.float32)

    print(f"[2/4] Exporting ONNX to: {ONNX_PATH}")
    # Use legacy exporter (dynamo=False) if available for maximum compatibility & single-file output
    export_kwargs = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["mask_logits", "cls_logits"],
        dynamic_axes={
            "image": {0: "batch"},
            "mask_logits": {0: "batch"},
            "cls_logits": {0: "batch"},
        },
    )
    try:
        torch.onnx.export(wrapper, (dummy,), str(ONNX_PATH), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, (dummy,), str(ONNX_PATH), **export_kwargs)

    # Ensure all weights are embedded in a single .onnx file (no external .data sidecar)
    onnx_model = onnx.load(str(ONNX_PATH))
    onnx.checker.check_model(onnx_model)
    onnx.save_model(onnx_model, str(ONNX_PATH), save_as_external_data=False)
    size_mb = ONNX_PATH.stat().st_size / (1024 * 1024)
    print(f"[3/4] ONNX validated successfully! Size: {size_mb:.2f} MB")

    # Verify numerical parity
    print("[4/4] Verifying PyTorch vs ONNX Runtime numerical parity...")
    with torch.inference_mode():
        pt_mask, pt_cls = wrapper(dummy)
        pt_mask_np = pt_mask.numpy()
        pt_cls_np = pt_cls.numpy()

    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    ort_mask_np, ort_cls_np = sess.run(None, {"image": dummy.numpy()})

    mask_diff = float(np.max(np.abs(pt_mask_np - ort_mask_np)))
    cls_diff = float(np.max(np.abs(pt_cls_np - ort_cls_np)))
    print(f"      Max abs diff (mask_logits): {mask_diff:.6f}")
    print(f"      Max abs diff (cls_logits):  {cls_diff:.6f}")
    assert mask_diff < 1e-3, f"Mask diff too large: {mask_diff}"
    assert cls_diff < 1e-3, f"Cls diff too large: {cls_diff}"
    print("[OK] Export and parity verification passed!")


if __name__ == "__main__":
    main()
