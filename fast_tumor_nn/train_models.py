"""
fast_tumor_nn/train_models.py
=============================
High-accuracy, fast medical segmentation training engine with:
  - Hybrid BCE + Soft Dice + Tversky + Boundary Edge Loss + Deep Supervision + 4-Class Aux Loss
  - Differential Learning Rates (pretrained encoder vs decoder)
  - Linear Warmup + Cosine Annealing LR
  - Mixed Precision (AMP) + Weight EMA (decay=0.995)
  - Strict patient-disjoint Train / Val splits (Zero Test Leakage)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

WORKSPACE_DIR = Path(r"C:\Download\brain_tumor")
sys.path.insert(0, str(WORKSPACE_DIR))

from fast_tumor_nn.data_pipeline import (
    SPLIT_CACHE_NPZ,
    UnifiedBrainTumorDataset,
    build_unified_dataset_cache,
)
from fast_tumor_nn.models import build_model

CKPT_DIR = WORKSPACE_DIR / "fast_tumor_nn" / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


class ModelEMA:
    """Exponential Moving Average of model weights for smoother, higher-Dice convergence."""
    def __init__(self, model: nn.Module, decay: float = 0.992):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / 200.0))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


class MedicalSegmentationLoss(nn.Module):
    """
    Composite medical tumor segmentation loss:
      - Pixel-wise BCE (calibrated probabilities across both tumor and healthy slices)
      - Batch+Sample Soft Dice Loss on positive slices (handles small pituitary/glioma tumors)
      - Tversky Loss (alpha=0.35, beta=0.65) for boundary recall
      - Negative-slice false-positive penalty for high healthy-brain specificity
      - Boundary gradient consistency loss
    """
    def __init__(self, smooth: float = 1e-4):
        super().__init__()
        self.smooth = smooth
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def _edge_map(self, t: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(t, self.kx, padding=1)
        gy = F.conv2d(t, self.ky, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def seg_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        targets_f = targets.float()
        probs = torch.sigmoid(logits_f)

        # 1. Calibrated BCE across all pixels (slight pos_weight for small tumors)
        pos_w = torch.tensor([2.5], device=logits.device, dtype=torch.float32)
        bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, pos_weight=pos_w)

        has_tumor = (targets_f.sum(dim=(1, 2, 3)) > 0)
        loss_pos = torch.tensor(0.0, device=logits.device)
        if has_tumor.any():
            p = probs[has_tumor]
            t = targets_f[has_tumor]
            tp = (p * t).sum(dim=(1, 2, 3))
            fp = (p * (1.0 - t)).sum(dim=(1, 2, 3))
            fn = ((1.0 - p) * t).sum(dim=(1, 2, 3))

            dice = (2.0 * tp + self.smooth) / (2.0 * tp + fp + fn + self.smooth)
            tversky = (tp + self.smooth) / (tp + 0.35 * fp + 0.65 * fn + self.smooth)
            # Also global batch dice for stability on tiny tumors
            tp_g = tp.sum()
            fp_g = fp.sum()
            fn_g = fn.sum()
            dice_g = (2.0 * tp_g + self.smooth) / (2.0 * tp_g + fp_g + fn_g + self.smooth)

            # Edge boundary loss
            p_edge = self._edge_map(p)
            t_edge = self._edge_map(t)
            edge_l1 = F.l1_loss(p_edge, t_edge)

            loss_pos = (1.0 - dice.mean()) * 0.55 + (1.0 - dice_g) * 0.25 + (1.0 - tversky.mean()) * 0.35 + edge_l1 * 0.15

        loss_neg = torch.tensor(0.0, device=logits.device)
        if (~has_tumor).any():
            p_neg = probs[~has_tumor]
            # Penalize both mean activation and max spurious peak on non-tumor slices
            peak = p_neg.amax(dim=(1, 2, 3))
            loss_neg = p_neg.mean() * 2.0 + peak.mean() * 0.20

        return bce * 0.45 + loss_pos + loss_neg

    def forward(self, out: Dict[str, torch.Tensor], masks: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        loss = self.seg_loss(out["mask_logits"], masks)
        if "ds_logits" in out:
            ds_loss = sum(self.seg_loss(dl, masks) for dl in out["ds_logits"]) / len(out["ds_logits"])
            loss = loss + 0.25 * ds_loss
        if "cls_logits" in out:
            cls_loss = F.cross_entropy(out["cls_logits"].float(), labels, label_smoothing=0.05)
            loss = loss + 0.15 * cls_loss
        return loss


@torch.no_grad()
def evaluate_val(model: nn.Module, loader: DataLoader, device: torch.device, thresh: float = 0.50) -> Dict[str, float]:
    model.eval()
    pos_dices, pos_ious, pos_sens = [], [], []
    neg_total, neg_correct = 0, 0
    cls_correct, cls_total = 0, 0

    for b in loader:
        ims = b["image"].to(device, non_blocking=True)
        msks = b["mask"].to(device, non_blocking=True)
        clins = b["clinical"].to(device, non_blocking=True)
        lbls = b["label"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda"):
            out = model(ims, clins)

        probs = torch.sigmoid(out["mask_logits"].float())
        preds = (probs >= thresh).float()

        cls_pred = out["cls_logits"].argmax(dim=-1)
        cls_correct += int((cls_pred == lbls).sum().item())
        cls_total += int(lbls.numel())

        for p, t in zip(preds, msks):
            t_sum = float(t.sum().item())
            p_sum = float(p.sum().item())
            if t_sum > 0:
                tp = float((p * t).sum().item())
                fp = p_sum - tp
                fn = t_sum - tp
                pos_dices.append((2.0 * tp) / max(1e-5, 2.0 * tp + fp + fn) * 100.0)
                pos_ious.append(tp / max(1e-5, tp + fp + fn) * 100.0)
                pos_sens.append(tp / max(1e-5, tp + fn) * 100.0)
            else:
                neg_total += 1
                if p_sum <= 15.0:  # <=15px noise floor or exact 0
                    neg_correct += 1

    mean_dice = float(np.mean(pos_dices)) if pos_dices else 0.0
    mean_iou = float(np.mean(pos_ious)) if pos_ious else 0.0
    mean_sens = float(np.mean(pos_sens)) if pos_sens else 0.0
    neg_spec = float(neg_correct / max(1, neg_total) * 100.0)
    cls_acc = float(cls_correct / max(1, cls_total) * 100.0)
    composite = mean_dice * 0.80 + neg_spec * 0.20
    return {
        "val_dice": round(mean_dice, 2),
        "val_iou": round(mean_iou, 2),
        "val_sens": round(mean_sens, 2),
        "val_neg_spec": round(neg_spec, 2),
        "val_cls_acc": round(cls_acc, 2),
        "composite": round(composite, 2),
    }


def make_optimizer(model: nn.Module, arch: str, base_lr: float) -> torch.optim.Optimizer:
    pretrained_prefixes = ("s1", "s2", "s3", "s4", "s5", "stem", "layer1", "layer2", "layer3", "layer4")
    if arch in ("efficientnet_cbam", "resnet34_transunet"):
        enc_params, dec_params = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith(pretrained_prefixes):
                enc_params.append(p)
            else:
                dec_params.append(p)
        return torch.optim.AdamW(
            [
                {"params": enc_params, "lr": base_lr * 0.35},
                {"params": dec_params, "lr": base_lr},
            ],
            weight_decay=1e-4,
        )
    return torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)


@torch.no_grad()
def gpu_augment_batch(
    ims: torch.Tensor,
    msks: torch.Tensor,
    clins: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ultra-fast GPU-vectorized MRI augmentations (~0.3 ms/batch on RTX 3060)."""
    B, C, H, W = ims.shape
    dev = ims.device

    # 1. Random per-sample horizontal & vertical flips
    fh = torch.rand(B, device=dev) < 0.5
    if fh.any():
        ims[fh] = torch.flip(ims[fh], dims=[-1])
        msks[fh] = torch.flip(msks[fh], dims=[-1])
    fv = torch.rand(B, device=dev) < 0.5
    if fv.any():
        ims[fv] = torch.flip(ims[fv], dims=[-2])
        msks[fv] = torch.flip(msks[fv], dims=[-2])

    # 2. Random per-sample affine (rotation +/-22 deg, scale 0.85..1.15, shift +/-8%)
    angles = (torch.rand(B, device=dev) * 44.0 - 22.0) * (math.pi / 180.0)
    # 25% of samples keep identity spatial transform
    no_aff = torch.rand(B, device=dev) < 0.25
    angles[no_aff] = 0.0
    scales = torch.empty(B, device=dev).uniform_(0.85, 1.15)
    scales[no_aff] = 1.0
    tx = torch.empty(B, device=dev).uniform_(-0.08, 0.08)
    ty = torch.empty(B, device=dev).uniform_(-0.08, 0.08)
    tx[no_aff] = 0.0
    ty[no_aff] = 0.0

    ca = torch.cos(angles) / scales
    sa = torch.sin(angles) / scales
    theta = torch.zeros(B, 2, 3, device=dev, dtype=torch.float32)
    theta[:, 0, 0] = ca
    theta[:, 0, 1] = -sa
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sa
    theta[:, 1, 1] = ca
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, ims.size(), align_corners=False)
    ims = F.grid_sample(ims, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    msks = (F.grid_sample(msks, grid, mode="nearest", padding_mode="zeros", align_corners=False) > 0.5).float()

    # 3. MRI gamma / contrast / brightness / Gaussian noise jitter
    gamma = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.78, 1.28)
    apply_g = (torch.rand(B, 1, 1, 1, device=dev) < 0.6).float()
    ims = torch.where(apply_g > 0.5, ims.clamp(1e-5, 1.0).pow(gamma), ims)

    alpha = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.85, 1.15)
    beta = torch.empty(B, 1, 1, 1, device=dev).uniform_(-0.06, 0.06)
    ims = (ims * alpha + beta).clamp(0.0, 1.0)

    noise_mask = (torch.rand(B, 1, 1, 1, device=dev) < 0.25).float()
    ims = (ims + noise_mask * torch.randn_like(ims) * 0.02).clamp(0.0, 1.0)

    # 4. Random modality grayscale dropout (15%) & clinical dropout (35%)
    gray_drop = (torch.rand(B, 1, 1, 1, device=dev) < 0.15).float()
    if gray_drop.any():
        gray = ims.mean(dim=1, keepdim=True).expand_as(ims)
        ims = torch.where(gray_drop > 0.5, gray, ims)
    clin_drop = (torch.rand(B, 1, device=dev) < 0.35).float()
    clins = clins * (1.0 - clin_drop)

    return ims, msks, clins


def train_one_architecture(
    arch: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 32,
    base_lr: float = 1e-3,
) -> Dict:
    print("\n" + "=" * 80)
    print(f" TRAINING ARCHITECTURE: {arch.upper()} | Epochs={epochs} | Base LR={base_lr}")
    print("=" * 80)

    torch.manual_seed(42)
    np.random.seed(42)
    model = build_model(arch, num_classes=4, pretrained=True).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"[*] Parameters: {params:,} ({params/1e6:.2f}M)")

    criterion = MedicalSegmentationLoss().to(device)
    optimizer = make_optimizer(model, arch, base_lr)
    scaler = torch.amp.GradScaler("cuda")
    ema = ModelEMA(model, decay=0.992)

    warmup_epochs = 2
    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        prog = (ep - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_score = -1.0
    best_metrics = {}
    history = []
    ckpt_path = CKPT_DIR / f"best_{arch}.pt"
    t_start = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        ep_t0 = time.time()
        running_loss = 0.0
        n_batches = 0

        for b in train_loader:
            ims = b["image"].to(device, non_blocking=True)
            msks = b["mask"].to(device, non_blocking=True)
            clins = b["clinical"].to(device, non_blocking=True)
            lbls = b["label"].to(device, non_blocking=True)
            ims, msks, clins = gpu_augment_batch(ims, msks, clins)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                out = model(ims, clins)
                loss = criterion(out, msks, lbls)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = running_loss / max(1, n_batches)

        # Evaluate EMA model every epoch (fast: ~1.5s)
        eval_model = ema.ema if ep >= 5 else model
        metrics = evaluate_val(eval_model, val_loader, device, thresh=0.50)
        ep_sec = time.time() - ep_t0

        row = {"epoch": ep, "loss": round(avg_loss, 4), "sec": round(ep_sec, 1), **metrics}
        history.append(row)

        marker = ""
        if metrics["composite"] > best_score:
            best_score = metrics["composite"]
            best_metrics = dict(metrics)
            best_metrics["best_epoch"] = ep
            torch.save(
                {
                    "arch": arch,
                    "model_state_dict": eval_model.state_dict(),
                    "params": params,
                    "best_metrics": best_metrics,
                },
                str(ckpt_path),
            )
            marker = "  <-- BEST"

        if ep <= 3 or ep % 2 == 0 or ep == epochs or marker:
            print(
                f"  Ep {ep:02d}/{epochs} | loss={avg_loss:.4f} | "
                f"Val Dice={metrics['val_dice']:5.2f}% | IoU={metrics['val_iou']:5.2f}% | "
                f"NegSpec={metrics['val_neg_spec']:5.1f}% | ClsAcc={metrics['val_cls_acc']:5.1f}% | "
                f"{ep_sec:.1f}s{marker}",
                flush=True,
            )

    total_sec = time.time() - t_start
    summary = {
        "arch": arch,
        "params": params,
        "train_seconds": round(total_sec, 1),
        "checkpoint": str(ckpt_path),
        "best_val_metrics": best_metrics,
        "history": history,
    }
    (CKPT_DIR / f"history_{arch}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[+] Finished {arch} in {total_sec:.1f}s | Best Val Dice={best_metrics['val_dice']}% (Ep {best_metrics['best_epoch']})")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--archs",
        nargs="+",
        default=["efficientnet_cbam", "resnet34_transunet", "nnunet_resse", "attention_unetpp"],
    )
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"[*] Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    npz_path, meta = build_unified_dataset_cache(img_size=256, force=False)
    data = np.load(str(npz_path))

    train_ds = UnifiedBrainTumorDataset(
        data["train_images"], data["train_masks"], data["train_labels"], data["train_clinical"], is_train=True
    )
    val_ds = UnifiedBrainTumorDataset(
        data["val_images"], data["val_masks"], data["val_labels"], data["val_clinical"], is_train=False
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    all_summaries = {}
    for arch in args.archs:
        lr = 8e-4 if arch in ("efficientnet_cbam", "resnet34_transunet") else 1.2e-3
        all_summaries[arch] = train_one_architecture(
            arch, train_loader, val_loader, device, epochs=args.epochs, base_lr=lr
        )

    out_path = CKPT_DIR / "training_summary_all.json"
    out_path.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    print(f"\n[*] All training runs complete! Summary saved to {out_path}")


if __name__ == "__main__":
    main()
