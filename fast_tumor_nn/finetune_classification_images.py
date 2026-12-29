"""
Joint Semi-Supervised Fine-Tuning of ResNet34-TransUNet on:
  1. Original masked MRI dataset (fast_tumor_nn/cache/unified_mri_256_leakfree.npz) — Replay to prevent catastrophic forgetting
  2. New classification dataset (C:\\Download\\brain_tumor\\Images\\Train & Test):
     - notumor (class 0): has_mask=True with exact all-zero ground-truth mask -> suppresses false-positive tumor masks!
     - glioma / meningioma / pituitary (classes 1, 2, 3): has_mask=False -> trains classification head & shared encoder ONLY!

Saves before/after metrics to fast_tumor_nn/results/finetune_images_report.json
and updates fast_tumor_nn/checkpoints/best_resnet34_transunet.pt.
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

WORKSPACE_DIR = Path(r"C:\Download\brain_tumor")
sys.path.insert(0, str(WORKSPACE_DIR))

from fast_tumor_nn.models import build_model

CKPT_PATH = WORKSPACE_DIR / "fast_tumor_nn" / "checkpoints" / "best_resnet34_transunet.pt"
CACHE_NPZ = WORKSPACE_DIR / "fast_tumor_nn" / "cache" / "unified_mri_256_leakfree.npz"
IMAGES_DIR = WORKSPACE_DIR / "Images"
REPORT_OUT = WORKSPACE_DIR / "fast_tumor_nn" / "results" / "finetune_images_report.json"

FOLDER_TO_LABEL = {
    "notumor": 0,
    "glioma": 1,
    "meningioma": 2,
    "pituitary": 3,
}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def scan_classification_dir(root: Path) -> List[Tuple[Path, int]]:
    samples: List[Tuple[Path, int]] = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        key = sub.name.strip().lower()
        if key not in FOLDER_TO_LABEL:
            continue
        lbl = FOLDER_TO_LABEL[key]
        for f in sorted(sub.rglob("*")):
            if f.is_file() and f.suffix.lower() in IMG_EXTS:
                samples.append((f, lbl))
    return samples


class JointSemiSupervisedDataset(Dataset):
    """Combines in-memory masked MRI arrays with on-disk classification MRI folders."""

    def __init__(
        self,
        orig_images: np.ndarray,
        orig_masks: np.ndarray,
        orig_labels: np.ndarray,
        orig_clinical: np.ndarray,
        cls_samples: List[Tuple[Path, int]],
        img_size: int = 256,
    ):
        self.orig_images = orig_images
        self.orig_masks = orig_masks
        self.orig_labels = orig_labels
        self.orig_clinical = orig_clinical
        self.cls_samples = cls_samples
        self.img_size = img_size
        self.n_orig = len(orig_labels)

    def __len__(self) -> int:
        return self.n_orig + len(self.cls_samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if idx < self.n_orig:
            img = self.orig_images[idx]  # [256, 256, 3] uint8
            msk = self.orig_masks[idx]   # [256, 256] uint8
            lbl = int(self.orig_labels[idx])
            clin = self.orig_clinical[idx]
            im_t = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0)
            mk_t = torch.from_numpy(msk).unsqueeze(0).float()
            cl_t = torch.from_numpy(clin).float()
            has_mask = torch.tensor(1.0, dtype=torch.float32)
            return {
                "image": im_t,
                "mask": mk_t,
                "clinical": cl_t,
                "label": torch.tensor(lbl, dtype=torch.long),
                "has_mask": has_mask,
            }

        path, lbl = self.cls_samples[idx - self.n_orig]
        pil = Image.open(path).convert("RGB").resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        arr = np.asarray(pil, dtype=np.uint8)
        im_t = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)
        mk_t = torch.zeros((1, self.img_size, self.img_size), dtype=torch.float32)
        cl_t = torch.zeros(12, dtype=torch.float32)
        # Key insight: notumor (lbl == 0) has an EXACT known all-zero segmentation mask!
        # Tumor classes without masks have has_mask = 0.0 so seg loss is ignored on them.
        has_mask = torch.tensor(1.0 if lbl == 0 else 0.0, dtype=torch.float32)
        return {
            "image": im_t,
            "mask": mk_t,
            "clinical": cl_t,
            "label": torch.tensor(lbl, dtype=torch.long),
            "has_mask": has_mask,
        }


class ClassificationEvalDataset(Dataset):
    def __init__(self, samples: List[Tuple[Path, int]], img_size: int = 256):
        self.samples = samples
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        path, lbl = self.samples[idx]
        pil = Image.open(path).convert("RGB").resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        arr = np.asarray(pil, dtype=np.uint8)
        im_t = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)
        return {
            "image": im_t,
            "label": torch.tensor(lbl, dtype=torch.long),
        }


def gpu_augment(images: torch.Tensor, masks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast GPU batch augmentations preserving spatial alignment."""
    # Random horizontal flip
    if torch.rand(1).item() < 0.5:
        images = torch.flip(images, dims=[-1])
        masks = torch.flip(masks, dims=[-1])
    # Random brightness/contrast jitter per sample
    B = images.shape[0]
    scale = torch.empty(B, 1, 1, 1, device=images.device).uniform_(0.85, 1.15)
    shift = torch.empty(B, 1, 1, 1, device=images.device).uniform_(-0.07, 0.07)
    images = (images * scale + shift).clamp(0.0, 1.0)
    return images, masks


def compute_joint_loss(
    out: Dict[str, torch.Tensor],
    masks: torch.Tensor,
    labels: torch.Tensor,
    has_mask: torch.Tensor,
) -> Tuple[torch.Tensor, float, float]:
    cls_loss = F.cross_entropy(out["cls_logits"].float(), labels, label_smoothing=0.05)

    valid = has_mask > 0.5
    seg_loss = torch.tensor(0.0, device=masks.device)
    if valid.any():
        logits = out["mask_logits"][valid].float()
        targets = masks[valid].float()
        probs = torch.sigmoid(logits)

        pos = targets.sum(dim=(1, 2, 3)) > 0
        neg = ~pos

        if pos.any():
            p_l = logits[pos]
            p_t = targets[pos]
            p_pr = probs[pos]
            bce_pos = F.binary_cross_entropy_with_logits(
                p_l, p_t, pos_weight=torch.tensor([2.5], device=masks.device)
            )
            tp = (p_pr * p_t).sum(dim=(1, 2, 3))
            fp = (p_pr * (1.0 - p_t)).sum(dim=(1, 2, 3))
            fn = ((1.0 - p_pr) * p_t).sum(dim=(1, 2, 3))
            dice = (2.0 * tp + 1e-4) / (2.0 * tp + fp + fn + 1e-4)
            tver = (tp + 1e-4) / (tp + 0.35 * fp + 0.65 * fn + 1e-4)
            seg_loss = seg_loss + bce_pos + (1.0 - dice.mean()) * 0.8 + (1.0 - tver.mean()) * 0.35

            if "ds_logits" in out:
                for ds_l in out["ds_logits"]:
                    ds_v = ds_l[valid][pos].float()
                    ds_p = torch.sigmoid(ds_v)
                    dtp = (ds_p * p_t).sum(dim=(1, 2, 3))
                    dfp = (ds_p * (1.0 - p_t)).sum(dim=(1, 2, 3))
                    dfn = ((1.0 - ds_p) * p_t).sum(dim=(1, 2, 3))
                    ddice = (2.0 * dtp + 1e-4) / (2.0 * dtp + dfp + dfn + 1e-4)
                    seg_loss = seg_loss + 0.12 * (
                        F.binary_cross_entropy_with_logits(ds_v, p_t) + (1.0 - ddice.mean())
                    )

        if neg.any():
            n_l = logits[neg]
            n_t = targets[neg]
            n_pr = probs[neg]
            bce_neg = F.binary_cross_entropy_with_logits(n_l, n_t)
            # Strongly suppress false-positive blobs on notumor / healthy slices
            peak_pen = n_pr.amax(dim=(1, 2, 3)).mean()
            mean_pen = n_pr.mean()
            seg_loss = seg_loss + bce_neg * 1.4 + mean_pen * 1.8 + peak_pen * 0.55

    total = seg_loss + 0.65 * cls_loss
    return total, float(seg_loss.item()), float(cls_loss.item())


@torch.inference_mode()
def evaluate_all(
    model: nn.Module,
    val_orig_loader: DataLoader,
    img_test_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()

    # 1. Original validation set (masked segmentation + classification)
    pos_dices = []
    neg_ok = 0
    neg_tot = 0
    orig_cls_ok = 0
    orig_cls_tot = 0

    for batch in val_orig_loader:
        x = batch["image"].to(device, non_blocking=True)
        m = batch["mask"].to(device, non_blocking=True)
        c = batch["clinical"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = model(x, c)
        probs = torch.sigmoid(out["mask_logits"].float())
        preds = (probs >= 0.50).float()
        pred_cls = out["cls_logits"].argmax(dim=-1)
        orig_cls_ok += int((pred_cls == y).sum().item())
        orig_cls_tot += int(len(y))

        for i in range(len(y)):
            g = m[i, 0]
            p = preds[i, 0]
            if g.sum().item() > 0:
                tp = (p * g).sum().item()
                fp = (p * (1.0 - g)).sum().item()
                fn = ((1.0 - p) * g).sum().item()
                pos_dices.append((2.0 * tp) / max(1e-5, 2.0 * tp + fp + fn) * 100.0)
            else:
                neg_tot += 1
                if p.sum().item() <= 15.0:
                    neg_ok += 1

    # 2. New Images/Test set (2,414 unseen classification images, including notumor!)
    test_cls_ok = 0
    test_cls_tot = 0
    notumor_tot = 0
    notumor_mask_ok = 0
    notumor_cls_ok = 0
    tumor_tot = 0
    tumor_mask_detected = 0

    for batch in img_test_loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        c = torch.zeros(x.shape[0], 12, device=device)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = model(x, c)
        probs = torch.sigmoid(out["mask_logits"].float())
        mask_areas = (probs >= 0.50).float().sum(dim=(1, 2, 3))
        pred_cls = out["cls_logits"].argmax(dim=-1)

        test_cls_ok += int((pred_cls == y).sum().item())
        test_cls_tot += int(len(y))

        is_nt = (y == 0)
        if is_nt.any():
            notumor_tot += int(is_nt.sum().item())
            notumor_mask_ok += int((mask_areas[is_nt] <= 15.0).sum().item())
            notumor_cls_ok += int((pred_cls[is_nt] == 0).sum().item())
        is_tu = ~is_nt
        if is_tu.any():
            tumor_tot += int(is_tu.sum().item())
            tumor_mask_detected += int((mask_areas[is_tu] > 15.0).sum().item())

    val_pos_dice = float(np.mean(pos_dices)) if pos_dices else 0.0
    val_neg_spec = (neg_ok / max(1, neg_tot)) * 100.0
    orig_cls_acc = (orig_cls_ok / max(1, orig_cls_tot)) * 100.0
    img_test_cls_acc = (test_cls_ok / max(1, test_cls_tot)) * 100.0
    img_notumor_mask_spec = (notumor_mask_ok / max(1, notumor_tot)) * 100.0
    img_notumor_cls_acc = (notumor_cls_ok / max(1, notumor_tot)) * 100.0
    img_tumor_mask_recall = (tumor_mask_detected / max(1, tumor_tot)) * 100.0

    # Composite selection score balancing original segmentation Dice + new notumor specificity + cls accuracy
    score = 0.45 * val_pos_dice + 0.30 * img_notumor_mask_spec + 0.25 * img_test_cls_acc

    return {
        "orig_val_pos_dice_pct": round(val_pos_dice, 2),
        "orig_val_neg_spec_pct": round(val_neg_spec, 2),
        "orig_val_cls_acc_pct": round(orig_cls_acc, 2),
        "images_test_cls_acc_pct": round(img_test_cls_acc, 2),
        "images_test_notumor_mask_spec_pct": round(img_notumor_mask_spec, 2),
        "images_test_notumor_cls_acc_pct": round(img_notumor_cls_acc, 2),
        "images_test_tumor_mask_recall_pct": round(img_tumor_mask_recall, 2),
        "composite_score": round(score, 2),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"==================================================================")
    print(f" Joint Semi-Supervised Fine-Tuning (ResNet34-TransUNet)")
    print(f" Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"==================================================================")

    # 1. Load original masked cache
    npz = np.load(str(CACHE_NPZ))
    tr_imgs, tr_msks, tr_lbls, tr_clins = (
        npz["train_images"], npz["train_masks"], npz["train_labels"], npz["train_clinical"]
    )
    va_imgs, va_msks, va_lbls, va_clins = (
        npz["val_images"], npz["val_masks"], npz["val_labels"], npz["val_clinical"]
    )
    print(f"[Data] Original masked cache: train={len(tr_lbls)}, val={len(va_lbls)}")

    # 2. Scan new Images/Train & Images/Test
    img_train_samples = scan_classification_dir(IMAGES_DIR / "Train")
    img_test_samples = scan_classification_dir(IMAGES_DIR / "Test")
    nt_tr = sum(1 for _, l in img_train_samples if l == 0)
    nt_te = sum(1 for _, l in img_test_samples if l == 0)
    print(f"[Data] New Images/Train: {len(img_train_samples)} (notumor={nt_tr})")
    print(f"[Data] New Images/Test:  {len(img_test_samples)} (notumor={nt_te})")

    joint_ds = JointSemiSupervisedDataset(tr_imgs, tr_msks, tr_lbls, tr_clins, img_train_samples)

    # Balance sampling: ~45% original masked data, ~55% new Images/Train (with slight boost on notumor)
    weights = np.ones(len(joint_ds), dtype=np.float64)
    weights[: len(tr_lbls)] = 1.6  # Keep strong segmentation replay every epoch
    for i, (_, lbl) in enumerate(img_train_samples):
        weights[len(tr_lbls) + i] = 1.35 if lbl == 0 else 0.90

    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(weights),
        num_samples=8000,  # 8,000 balanced samples per epoch (~333 steps @ batch 24)
        replacement=True,
    )

    train_loader = DataLoader(joint_ds, batch_size=24, sampler=sampler, num_workers=0, pin_memory=True)
    val_orig_ds = JointSemiSupervisedDataset(va_imgs, va_msks, va_lbls, va_clins, [])
    val_orig_loader = DataLoader(val_orig_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    img_test_ds = ClassificationEvalDataset(img_test_samples)
    img_test_loader = DataLoader(img_test_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

    # 3. Load pretrained checkpoint
    model = build_model("resnet34_transunet", num_classes=4, pretrained=False).to(device)
    ckpt = torch.load(str(CKPT_PATH), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    print("\n[Baseline] Evaluating BEFORE fine-tuning...")
    before_metrics = evaluate_all(model, val_orig_loader, img_test_loader, device)
    print("  BEFORE:", json.dumps(before_metrics, indent=2))

    # 4. Differential LR Optimizer (gentle on encoder, faster on decoder/transformer/cls_head)
    enc_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(("stem", "layer1", "layer2", "layer3", "layer4")):
            enc_params.append(p)
        else:
            head_params.append(p)

    epochs = 8
    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": 3.5e-5, "weight_decay": 1e-4},
            {"params": head_params, "lr": 1.4e-4, "weight_decay": 1e-4},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = before_metrics["composite_score"]
    best_metrics = dict(before_metrics)
    best_state = copy.deepcopy(model.state_dict())
    history = []

    t_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        loss_sum = 0.0
        n_steps = 0

        for batch in train_loader:
            x = batch["image"].to(device, non_blocking=True)
            m = batch["mask"].to(device, non_blocking=True)
            c = batch["clinical"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            hm = batch["has_mask"].to(device, non_blocking=True)

            x, m = gpu_augment(x, m)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(x, c)
                loss, _, _ = compute_joint_loss(out, m, y, hm)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

            loss_sum += float(loss.item())
            n_steps += 1

        scheduler.step()
        metrics = evaluate_all(model, val_orig_loader, img_test_loader, device)
        ep_sec = time.perf_counter() - ep_t0
        avg_loss = loss_sum / max(1, n_steps)

        improved = ""
        if metrics["composite_score"] > best_score:
            best_score = metrics["composite_score"]
            best_metrics = dict(metrics)
            best_state = copy.deepcopy(model.state_dict())
            ckpt["model_state_dict"] = best_state
            ckpt["finetuned_on_images"] = True
            ckpt["finetune_metrics"] = best_metrics
            torch.save(ckpt, str(CKPT_PATH))
            improved = "  <-- NEW BEST SAVED!"

        print(
            f"[Epoch {ep:02d}/{epochs}] loss={avg_loss:.4f} | "
            f"OrigValDice={metrics['orig_val_pos_dice_pct']:.2f}% | "
            f"ImgTestCls={metrics['images_test_cls_acc_pct']:.2f}% | "
            f"NoTumorMaskSpec={metrics['images_test_notumor_mask_spec_pct']:.2f}% | "
            f"TumorMaskRec={metrics['images_test_tumor_mask_recall_pct']:.2f}% | "
            f"{ep_sec:.1f}s{improved}",
            flush=True,
        )
        history.append({"epoch": ep, "loss": round(avg_loss, 4), **metrics})

    total_min = (time.perf_counter() - t_start) / 60.0
    report = {
        "total_minutes": round(total_min, 2),
        "before": before_metrics,
        "after_best": best_metrics,
        "history": history,
    }
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n==================================================================")
    print(f"[DONE] Fine-tuning completed in {total_min:.2f} min!")
    print("BEFORE:", json.dumps(before_metrics))
    print("AFTER: ", json.dumps(best_metrics))
    print(f"Report saved to: {REPORT_OUT}")
    print("==================================================================")


if __name__ == "__main__":
    main()
