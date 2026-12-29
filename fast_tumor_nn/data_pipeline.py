"""
fast_tumor_nn/data_pipeline.py
==============================
Strictly leak-free multi-dataset preprocessing & augmentation pipeline for:
  - Figshare Brain Tumor MRI (Cheng et al.): 188 train patients (2,522 slices) | 45 held-out test patients (542 slices)
  - TCGA-LGG MRI Segmentation + Clinical CSV: 88 train patients | 22 held-out unseen test patients (with full 3D stacks)
  - IXI Healthy Brain Controls: 240 train controls | 60 held-out test controls

Class mapping (4-class unified):
  0 = Healthy / No Tumor
  1 = Glioma (Figshare Glioma + TCGA-LGG positive slices)
  2 = Meningioma (Figshare)
  3 = Pituitary (Figshare)
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import polars as pl
from PIL import Image
import torch
from torch.utils.data import Dataset

WORKSPACE_DIR = Path(r"C:\Download\brain_tumor")
FIGSHARE_DIR = WORKSPACE_DIR / "figshare_brain_tumor"
LGG_ZIP = WORKSPACE_DIR / "lgg_mri_segmentation" / "Brain-MRI-LGG-Segmentation.zip"
MULTIMODAL_256 = WORKSPACE_DIR / "cache_v8_multimodal" / "brain_tumor_multimodal_256px.npz"
CACHE_DIR = WORKSPACE_DIR / "fast_tumor_nn" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SPLIT_CACHE_NPZ = CACHE_DIR / "unified_mri_256_leakfree.npz"
SPLIT_META_JSON = CACHE_DIR / "unified_split_meta.json"

FIGSHARE_LABEL_MAP = {"glioma": 1, "meningioma": 2, "pituitary": 3}


def _parse_lgg_clinical_map(z: zipfile.ZipFile) -> Dict[str, np.ndarray]:
    """Parse TCGA-LGG clinical/genomic data.csv into a normalized 12-dim vector per patient."""
    raw = z.read("kaggle_3m/data.csv")
    df = pl.read_csv(io.BytesIO(raw))
    cols = [
        "RNASeqCluster", "MethylationCluster", "miRNACluster", "CNCluster",
        "RPPACluster", "OncosignCluster", "COCCluster", "histological_type",
        "neoplasm_histologic_grade", "laterality", "gender", "age_at_initial_pathologic",
    ]
    # Compute column min/max for safe normalization
    stats = {}
    for c in cols:
        vals = df[c].cast(pl.Float64, strict=False).drop_nulls()
        mn = float(vals.min()) if len(vals) else 0.0
        mx = float(vals.max()) if len(vals) else 1.0
        stats[c] = (mn, mx if mx > mn else mn + 1.0)

    clin_map: Dict[str, np.ndarray] = {}
    for row in df.iter_rows(named=True):
        pid_short = str(row["Patient"]).strip()  # e.g. TCGA_CS_4941
        vec = np.zeros(12, dtype=np.float32)
        for i, c in enumerate(cols):
            v = row.get(c, None)
            if v is not None and str(v) not in ("", "NA", "null", "None"):
                try:
                    fv = float(v)
                    mn, mx = stats[c]
                    vec[i] = np.clip((fv - mn) / (mx - mn), 0.0, 1.0)
                except ValueError:
                    vec[i] = 0.0
        clin_map[pid_short] = vec
    return clin_map


def build_unified_dataset_cache(img_size: int = 256, force: bool = False) -> Tuple[Path, Dict]:
    """
    Build and cache strictly patient-disjoint Train / Val / Test splits across
    Figshare + TCGA-LGG + IXI Healthy Controls.
    """
    if SPLIT_CACHE_NPZ.exists() and SPLIT_META_JSON.exists() and not force:
        meta = json.loads(SPLIT_META_JSON.read_text(encoding="utf-8"))
        return SPLIT_CACHE_NPZ, meta

    print("[Data] Building strictly leak-free unified multi-dataset cache (256x256)...")
    rng = np.random.RandomState(42)

    train_imgs, train_msks, train_lbls, train_clins, train_srcs = [], [], [], [], []
    val_imgs, val_msks, val_lbls, val_clins, val_srcs = [], [], [], [], []

    # ------------------------------------------------------------------
    # 1. Figshare Train Parquets (188 unique patients, 2,522 slices)
    #    Note: test-00000-of-00001.parquet (45 patients, 542 slices) is NEVER loaded here!
    # ------------------------------------------------------------------
    dfs = [pl.read_parquet(FIGSHARE_DIR / f"train-0000{i}-of-00003.parquet") for i in range(3)]
    df_fig = pl.concat(dfs)
    unique_fig_pids = sorted(df_fig["pid"].unique().to_list())
    rng.shuffle(unique_fig_pids)
    n_val_fig = max(1, int(0.15 * len(unique_fig_pids)))
    val_fig_pids = set(unique_fig_pids[:n_val_fig])
    train_fig_pids = set(unique_fig_pids[n_val_fig:])

    print(f"[Data] Figshare Train: {len(train_fig_pids)} train patients, {len(val_fig_pids)} val patients (0 test overlap).")
    for idx in range(len(df_fig)):
        row = df_fig.row(idx, named=True)
        pid = row["pid"]
        lbl = FIGSHARE_LABEL_MAP[row["label_name"]]
        raw_img = np.array(Image.open(io.BytesIO(row["image"]["bytes"]))).astype(np.float32)
        raw_msk = (np.array(Image.open(io.BytesIO(row["mask"]["bytes"]))) > 0).astype(np.uint8)

        # Normalize to uint8
        lo, hi = float(raw_img.min()), float(raw_img.max())
        u8 = np.clip((raw_img - lo) / max(1e-5, hi - lo) * 255.0, 0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB) if u8.ndim == 2 else u8
        rgb = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        msk = cv2.resize(raw_msk, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
        clin = np.zeros(12, dtype=np.float32)

        if pid in val_fig_pids:
            val_imgs.append(rgb); val_msks.append(msk); val_lbls.append(lbl); val_clins.append(clin); val_srcs.append(0)
        else:
            train_imgs.append(rgb); train_msks.append(msk); train_lbls.append(lbl); train_clins.append(clin); train_srcs.append(0)

    # ------------------------------------------------------------------
    # 2. TCGA-LGG (kaggle_3m/, 110 patients, 3,929 slices)
    #    Split strictly by patient folder: 76 train / 12 val / 22 HELD-OUT TEST
    # ------------------------------------------------------------------
    z = zipfile.ZipFile(str(LGG_ZIP))
    clin_map = _parse_lgg_clinical_map(z)
    k3m_masks = sorted(f for f in z.namelist() if f.startswith("kaggle_3m/") and f.endswith("_mask.tif"))
    lgg_patients = sorted(set(f.split("/")[1] for f in k3m_masks))

    # Pick 22 test patients (including rich multi-slice 3D volumes!) deterministically
    rng_lgg = np.random.RandomState(2026)
    lgg_shuffled = list(lgg_patients)
    rng_lgg.shuffle(lgg_shuffled)
    lgg_test_patients = sorted(lgg_shuffled[:22])
    lgg_val_patients = sorted(lgg_shuffled[22:34])
    lgg_train_patients = sorted(lgg_shuffled[34:])

    set_lgg_val = set(lgg_val_patients)
    set_lgg_train = set(lgg_train_patients)

    print(f"[Data] TCGA-LGG: {len(lgg_train_patients)} train, {len(lgg_val_patients)} val, {len(lgg_test_patients)} HELD-OUT test patients.")

    lgg_train_neg_kept = 0
    for m_path in k3m_masks:
        p_folder = m_path.split("/")[1]
        if p_folder not in set_lgg_train and p_folder not in set_lgg_val:
            continue  # Strictly held out for test & 3D reconstruction!
        i_path = m_path.replace("_mask.tif", ".tif")
        m_arr = cv2.imdecode(np.frombuffer(z.read(m_path), np.uint8), cv2.IMREAD_UNCHANGED)
        if m_arr is None:
            continue
        has_tumor = bool(m_arr.max() > 0)

        # Keep ALL positive slices + ~45% of negative slices in train for strong specificity without class collapse
        if p_folder in set_lgg_train and not has_tumor:
            if rng.rand() > 0.45:
                continue
            lgg_train_neg_kept += 1

        img_bgr = cv2.imdecode(np.frombuffer(z.read(i_path), np.uint8), cv2.IMREAD_UNCHANGED)
        if img_bgr is None:
            continue
        if img_bgr.ndim == 2:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2RGB)
        else:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        if img_rgb.shape[:2] != (img_size, img_size):
            img_rgb = cv2.resize(img_rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        msk = (m_arr > 0).astype(np.uint8)
        if msk.shape[:2] != (img_size, img_size):
            msk = cv2.resize(msk, (img_size, img_size), interpolation=cv2.INTER_NEAREST)

        p_short = "_".join(p_folder.split("_")[:3])
        clin = clin_map.get(p_short, np.zeros(12, dtype=np.float32))
        lbl = 1 if has_tumor else 0

        if p_folder in set_lgg_val:
            val_imgs.append(img_rgb); val_msks.append(msk); val_lbls.append(lbl); val_clins.append(clin); val_srcs.append(1)
        else:
            train_imgs.append(img_rgb); train_msks.append(msk); train_lbls.append(lbl); train_clins.append(clin); train_srcs.append(1)

    # ------------------------------------------------------------------
    # 3. IXI Healthy Brain Controls (300 healthy T1 brain slices)
    #    Split: 210 train / 30 val / 60 held-out test
    # ------------------------------------------------------------------
    d256 = np.load(str(MULTIMODAL_256))
    d256_labels = d256["labels"]
    d256_masks = d256["masks"]
    healthy_idx = np.where((d256_labels == 0) & (d256_masks.sum(axis=(1, 2)) == 0))[0]
    del d256_masks
    d256_images = d256["images"]
    d256_clin = d256["clinical"]
    rng_ixi = np.random.RandomState(123)
    healthy_idx = rng_ixi.permutation(healthy_idx)
    ixi_test_idx = healthy_idx[:60]
    ixi_val_idx = healthy_idx[60:90]
    ixi_train_idx = healthy_idx[90:]

    print(f"[Data] IXI Healthy Controls: {len(ixi_train_idx)} train, {len(ixi_val_idx)} val, {len(ixi_test_idx)} held-out test.")
    for idx in ixi_train_idx:
        im = d256_images[idx]
        if im.shape[:2] != (img_size, img_size):
            im = cv2.resize(im, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        train_imgs.append(im)
        train_msks.append(np.zeros((img_size, img_size), dtype=np.uint8))
        train_lbls.append(0)
        train_clins.append(d256_clin[idx].astype(np.float32))
        train_srcs.append(2)

    for idx in ixi_val_idx:
        im = d256_images[idx]
        if im.shape[:2] != (img_size, img_size):
            im = cv2.resize(im, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        val_imgs.append(im)
        val_msks.append(np.zeros((img_size, img_size), dtype=np.uint8))
        val_lbls.append(0)
        val_clins.append(d256_clin[idx].astype(np.float32))
        val_srcs.append(2)
    del d256_images, d256_clin, d256

    train_imgs_arr = np.stack(train_imgs, axis=0)
    train_msks_arr = np.stack(train_msks, axis=0)
    train_lbls_arr = np.array(train_lbls, dtype=np.int64)
    train_clins_arr = np.stack(train_clins, axis=0)
    train_srcs_arr = np.array(train_srcs, dtype=np.int64)

    val_imgs_arr = np.stack(val_imgs, axis=0)
    val_msks_arr = np.stack(val_msks, axis=0)
    val_lbls_arr = np.array(val_lbls, dtype=np.int64)
    val_clins_arr = np.stack(val_clins, axis=0)
    val_srcs_arr = np.array(val_srcs, dtype=np.int64)

    np.savez(
        SPLIT_CACHE_NPZ,
        train_images=train_imgs_arr,
        train_masks=train_msks_arr,
        train_labels=train_lbls_arr,
        train_clinical=train_clins_arr,
        train_sources=train_srcs_arr,
        val_images=val_imgs_arr,
        val_masks=val_msks_arr,
        val_labels=val_lbls_arr,
        val_clinical=val_clins_arr,
        val_sources=val_srcs_arr,
        ixi_test_idx=ixi_test_idx,
    )

    meta = {
        "img_size": img_size,
        "train_total": int(len(train_lbls_arr)),
        "train_pos": int((train_msks_arr.sum(axis=(1, 2)) > 0).sum()),
        "train_neg": int((train_msks_arr.sum(axis=(1, 2)) == 0).sum()),
        "val_total": int(len(val_lbls_arr)),
        "val_pos": int((val_msks_arr.sum(axis=(1, 2)) > 0).sum()),
        "val_neg": int((val_msks_arr.sum(axis=(1, 2)) == 0).sum()),
        "figshare_train_patients": len(train_fig_pids),
        "figshare_val_patients": len(val_fig_pids),
        "lgg_train_patients": lgg_train_patients,
        "lgg_val_patients": lgg_val_patients,
        "lgg_test_patients": lgg_test_patients,
        "ixi_test_idx": [int(i) for i in ixi_test_idx],
    }
    SPLIT_META_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Data] Saved unified cache: train={len(train_lbls_arr)} (pos={meta['train_pos']}, neg={meta['train_neg']}), val={len(val_lbls_arr)} (pos={meta['val_pos']}, neg={meta['val_neg']})")
    return SPLIT_CACHE_NPZ, meta


class UnifiedBrainTumorDataset(Dataset):
    """Ultra-fast in-memory MRI Dataset (returns raw tensors; spatial/intensity aug runs on GPU!)."""
    def __init__(
        self,
        images: np.ndarray,
        masks: np.ndarray,
        labels: np.ndarray,
        clinical: np.ndarray,
        is_train: bool = True,
    ):
        self.images = images
        self.masks = masks
        self.labels = labels
        self.clinical = clinical
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img = self.images[idx]   # [H, W, 3] uint8
        msk = self.masks[idx]    # [H, W] uint8
        lbl = int(self.labels[idx])
        clin = self.clinical[idx]

        im_t = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0)
        mk_t = torch.from_numpy(msk).unsqueeze(0).float()
        cl_t = torch.from_numpy(clin).float()
        lb_t = torch.tensor(lbl, dtype=torch.long)
        return {"image": im_t, "mask": mk_t, "clinical": cl_t, "label": lb_t}


if __name__ == "__main__":
    npz_path, meta = build_unified_dataset_cache(img_size=256, force=False)
    print(json.dumps({k: v for k, v in meta.items() if not isinstance(v, list)}, indent=2))
