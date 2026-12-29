"""
fast_tumor_nn/train_stats_biomarker_nn.py
=========================================
Fast Non-SNN Gated Residual Tabular Neural Network (TabResGateNet,
Gorishniy et al., NeurIPS 2021 style) + Statistical Biomarker Analysis
across ALL clinical & blood-serum statistical datasets in the workspace:
  1. NCBI GEO GSE112462 (Serum miRNA: Glial Tumor vs Healthy Control)
  2. NCBI GEO GSE139031 (Serum miRNA: Diffuse Glioma vs Non-Cancer Controls)
  3. TCGA-LGG Clinical & Multi-Omics Metadata (kaggle_3m/data.csv)

Computes 5-fold stratified CV Accuracy, ROC-AUC, F1, Sensitivity, Specificity,
sub-millisecond GPU latency, and Welch t-test top differentially expressed biomarkers.
"""

from __future__ import annotations

import gzip
import io
import json
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import polars as pl
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

WORKSPACE_DIR = Path(r"C:\Download\brain_tumor")
GEO_DIR = WORKSPACE_DIR / "blood_serum_geo"
LGG_ZIP = WORKSPACE_DIR / "lgg_mri_segmentation" / "Brain-MRI-LGG-Segmentation.zip"
OUT_DIR = WORKSPACE_DIR / "fast_tumor_nn" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class GatedResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        u, v = self.fc1(h).chunk(2, dim=-1)
        h = u * F.silu(v)
        h = self.fc2(self.drop(h))
        return x + h


class TabResGateNet(nn.Module):
    """Fast Gated Residual Tabular Neural Network for high-dimensional miRNA & clinical statistics."""
    def __init__(self, in_dim: int, hidden: int = 128, depth: int = 2, dropout: float = 0.25):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
        )
        self.blocks = nn.Sequential(*[GatedResBlock(hidden, dropout=dropout) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.in_proj(x))).squeeze(-1)


def parse_geo_series_matrix(gz_path: Path) -> Tuple[List[str], List[str], np.ndarray]:
    """Parse GEO series_matrix.txt.gz into (sample_titles, feature_names, X [N_samples, N_features])."""
    sample_titles: List[str] = []
    feat_names: List[str] = []
    rows: List[List[float]] = []
    in_table = False

    with gzip.open(gz_path, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_title"):
                sample_titles = [s.strip().strip('"') for s in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!series_matrix_table_begin"):
                in_table = True
                _ = next(f)  # skip GSM header
            elif line.startswith("!series_matrix_table_end"):
                in_table = False
            elif in_table:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                feat_names.append(parts[0].strip().strip('"'))
                vals = []
                for v in parts[1:]:
                    v = v.strip().strip('"')
                    try:
                        vals.append(float(v))
                    except ValueError:
                        vals.append(np.nan)
                rows.append(vals)

    mat = np.array(rows, dtype=np.float32)  # [N_feat, N_samples]
    # Impute NaNs with feature median
    for i in range(mat.shape[0]):
        nans = np.isnan(mat[i])
        if nans.any():
            med = float(np.nanmedian(mat[i])) if not nans.all() else 0.0
            mat[i, nans] = med
    X = mat.T  # [N_samples, N_feat]
    return sample_titles, feat_names, X


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC via Mann-Whitney U statistic (no sklearn dependency)."""
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    u_stat, _ = stats.mannwhitneyu(pos, neg, alternative="greater")
    return float(u_stat / (len(pos) * len(neg)))


def stratified_kfold_indices(y: np.ndarray, k: int = 5, seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.RandomState(seed)
    pos_idx = rng.permutation(np.where(y == 1)[0])
    neg_idx = rng.permutation(np.where(y == 0)[0])
    pos_folds = np.array_split(pos_idx, k)
    neg_folds = np.array_split(neg_idx, k)
    splits = []
    for i in range(k):
        val = np.concatenate([pos_folds[i], neg_folds[i]])
        tr = np.concatenate([np.concatenate([pos_folds[j], neg_folds[j]]) for j in range(k) if j != i])
        splits.append((tr, val))
    return splits


def evaluate_tabular_dataset(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    feat_names: List[str],
    device: torch.device,
    top_k_features: int = 128,
    epochs: int = 80,
) -> Dict:
    print(f"\n[*] Evaluating Statistical / Biomarker Dataset: {name}")
    print(f"    Samples: {len(y)} (Tumor/Pos={int(y.sum())}, Control/Neg={int((y == 0).sum())}) | Raw Features: {X.shape[1]}")

    # Differential expression / statistical significance across full dataset (Welch's t-test)
    pos_x = X[y == 1]
    neg_x = X[y == 0]
    t_stats, p_vals = stats.ttest_ind(pos_x, neg_x, axis=0, equal_var=False)
    t_stats = np.nan_to_num(t_stats, nan=0.0)
    p_vals = np.nan_to_num(p_vals, nan=1.0)
    diff = pos_x.mean(axis=0) - neg_x.mean(axis=0)
    order = np.argsort(p_vals)
    top_biomarkers = [
        {
            "feature": feat_names[i],
            "mean_pos": round(float(pos_x[:, i].mean()), 4),
            "mean_neg": round(float(neg_x[:, i].mean()), 4),
            "delta": round(float(diff[i]), 4),
            "t_stat": round(float(t_stats[i]), 3),
            "p_value": float(p_vals[i]),
        }
        for i in order[:10]
    ]

    # 5-fold Stratified CV (strictly fitting feature selection & scaling inside each training fold!)
    splits = stratified_kfold_indices(y, k=5, seed=42)
    oof_probs = np.zeros(len(y), dtype=np.float32)
    last_model = None
    last_dim = 0

    for fold, (tr_idx, va_idx) in enumerate(splits):
        X_tr_raw, y_tr = X[tr_idx], y[tr_idx]
        X_va_raw = X[va_idx]

        # Inside-fold feature selection by Welch t-test (prevents any leakage!)
        k_use = min(top_k_features, X.shape[1])
        if X.shape[1] > k_use:
            _, fp = stats.ttest_ind(X_tr_raw[y_tr == 1], X_tr_raw[y_tr == 0], axis=0, equal_var=False)
            fp = np.nan_to_num(fp, nan=1.0)
            sel = np.argsort(fp)[:k_use]
            X_tr_raw = X_tr_raw[:, sel]
            X_va_raw = X_va_raw[:, sel]

        mean = X_tr_raw.mean(axis=0, keepdims=True)
        std = X_tr_raw.std(axis=0, keepdims=True) + 1e-6
        X_tr = (X_tr_raw - mean) / std
        X_va = (X_va_raw - mean) / std

        torch.manual_seed(42 + fold)
        model = TabResGateNet(in_dim=X_tr.shape[1], hidden=128, depth=2, dropout=0.30).to(device)
        pos_weight = torch.tensor([float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))], device=device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        xt = torch.from_numpy(X_tr).float().to(device)
        yt = torch.from_numpy(y_tr).float().to(device)
        xv = torch.from_numpy(X_va).float().to(device)

        model.train()
        for _ in range(epochs):
            opt.zero_grad(set_to_none=True)
            # Mild Gaussian feature noise augmentation for regularization
            logits = model(xt + 0.05 * torch.randn_like(xt))
            loss = F.binary_cross_entropy_with_logits(logits, yt, pos_weight=pos_weight)
            loss.backward()
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(model(xv)).cpu().numpy()
        oof_probs[va_idx] = probs
        last_model = model
        last_dim = X_tr.shape[1]

    preds = (oof_probs >= 0.5).astype(np.int64)
    tp = int(((preds == 1) & (y == 1)).sum())
    tn = int(((preds == 0) & (y == 0)).sum())
    fp = int(((preds == 1) & (y == 0)).sum())
    fn = int(((preds == 0) & (y == 1)).sum())

    acc = (tp + tn) / len(y) * 100.0
    sens = tp / max(1, tp + fn) * 100.0
    spec = tn / max(1, tn + fp) * 100.0
    prec = tp / max(1, tp + fp) * 100.0
    f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn) * 100.0
    auc = compute_roc_auc(y, oof_probs) * 100.0

    # Latency profiling
    dummy = torch.randn(1, last_dim, device=device)
    with torch.no_grad():
        for _ in range(20):
            _ = last_model(dummy)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(200):
            _ = last_model(dummy)
    torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t0) * 1000.0 / 200.0
    params = sum(p.numel() for p in last_model.parameters())

    print(
        f"    -> 5-Fold CV: Acc={acc:.2f}% | ROC-AUC={auc:.2f}% | F1={f1:.2f}% | "
        f"Sens={sens:.1f}% | Spec={spec:.1f}% | Lat={lat_ms:.3f} ms ({1000/lat_ms:.0f} samples/s)"
    )
    return {
        "dataset": name,
        "n_samples": int(len(y)),
        "n_positive": int(y.sum()),
        "n_negative": int((y == 0).sum()),
        "raw_features": int(X.shape[1]),
        "selected_features": int(last_dim),
        "model": "TabResGateNet (Non-SNN Gated Residual MLP)",
        "params": int(params),
        "latency_ms": round(lat_ms, 4),
        "cv5_accuracy_pct": round(acc, 2),
        "cv5_roc_auc_pct": round(auc, 2),
        "cv5_f1_pct": round(f1, 2),
        "cv5_sensitivity_pct": round(sens, 2),
        "cv5_specificity_pct": round(spec, 2),
        "cv5_precision_pct": round(prec, 2),
        "top_biomarkers": top_biomarkers,
    }


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    results = {}

    # 1. GSE112462 (Glial Tumor vs Healthy Control Serum miRNAs)
    titles1, feats1, X1 = parse_geo_series_matrix(GEO_DIR / "GSE112462_series_matrix.txt.gz")
    y1 = np.array([0 if "CTRL" in t.upper() else 1 for t in titles1], dtype=np.int64)
    results["GSE112462_serum_miRNA"] = evaluate_tabular_dataset(
        "NCBI GEO GSE112462 (Glial Tumor vs Healthy Control Serum miRNA)",
        X1, y1, feats1, device, top_k_features=128, epochs=90,
    )

    # 2. GSE139031 (Diffuse Glioma / Brain Tumor vs Non-Cancer Controls Serum miRNAs)
    titles2, feats2, X2 = parse_geo_series_matrix(GEO_DIR / "GSE139031_series_matrix.txt.gz")
    # Glioma/PCNSL/Meningioma/Schwannoma/etc. vs Non-cancer / Benign controls
    keep_idx, y2_list = [], []
    for i, t in enumerate(titles2):
        tl = t.lower()
        if "non-cancer" in tl or "benign" in tl:
            keep_idx.append(i)
            y2_list.append(0)
        elif any(k in tl for k in ("glioma", "glioblastoma", "pcnsl", "meningioma", "brain", "astro", "oligo", "schwannoma", "pituitary")):
            keep_idx.append(i)
            y2_list.append(1)
    X2_sub = X2[keep_idx]
    y2 = np.array(y2_list, dtype=np.int64)
    results["GSE139031_serum_miRNA"] = evaluate_tabular_dataset(
        "NCBI GEO GSE139031 (Diffuse Glioma / CNS Tumor vs Non-Cancer Serum miRNA)",
        X2_sub, y2, feats2, device, top_k_features=192, epochs=90,
    )

    # 3. TCGA-LGG Clinical & Multi-Omics Metadata (Grade III vs Grade II / Survival)
    z = zipfile.ZipFile(str(LGG_ZIP))
    df_clin = pl.read_csv(io.BytesIO(z.read("kaggle_3m/data.csv")))
    feat_cols = [
        "RNASeqCluster", "MethylationCluster", "miRNACluster", "CNCluster",
        "RPPACluster", "OncosignCluster", "COCCluster", "histological_type",
        "laterality", "tumor_location", "gender", "age_at_initial_pathologic",
    ]
    # Task: Predict High-Risk Grade III vs Grade II LGG from multi-omics + clinical stats
    rows_x, rows_y = [], []
    for row in df_clin.iter_rows(named=True):
        g = row.get("neoplasm_histologic_grade")
        if g in (None, "", "NA"):
            continue
        try:
            gv = int(float(g))
        except ValueError:
            continue
        vec = []
        for c in feat_cols:
            v = row.get(c)
            try:
                vec.append(float(v) if v not in (None, "", "NA") else np.nan)
            except ValueError:
                vec.append(np.nan)
        rows_x.append(vec)
        rows_y.append(1 if gv >= 2 else 0)  # Grade 2=Grade III (high-grade LGG) vs Grade 1=Grade II

    X3 = np.array(rows_x, dtype=np.float32)
    for j in range(X3.shape[1]):
        nans = np.isnan(X3[:, j])
        if nans.any():
            X3[nans, j] = float(np.nanmedian(X3[:, j])) if not nans.all() else 0.0
    y3 = np.array(rows_y, dtype=np.int64)
    results["TCGA_LGG_clinical_multiomics"] = evaluate_tabular_dataset(
        "TCGA-LGG Clinical & Multi-Omics Statistics (Histologic Grade Prediction)",
        X3, y3, feat_cols, device, top_k_features=12, epochs=100,
    )

    out_json = OUT_DIR / "statistical_biomarker_nn_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[+] Saved statistical & biomarker NN results to {out_json}")


if __name__ == "__main__":
    main()
