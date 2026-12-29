"""
fast_tumor_nn/reconstruct_3d_tumor.py
=====================================
True 3D Volumetric Brain + Brain Tumor Reconstruction in Pure Matplotlib!
  - Uses a completely UNSEEN held-out TCGA-LGG patient's consecutive axial MRI stack
  - Runs our Champion Fast Non-SNN Model AND YOLO26x-seg slice-by-slice across the full 3D scan
  - Builds isotropic 3D volumes (Z, Y, X) for Brain Shell, Ground Truth Tumor, Our Model Tumor, and YOLO26x Tumor
  - Extracts smooth 3D surface meshes via vectorized boundary extraction + Taubin mesh smoothing + Lambertian shading
  - Renders a multi-panel publication-grade 3D + Orthogonal Multi-Planar figure in Matplotlib
  - Also saves volumetric 3D statistics JSON and an interactive .npz mesh for view_3d_interactive.py
"""

from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter, zoom
import torch
from ultralytics import YOLO

WORKSPACE_DIR = Path(r"C:\Download\brain_tumor")
sys.path.insert(0, str(WORKSPACE_DIR))

from fast_tumor_nn.models import build_model
from fast_tumor_nn.data_pipeline import LGG_ZIP, SPLIT_META_JSON, _parse_lgg_clinical_map
from fast_tumor_nn.benchmark_and_visualize import predict_nn_mask, predict_yolo_mask

CKPT_DIR = WORKSPACE_DIR / "fast_tumor_nn" / "checkpoints"
OUT_DIR = WORKSPACE_DIR / "fast_tumor_nn" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
YOLO_CKPT = WORKSPACE_DIR / "runs_yolo" / "yolo26x_seg_tumor" / "weights" / "best.pt"


def extract_smoothed_surface_mesh(
    vol_zyx: np.ndarray,
    spacing_zyx: Tuple[float, float, float] = (3.0, 1.0, 1.0),
    downsample_xy: int = 2,
    smooth_iters: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pure NumPy+SciPy 3D surface mesh extractor with Taubin smoothing.
    Returns (vertices [V, 3] in mm (x, y, z), faces [F, 4] quad indices).
    """
    # Downsample XY slightly for crisp, smooth, fast Matplotlib rendering
    v = vol_zyx.astype(np.float32)
    z_scale = spacing_zyx[0] / (spacing_zyx[1] * downsample_xy)
    xy_scale = 1.0 / downsample_xy
    v_iso = zoom(v, (z_scale, xy_scale, xy_scale), order=1)
    v_iso = gaussian_filter(v_iso, sigma=0.75)
    occ = v_iso >= 0.48
    if not occ.any():
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 4), dtype=np.int32)

    # Pad by 1 voxel so boundary faces on edges are closed
    occ = np.pad(occ, 1, mode="constant", constant_values=False)
    Z, Y, X = occ.shape
    voxel_mm = spacing_zyx[1] * downsample_xy

    # Vectorized extraction of exposed voxel faces along all 6 directions
    quads = []
    # Each face is 4 corner coordinates in (z, y, x) grid vertex indices
    # -Z face (occ[z,y,x] & ~occ[z-1,y,x])
    for axis, d, corners in [
        (0, -1, [(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)]),
        (0, +1, [(1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)]),
        (1, -1, [(0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0)]),
        (1, +1, [(0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)]),
        (2, -1, [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]),
        (2, +1, [(0, 0, 1), (0, 1, 1), (1, 1, 1), (1, 0, 1)]),
    ]:
        shifted = np.roll(occ, -d, axis=axis)
        mask = occ & (~shifted)
        zs, ys, xs = np.nonzero(mask)
        if len(zs) == 0:
            continue
        base = np.stack([zs, ys, xs], axis=1)  # [N, 3]
        c_arr = np.array(corners, dtype=np.int32)  # [4, 3]
        q = base[:, None, :] + c_arr[None, :, :]  # [N, 4, 3]
        quads.append(q)

    if not quads:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 4), dtype=np.int32)

    all_q = np.concatenate(quads, axis=0)  # [F, 4, 3] in (z, y, x)
    # Deduplicate vertices via hashed grid index
    stride_y = X + 1
    stride_z = (Y + 1) * stride_y
    flat_v = all_q[..., 0] * stride_z + all_q[..., 1] * stride_y + all_q[..., 2]
    uniq_ids, inv = np.unique(flat_v.reshape(-1), return_inverse=True)
    faces = inv.reshape(-1, 4).astype(np.int32)

    vz = uniq_ids // stride_z
    rem = uniq_ids % stride_z
    vy = rem // stride_y
    vx = rem % stride_y
    # Convert to mm (x, y, z)
    verts = np.stack([vx - 1, vy - 1, vz - 1], axis=1).astype(np.float32) * voxel_mm

    # Fast Taubin smoothing (shrink-free mesh smoothing for organic 3D anatomy!)
    if smooth_iters > 0 and len(verts) > 0:
        edges = np.concatenate([
            faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 3]], faces[:, [3, 0]],
            faces[:, [1, 0]], faces[:, [2, 1]], faces[:, [3, 2]], faces[:, [0, 3]],
        ], axis=0)
        src = edges[:, 0]
        dst = edges[:, 1]
        deg = np.bincount(src, minlength=len(verts)).astype(np.float32).clip(min=1.0)[:, None]

        for _ in range(smooth_iters):
            for lam in (0.45, -0.47):  # Taubin lambda / mu pair preserves volume!
                acc = np.zeros_like(verts)
                np.add.at(acc, src, verts[dst])
                avg = acc / deg
                verts = verts + lam * (avg - verts)

    return verts, faces


def render_shaded_mesh(
    ax,
    verts: np.ndarray,
    faces: np.ndarray,
    base_rgb: Tuple[float, float, float],
    alpha: float = 0.92,
    light_dir: Tuple[float, float, float] = (0.45, -0.55, 0.70),
    edge_color: str = "none",
    lw: float = 0.0,
):
    """Render a smoothly shaded 3D Poly3DCollection with Lambertian + ambient lighting."""
    if len(faces) == 0:
        return
    polys = verts[faces]  # [F, 4, 3]
    v0 = polys[:, 0]
    v1 = polys[:, 1]
    v2 = polys[:, 2]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8
    normals = normals / norms

    ld = np.array(light_dir, dtype=np.float32)
    ld = ld / (np.linalg.norm(ld) + 1e-8)
    diffuse = np.clip(np.abs(normals @ ld), 0.0, 1.0)
    shade = 0.32 + 0.68 * diffuse  # Ambient + directional lighting

    rgb = np.array(base_rgb, dtype=np.float32)[None, :] * shade[:, None]
    rgba = np.concatenate([np.clip(rgb, 0.0, 1.0), np.full((len(faces), 1), alpha, dtype=np.float32)], axis=1)

    coll = Poly3DCollection(polys, facecolors=rgba, edgecolors=edge_color, linewidths=lw)
    ax.add_collection3d(coll)


def pick_best_3d_unseen_patient(z: zipfile.ZipFile, unseen_patients: List[str]) -> Tuple[str, List[str]]:
    """Select an unseen held-out TCGA-LGG patient with a rich multi-slice 3D tumor volume (10-25 positive slices)."""
    best_patient = None
    best_score = -1
    best_slices = []

    for p in sorted(unseen_patients):
        p_masks = [f for f in z.namelist() if f.startswith(f"kaggle_3m/{p}/") and f.endswith("_mask.tif")]
        if len(p_masks) < 20:
            continue
        # Sort strictly by numeric slice index
        def slice_num(path: str) -> int:
            m = re.search(r"_(\d+)_mask\.tif$", path)
            return int(m.group(1)) if m else 0
        p_masks.sort(key=slice_num)

        pos_count = 0
        total_area = 0
        for mp in p_masks:
            arr = cv2.imdecode(np.frombuffer(z.read(mp), np.uint8), cv2.IMREAD_UNCHANGED)
            if arr is not None and arr.max() > 0:
                pos_count += 1
                total_area += int((arr > 0).sum())

        # Ideal 3D demo patient: 12-28 tumor slices, clear substantial 3D mass, >=30 total brain slices
        if pos_count >= 10 and total_area >= 4000:
            score = min(pos_count, 24) * 100 + min(len(p_masks), 60) * 10 + min(total_area / 200.0, 200)
            if score > best_score:
                best_score = score
                best_patient = p
                best_slices = p_masks

    return best_patient, best_slices


def compute_3d_stats(pred_vol: np.ndarray, gt_vol: np.ndarray, spacing_mm: Tuple[float, float, float]) -> Dict:
    p = pred_vol > 0.5
    g = gt_vol > 0.5
    tp = float((p & g).sum())
    fp = float((p & ~g).sum())
    fn = float((~p & g).sum())
    dice_3d = (2.0 * tp) / max(1e-5, 2.0 * tp + fp + fn) * 100.0
    iou_3d = tp / max(1e-5, tp + fp + fn) * 100.0

    voxel_vol_cm3 = (spacing_mm[0] * spacing_mm[1] * spacing_mm[2]) / 1000.0
    gt_cm3 = float(g.sum() * voxel_vol_cm3)
    pred_cm3 = float(p.sum() * voxel_vol_cm3)
    vol_err_pct = abs(pred_cm3 - gt_cm3) / max(1e-5, gt_cm3) * 100.0

    coords = np.argwhere(p) if p.any() else np.argwhere(g)
    cz, cy, cx = coords.mean(axis=0)
    zmin, ymin, xmin = coords.min(axis=0)
    zmax, ymax, xmax = coords.max(axis=0)
    dims_mm = [
        round(float((xmax - xmin + 1) * spacing_mm[2]), 1),
        round(float((ymax - ymin + 1) * spacing_mm[1]), 1),
        round(float((zmax - zmin + 1) * spacing_mm[0]), 1),
    ]
    return {
        "dice_3d_pct": round(dice_3d, 2),
        "iou_3d_pct": round(iou_3d, 2),
        "gt_volume_cm3": round(gt_cm3, 2),
        "pred_volume_cm3": round(pred_cm3, 2),
        "volume_error_pct": round(vol_err_pct, 1),
        "pos_slices_gt": int((g.sum(axis=(1, 2)) > 0).sum()),
        "pos_slices_pred": int((p.sum(axis=(1, 2)) > 0).sum()),
        "centroid_mm_xyz": [round(float(cx * spacing_mm[2]), 1), round(float(cy * spacing_mm[1]), 1), round(float(cz * spacing_mm[0]), 1)],
        "bbox_dims_mm_xyz": dims_mm,
    }


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bench_json = OUT_DIR / "full_benchmark_results.json"
    if bench_json.exists():
        bench = json.loads(bench_json.read_text(encoding="utf-8"))
        champ_arch = bench["champion_arch"]
        champ_name = bench["champion_name"]
    else:
        champ_arch = "resnet34_transunet"
        champ_name = "ResNet34-TransUNet (Hybrid CNN-ViT)"

    print("=" * 88)
    print(f" 3D VOLUMETRIC BRAIN TUMOR RECONSTRUCTION (MATPLOTLIB) | Champion: {champ_name}")
    print("=" * 88)

    meta = json.loads(SPLIT_META_JSON.read_text(encoding="utf-8"))
    unseen_lgg = meta["lgg_test_patients"]

    # Load champion non-SNN model + YOLO26x-seg
    champ_model = build_model(champ_arch, num_classes=4, pretrained=False).to(device)
    ck = torch.load(str(CKPT_DIR / f"best_{champ_arch}.pt"), map_location=device, weights_only=False)
    champ_model.load_state_dict(ck["model_state_dict"])
    champ_model.eval()
    yolo_model = YOLO(str(YOLO_CKPT))

    z = zipfile.ZipFile(str(LGG_ZIP))
    clin_map = _parse_lgg_clinical_map(z)
    patient_id, mask_paths = pick_best_3d_unseen_patient(z, unseen_lgg)
    print(f"[*] Selected Unseen Held-Out 3D Patient: {patient_id} ({len(mask_paths)} consecutive axial MRI slices)")

    p_short = "_".join(patient_id.split("_")[:3])
    clin_vec = clin_map.get(p_short, np.zeros(12, dtype=np.float32))

    vol_mri = []
    vol_brain = []
    vol_gt = []
    vol_ours = []
    vol_yolo = []

    for mp in mask_paths:
        ip = mp.replace("_mask.tif", ".tif")
        img_bgr = cv2.imdecode(np.frombuffer(z.read(ip), np.uint8), cv2.IMREAD_UNCHANGED)
        gt = (cv2.imdecode(np.frombuffer(z.read(mp), np.uint8), cv2.IMREAD_UNCHANGED) > 0).astype(np.float32)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB) if img_bgr.ndim == 3 else cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2RGB)
        if img_rgb.shape[:2] != (256, 256):
            img_rgb = cv2.resize(img_rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
            gt = cv2.resize(gt, (256, 256), interpolation=cv2.INTER_NEAREST)

        # Extract brain parenchyma mask from MRI intensity
        gray = img_rgb.mean(axis=-1)
        brain_m = (gray > 14.0).astype(np.uint8)
        brain_m = cv2.morphologyEx(brain_m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        brain_m = binary_fill_holes(brain_m).astype(np.float32)

        # Our Champion Fast NN inference
        prob_o, _ = predict_nn_mask(champ_model, img_rgb, clin_vec, device, (256, 256), tta=True)
        pred_o = (prob_o >= 0.50).astype(np.float32)

        # YOLO26x-seg inference
        pred_y, _ = predict_yolo_mask(yolo_model, img_bgr, imgsz=256, out_size=(256, 256), conf=0.15)

        vol_mri.append(img_rgb)
        vol_brain.append(brain_m)
        vol_gt.append(gt)
        vol_ours.append(pred_o)
        vol_yolo.append(pred_y)

    vol_mri = np.stack(vol_mri, axis=0)      # [Z, 256, 256, 3]
    vol_brain = np.stack(vol_brain, axis=0)  # [Z, 256, 256]
    vol_gt = np.stack(vol_gt, axis=0)
    vol_ours = np.stack(vol_ours, axis=0)
    vol_yolo = np.stack(vol_yolo, axis=0)

    # Standard TCGA-LGG FLAIR spacing: ~3.0 mm slice thickness, ~0.94 mm in-plane pixel spacing
    spacing_mm = (3.0, 0.94, 0.94)
    stats_ours = compute_3d_stats(vol_ours, vol_gt, spacing_mm)
    stats_yolo = compute_3d_stats(vol_yolo, vol_gt, spacing_mm)
    print(f"    [3D Ours ] 3D Dice = {stats_ours['dice_3d_pct']:.2f}% | 3D IoU = {stats_ours['iou_3d_pct']:.2f}% | Vol = {stats_ours['pred_volume_cm3']} cm³ (GT: {stats_ours['gt_volume_cm3']} cm³)")
    print(f"    [3D YOLO ] 3D Dice = {stats_yolo['dice_3d_pct']:.2f}% | 3D IoU = {stats_yolo['iou_3d_pct']:.2f}% | Vol = {stats_yolo['pred_volume_cm3']} cm³ (GT: {stats_yolo['gt_volume_cm3']} cm³)")

    # Extract smooth 3D surface meshes
    print("[*] Extracting Taubin-smoothed 3D surface meshes (Brain Shell + GT + Ours + YOLO)...")
    v_brain, f_brain = extract_smoothed_surface_mesh(vol_brain, spacing_zyx=spacing_mm, downsample_xy=4, smooth_iters=5)
    v_gt, f_gt = extract_smoothed_surface_mesh(vol_gt, spacing_zyx=spacing_mm, downsample_xy=2, smooth_iters=5)
    v_ours, f_ours = extract_smoothed_surface_mesh(vol_ours, spacing_zyx=spacing_mm, downsample_xy=2, smooth_iters=5)
    v_yolo, f_yolo = extract_smoothed_surface_mesh(vol_yolo, spacing_zyx=spacing_mm, downsample_xy=2, smooth_iters=5)
    print(f"    Mesh faces -> Brain: {len(f_brain):,} | GT: {len(f_gt):,} | Ours: {len(f_ours):,} | YOLO: {len(f_yolo):,}")

    # Save meshes for optional interactive 3D Matplotlib viewer!
    mesh_cache = OUT_DIR / "brain_tumor_3d_meshes.npz"
    np.savez_compressed(
        mesh_cache,
        patient_id=patient_id,
        champ_name=champ_name,
        v_brain=v_brain, f_brain=f_brain,
        v_gt=v_gt, f_gt=f_gt,
        v_ours=v_ours, f_ours=f_ours,
        v_yolo=v_yolo, f_yolo=f_yolo,
    )

    # Save 3D volumetric stats JSON
    stats_3d = {
        "patient_id": patient_id,
        "total_axial_slices": len(mask_paths),
        "voxel_spacing_mm_zyx": list(spacing_mm),
        "champion_arch": champ_arch,
        "champion_name": champ_name,
        "our_model_3d": stats_ours,
        "yolo26x_3d": stats_yolo,
    }
    (OUT_DIR / "brain_tumor_3d_stats.json").write_text(json.dumps(stats_3d, indent=2), encoding="utf-8")

    # Compute common 3D axis bounds from brain shell
    bmin = v_brain.min(axis=0)
    bmax = v_brain.max(axis=0)
    center = 0.5 * (bmin + bmax)
    half_span = float(np.max(bmax - bmin) * 0.52)

    def setup_3d_ax(ax, title: str, subtitle: str, elev: float = 24, azim: float = -52):
        ax.set_facecolor("#0b101b")
        ax.set_xlim(center[0] - half_span, center[0] + half_span)
        ax.set_ylim(center[1] - half_span, center[1] + half_span)
        ax.set_zlim(center[2] - half_span * 0.72, center[2] + half_span * 0.72)
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("X (mm)", color="#8b949e", fontsize=8.5, labelpad=2)
        ax.set_ylabel("Y (mm)", color="#8b949e", fontsize=8.5, labelpad=2)
        ax.set_zlabel("Z (mm)", color="#8b949e", fontsize=8.5, labelpad=2)
        ax.tick_params(colors="#6e7681", labelsize=7.5)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.fill = True
            axis.pane.set_facecolor((0.06, 0.09, 0.15, 0.9))
            axis.pane.set_edgecolor((0.18, 0.25, 0.38, 0.6))
        ax.grid(True, color="#1f2d42", linestyle=":", linewidth=0.5)
        ax.set_title(f"{title}\n{subtitle}", color="#f0f6fc", fontsize=9.2, fontweight="bold", pad=8)

    # ------------------------------------------------------------------
    # Build Publication-Grade 2-Row Matplotlib Figure:
    #   Row 1 (4x 3D Panels): GT 3D | Our Champion 3D | YOLO26x 3D | 3D Overlay (Top-Side View)
    #   Row 2 (3x Orthogonal MRI Multi-Planar Views): Axial | Coronal | Sagittal through Tumor Centroid
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(23, 12.5), facecolor="#0b101b")
    gs = gridspec.GridSpec(2, 12, figure=fig, height_ratios=[1.48, 1.0], hspace=0.22, wspace=0.32)
    fig.suptitle(
        f"True 3D Volumetric Brain Tumor Reconstruction (Matplotlib) — Unseen Patient {patient_id} ({len(mask_paths)} Axial MRI Slices)",
        color="#58d5ff", fontsize=16, fontweight="bold", y=0.975,
    )

    # 3D Panel 1: Ground Truth
    ax1 = fig.add_subplot(gs[0, 0:3], projection="3d")
    render_shaded_mesh(ax1, v_brain, f_brain, base_rgb=(0.45, 0.65, 0.88), alpha=0.10)
    render_shaded_mesh(ax1, v_gt, f_gt, base_rgb=(0.12, 0.92, 0.42), alpha=0.92)
    setup_3d_ax(
        ax1,
        "1. Ground Truth 3D Tumor",
        f"Vol: {stats_ours['gt_volume_cm3']} cm³ | {stats_ours['pos_slices_gt']} slices\nSize: {stats_ours['bbox_dims_mm_xyz']} mm",
        elev=24, azim=-52,
    )

    # 3D Panel 2: Our Champion Fast NN
    ax2 = fig.add_subplot(gs[0, 3:6], projection="3d")
    render_shaded_mesh(ax2, v_brain, f_brain, base_rgb=(0.45, 0.65, 0.88), alpha=0.10)
    render_shaded_mesh(ax2, v_ours, f_ours, base_rgb=(0.05, 0.88, 1.00), alpha=0.92)
    setup_3d_ax(
        ax2,
        f"2. {champ_name.split('(')[0].strip()}",
        f"3D Dice: {stats_ours['dice_3d_pct']:.1f}% | 3D IoU: {stats_ours['iou_3d_pct']:.1f}%\nVol: {stats_ours['pred_volume_cm3']} cm³ (Err: {stats_ours['volume_error_pct']:.1f}%)",
        elev=24, azim=-52,
    )

    # 3D Panel 3: YOLO26x-seg
    ax3 = fig.add_subplot(gs[0, 6:9], projection="3d")
    render_shaded_mesh(ax3, v_brain, f_brain, base_rgb=(0.45, 0.65, 0.88), alpha=0.10)
    render_shaded_mesh(ax3, v_yolo, f_yolo, base_rgb=(1.00, 0.25, 0.78), alpha=0.92)
    setup_3d_ax(
        ax3,
        "3. YOLO26x-seg Baseline",
        f"3D Dice: {stats_yolo['dice_3d_pct']:.1f}% | 3D IoU: {stats_yolo['iou_3d_pct']:.1f}%\nVol: {stats_yolo['pred_volume_cm3']} cm³ (Err: {stats_yolo['volume_error_pct']:.1f}%)",
        elev=24, azim=-52,
    )

    # 3D Panel 4: Direct 3D Spatial Overlay (Rotated Superior View)
    ax4 = fig.add_subplot(gs[0, 9:12], projection="3d")
    render_shaded_mesh(ax4, v_brain, f_brain, base_rgb=(0.45, 0.65, 0.88), alpha=0.08)
    render_shaded_mesh(ax4, v_gt, f_gt, base_rgb=(0.15, 0.95, 0.45), alpha=0.35)
    render_shaded_mesh(ax4, v_ours, f_ours, base_rgb=(0.05, 0.88, 1.00), alpha=0.78)
    setup_3d_ax(
        ax4,
        "4. 3D Overlay (Superior-Oblique)",
        f"Green=GT | Cyan=Our Fast NN\n(Volumetric Error: {stats_ours['volume_error_pct']:.1f}%)",
        elev=55, azim=-125,
    )

    # ------------------------------------------------------------------
    # Row 2: Orthogonal Multi-Planar MRI Slices (Axial, Coronal, Sagittal)
    # ------------------------------------------------------------------
    gt_coords = np.argwhere(vol_gt > 0.5)
    cz, cy, cx = [int(round(v)) for v in gt_coords.mean(axis=0)]

    def overlay_contours_2d(img_2d: np.ndarray, g2: np.ndarray, o2: np.ndarray, y2: np.ndarray) -> np.ndarray:
        vis = img_2d.copy()
        for mask, col in [(g2, (0, 255, 85)), (y2, (255, 65, 220)), (o2, (0, 230, 255))]:
            cnts, _ = cv2.findContours((mask > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, col, 2)
        return vis

    # Axial (Z = cz)
    ax_a = fig.add_subplot(gs[1, 0:4])
    vis_a = overlay_contours_2d(vol_mri[cz], vol_gt[cz], vol_ours[cz], vol_yolo[cz])
    ax_a.imshow(vis_a)
    ax_a.set_title(f"Axial Plane (Z = slice {cz+1}/{len(mask_paths)}) — Green: GT | Cyan: Ours | Magenta: YOLO",
                   color="#79c0ff", fontsize=10, fontweight="bold", pad=6)
    ax_a.set_xticks([]); ax_a.set_yticks([])

    # Coronal (Y = cy) — resample Z to physical aspect ratio
    cor_mri = cv2.resize(vol_mri[:, cy, :, :], (256, int(round(len(mask_paths) * spacing_mm[0] / spacing_mm[1]))), interpolation=cv2.INTER_LINEAR)
    cor_gt = cv2.resize(vol_gt[:, cy, :], (cor_mri.shape[1], cor_mri.shape[0]), interpolation=cv2.INTER_NEAREST)
    cor_o = cv2.resize(vol_ours[:, cy, :], (cor_mri.shape[1], cor_mri.shape[0]), interpolation=cv2.INTER_NEAREST)
    cor_y = cv2.resize(vol_yolo[:, cy, :], (cor_mri.shape[1], cor_mri.shape[0]), interpolation=cv2.INTER_NEAREST)
    ax_c = fig.add_subplot(gs[1, 4:8])
    ax_c.imshow(overlay_contours_2d(cor_mri[::-1], cor_gt[::-1], cor_o[::-1], cor_y[::-1]))
    ax_c.set_title(f"Coronal Plane (Y = {cy} px) — True 3D Z-Stack Continuity",
                   color="#79c0ff", fontsize=10, fontweight="bold", pad=6)
    ax_c.set_xticks([]); ax_c.set_yticks([])

    # Sagittal (X = cx)
    sag_mri = cv2.resize(vol_mri[:, :, cx, :], (256, int(round(len(mask_paths) * spacing_mm[0] / spacing_mm[1]))), interpolation=cv2.INTER_LINEAR)
    sag_gt = cv2.resize(vol_gt[:, :, cx], (sag_mri.shape[1], sag_mri.shape[0]), interpolation=cv2.INTER_NEAREST)
    sag_o = cv2.resize(vol_ours[:, :, cx], (sag_mri.shape[1], sag_mri.shape[0]), interpolation=cv2.INTER_NEAREST)
    sag_y = cv2.resize(vol_yolo[:, :, cx], (sag_mri.shape[1], sag_mri.shape[0]), interpolation=cv2.INTER_NEAREST)
    ax_s = fig.add_subplot(gs[1, 8:12])
    ax_s.imshow(overlay_contours_2d(sag_mri[::-1], sag_gt[::-1], sag_o[::-1], sag_y[::-1]))
    ax_s.set_title(f"Sagittal Plane (X = {cx} px) — True 3D Z-Stack Continuity",
                   color="#79c0ff", fontsize=10, fontweight="bold", pad=6)
    ax_s.set_xticks([]); ax_s.set_yticks([])

    out_png = OUT_DIR / "brain_tumor_3d_reconstruction_matplotlib.png"
    fig.savefig(str(out_png), dpi=175, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[+] Saved 3D Brain Tumor Reconstruction -> {out_png}")


if __name__ == "__main__":
    main()
