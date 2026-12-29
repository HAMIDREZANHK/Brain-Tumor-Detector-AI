r"""
fast_tumor_nn/view_3d_interactive.py
====================================
Launches an interactive Matplotlib 3D window to rotate & zoom the reconstructed
3D Brain Shell + Ground Truth Tumor + Our Champion Fast NN Tumor + YOLO26x Tumor.

Usage:
  & "C:\Users\Resident Trace\Downloads\ASL_Citizen\training\.venv\Scripts\python.exe" C:\Download\brain_tumor\fast_tumor_nn\view_3d_interactive.py
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

MESH_FILE = Path(__file__).resolve().parent / "results" / "brain_tumor_3d_meshes.npz"


def add_shaded(ax, verts, faces, base_rgb, alpha=0.9):
    if len(faces) == 0:
        return
    polys = verts[faces]
    normals = np.cross(polys[:, 1] - polys[:, 0], polys[:, 2] - polys[:, 0])
    normals /= (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8)
    ld = np.array([0.45, -0.55, 0.70], dtype=np.float32)
    ld /= np.linalg.norm(ld)
    shade = 0.32 + 0.68 * np.clip(np.abs(normals @ ld), 0.0, 1.0)
    rgb = np.clip(np.array(base_rgb)[None, :] * shade[:, None], 0, 1)
    rgba = np.concatenate([rgb, np.full((len(faces), 1), alpha)], axis=1)
    ax.add_collection3d(Poly3DCollection(polys, facecolors=rgba, edgecolors="none"))


def main():
    d = np.load(str(MESH_FILE), allow_pickle=True)
    pid = str(d["patient_id"])
    champ = str(d["champ_name"])
    vb, fb = d["v_brain"], d["f_brain"]
    vg, fg = d["v_gt"], d["f_gt"]
    vo, fo = d["v_ours"], d["f_ours"]

    bmin, bmax = vb.min(axis=0), vb.max(axis=0)
    c = 0.5 * (bmin + bmax)
    span = float(np.max(bmax - bmin) * 0.52)

    fig = plt.figure(figsize=(14, 7), facecolor="#0b101b")
    fig.suptitle(f"Interactive 3D Brain Tumor Viewer — Patient {pid} (Drag to Rotate, Scroll to Zoom)",
                 color="#58d5ff", fontsize=13, fontweight="bold")

    for i, (title, vt, ft, col) in enumerate([
        ("Ground Truth 3D Tumor (Green)", vg, fg, (0.12, 0.92, 0.42)),
        (f"{champ} 3D Tumor (Cyan)", vo, fo, (0.05, 0.88, 1.00)),
    ], start=1):
        ax = fig.add_subplot(1, 2, i, projection="3d", facecolor="#0b101b")
        add_shaded(ax, vb, fb, (0.45, 0.65, 0.88), alpha=0.10)
        add_shaded(ax, vt, ft, col, alpha=0.92)
        ax.set_xlim(c[0] - span, c[0] + span)
        ax.set_ylim(c[1] - span, c[1] + span)
        ax.set_zlim(c[2] - span * 0.72, c[2] + span * 0.72)
        ax.set_xlabel("X (mm)", color="#c9d1d9")
        ax.set_ylabel("Y (mm)", color="#c9d1d9")
        ax.set_zlabel("Z (mm)", color="#c9d1d9")
        ax.set_title(title, color="#f0f6fc", fontweight="bold")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
