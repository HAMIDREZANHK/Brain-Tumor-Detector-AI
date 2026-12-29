"""
Generate real inference showcase grid (4 classes: notumor, glioma, meningioma, pituitary)
using the fine-tuned ONNX model for embedding into the illustrated university PDF report.
"""
from __future__ import annotations

import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, r"C:\Download\brain_tumor\persian_tumor_app")
from inference import TumorDetectorEngine

OUT_DIR = Path(r"C:\Download\brain_tumor\docs\figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
TEST_DIR = Path(r"C:\Download\brain_tumor\Images\Test")


def make_inference_grid():
    eng = TumorDetectorEngine()
    classes = [
        ("notumor", "Healthy (No Tumor)"),
        ("glioma", "Glioma Tumor"),
        ("meningioma", "Meningioma Tumor"),
        ("pituitary", "Pituitary Tumor"),
    ]

    cell = 230
    pad = 14
    label_w = 185
    header_h = 44
    W = label_w + cell * 3 + pad * 5
    H = header_h + len(classes) * (cell + pad) + pad

    canvas = Image.new("RGB", (W, H), (11, 17, 32))
    draw = ImageDraw.Draw(canvas)
    try:
        font_hdr = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 16)
        font_lbl = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 14)
        font_sub = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 12)
    except Exception:
        font_hdr = font_lbl = font_sub = ImageFont.load_default()

    col_titles = [
        "1. Original MRI",
        "2. AI Tumor Overlay + Box",
        "3. Probability Heatmap",
    ]
    for ci, title in enumerate(col_titles):
        cx = label_w + pad * (ci + 1) + ci * cell + cell // 2
        draw.text((cx, 22), title, fill=(56, 189, 248), anchor="mm", font=font_hdr)

    for ri, (folder, title) in enumerate(classes):
        imgs = sorted((TEST_DIR / folder).glob("*"))
        # Pick a clean representative sample
        sample_path = imgs[min(2, len(imgs) - 1)]
        res = eng.predict_image(sample_path, use_tta=True)
        vis = res.build_visuals(threshold=0.50)

        y0 = header_h + ri * (cell + pad)
        orig_im = Image.fromarray(res.orig_rgb).resize((cell, cell), Image.Resampling.BILINEAR)
        ov_im = vis["overlay_img"].resize((cell, cell), Image.Resampling.BILINEAR)
        hm_im = vis["heatmap_img"].resize((cell, cell), Image.Resampling.BILINEAR)

        # Row metadata on the left
        cx_lbl = label_w // 2 + 6
        cy_lbl = y0 + cell // 2
        status_col = (52, 211, 153) if not vis["has_tumor"] else (248, 113, 113)
        status_txt = "NO TUMOR" if not vis["has_tumor"] else "TUMOR DETECTED"
        conf_pct = float(res.cls_probs[vis["tumor_cls_id"]]) * 100.0

        draw.rounded_rectangle(
            [pad, y0 + 18, label_w, y0 + cell - 18],
            radius=10,
            fill=(19, 31, 56),
            outline=(51, 65, 85),
            width=1,
        )
        draw.text((cx_lbl, cy_lbl - 38), title, fill=(241, 245, 249), anchor="mm", font=font_lbl)
        draw.text((cx_lbl, cy_lbl - 10), status_txt, fill=status_col, anchor="mm", font=font_lbl)
        draw.text((cx_lbl, cy_lbl + 18), f"Conf: {conf_pct:.1f}%", fill=(148, 163, 184), anchor="mm", font=font_sub)
        draw.text((cx_lbl, cy_lbl + 38), f"Area: {vis['area_pct']:.2f}%", fill=(148, 163, 184), anchor="mm", font=font_sub)
        draw.text((cx_lbl, cy_lbl + 58), f"Time: {res.elapsed_ms:.0f} ms", fill=(56, 189, 248), anchor="mm", font=font_sub)

        for ci, im in enumerate([orig_im, ov_im, hm_im]):
            x0 = label_w + pad * (ci + 1) + ci * cell
            canvas.paste(im, (x0, y0))
            draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], outline=(51, 65, 85), width=1)

    out_path = OUT_DIR / "live_v2_4class_showcase.png"
    canvas.save(out_path, optimize=True)
    print(f"[OK] Saved 4-class showcase: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    make_inference_grid()
