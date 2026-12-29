<div align="center">

<img src="docs/figures/dev_logo.png" alt="RESIDENT TRACE Logo" width="120" />

# 🧠 Brain Tumor Detector AI (v2.0 PRO)
### سامانه هوشمند تشخیص، طبقه‌بندی و قطعه‌بندی تومور مغزی از تصاویر MRI

[![License: MIT](https://img.shields.io/badge/License-MIT-a855f7.svg)](LICENSE)
[![Model: ResNet34-TransUNet](https://img.shields.io/badge/Model-ResNet34--TransUNet-9333ea.svg)](#architecture)
[![Runtime: ONNX Offline](https://img.shields.io/badge/Runtime-ONNX%20100%25%20Offline-7e22ce.svg)](#features)
[![Platforms: Windows | Android | macOS | iOS](https://img.shields.io/badge/Platforms-Windows%20%7C%20Android%20%7C%20macOS%20%7C%20iOS-6b21a8.svg)](#downloads)

**🇬🇧 English** | **[🇮🇷 نسخه فارسی (Persian README)](README.fa.md)**

</div>

---

## 🎓 Academic & Developer Credits

- **Designer & Developer:** Hamidreza Nabati Hasan Kiadeh (`RESIDENT TRACE`)
- **Project Supervisor (Professor):** **Dr. Mohammad Mehdi Daliri** (**دکتر محمد مهدی دلیری**)
- **University:** Islamic Azad University, Rasht Branch (دانشگاه آزاد اسلامی واحد رشت)

---

## ✨ Overview & Key Features

**Brain Tumor Detector v2.0 PRO** is an open-source, **100% offline** medical AI desktop and mobile application for simultaneous **4-class brain MRI classification** and **pixel-level tumor segmentation**:

- **4 Diagnostic Classes:** Healthy (`No Tumor`), `Glioma`, `Meningioma`, and `Pituitary`.
- **Hybrid CNN-Transformer Architecture (`ResNet34-TransUNet`):**
  - Pretrained **ResNet-34** 5-stage encoder (`stem` + `layer1`–`layer4`, `128×128` → `8×8`, `64` → `512` channels).
  - **2D Multi-Head Self-Attention Transformer Bottleneck** to capture global brain context and left/right hemisphere symmetry.
  - **scSE-gated U-Net Decoder** (Concurrent Spatial & Channel Squeeze-and-Excitation) with skip connections for sharp boundary reconstruction.
- **Fast Offline CPU Execution (~100 ms):** Exported from PyTorch to **ONNX (Opset 17)** with near-exact numerical parity (`max diff = 5e-6`) — runs on any 64-bit PC or Android phone without Python, internet, or a dedicated GPU.
- **Modern Persian RTL UI (Black & Neon-Purple Theme):** Built with **React Native + TypeScript**, featuring 3-panel & focus zoom views, live sensitivity threshold & overlay opacity sliders, horizontal-flip Test-Time Augmentation (TTA), session history, 1-click demo scans, and PNG report export.
- **Visual Tumor Overlay:** Cyan contour (exact tumor margin), yellow bounding box (detected region), crimson overlay, and probability heatmap.

<div align="center">
  <img src="docs/figures/live_v2_4class_showcase.png" alt="4-Class AI Inference Showcase" width="85%" />
  <p><em>Live ONNX inference across all 4 unseen test classes (Healthy, Glioma, Meningioma, Pituitary)</em></p>
</div>

---

## 📊 Scientific Benchmarks (Strict Patient-Disjoint / Leak-Free)

### 1. Multi-Dataset Architecture Comparison vs. YOLO26x-seg
Evaluated on strictly held-out unseen patients across **Figshare** (45 patients / 542 slices), **TCGA-LGG** (22 unseen patients), and **IXI Healthy Controls** (60 healthy scans):

| Architecture | Parameters | Figshare Mean Dice | Figshare Cls Acc | TCGA-LGG Median Dice | IXI Healthy Spec | Combined Dice |
|---|---:|---:|---:|---:|---:|---:|
| **ResNet34-TransUNet (Champion)** | **24.50M** | **81.30%** | **98.52%** | **89.38%** | **100.0%** | **79.17%** |
| EfficientNet-B0 + CBAM U-Net | 5.80M | 82.32% | 97.23% | 88.92% | 100.0% | 78.98% |
| nnU-Net-Lite (Res-SE-ASPP) | 6.76M | 77.41% | 91.70% | 86.73% | 100.0% | 75.22% |
| Attention-UNet++ | 2.42M | 75.05% | 92.44% | 84.61% | 100.0% | 73.50% |
| Ultralytics YOLO26x-seg (Baseline) | 70.48M | 37.60% | — | 90.68% | 100.0% | 59.68% |

### 2. Joint Semi-Supervised Fine-Tuning (Eliminating Healthy False Positives)
Fine-tuned on 9,650 additional classification MRI images (`notumor`, `glioma`, `meningioma`, `pituitary`) using exact all-zero masks for `notumor` + replay of the original masked dataset to prevent catastrophic forgetting. Results on **2,414 unseen test images**:

| Metric (`Images/Test`) | Before Fine-Tuning | After Fine-Tuning |
|---|---:|---:|
| `notumor` Mask Specificity (487 healthy scans) | 32.03% | **100.00%** (487/487) |
| `notumor` Classification Accuracy | 19.92% | **99.18%** |
| Overall 4-Class Classification Accuracy (2,414 scans) | 68.27% | **96.11%** |
| Tumor Mask Detection Recall (1,927 tumor scans) | 94.19% | **96.00%** |

---

## 📦 Downloads & Installers (`github_release/`)

- **Windows 64-bit Setup Installer:** `BrainTumorDetector_v2.0_Setup.exe` (includes automatic Microsoft Visual C++ x64 Redistributable check & install)
- **Android APK (64-bit, Offline):** `BrainTumorDetector_v2.0_Android.apk` (signed with RSA-2048 V3 signature, scanned clean with Windows Defender)
- **Open-Source Code Archive:** `BrainTumorDetector_v2.0_OpenSource_GitHub.zip`

### System Requirements
- **Windows:** Windows 10/11 (64-bit x64), Dual-Core CPU (Quad-Core recommended), 4 GB RAM (8 GB recommended), 1.5 GB disk space, **no GPU required**.
- **Android:** Android 9.0+ (API 28+, 64-bit `arm64-v8a`), 4 GB RAM (6–8 GB recommended), 300 MB free storage, **100% offline**.

---

## 🗂 Repository Structure

```text
├── fast_tumor_nn/                    # PyTorch models, leak-free data pipeline & fine-tuning
│   ├── models.py                     # ResNet34TransUNet, EfficientNetCBAM, NNUNetResSE, AttentionUNetPP
│   ├── data_pipeline.py              # Strictly patient-disjoint dataset builder
│   ├── train_models.py               # Base training script
│   ├── finetune_classification_images.py  # Joint semi-supervised fine-tuning
│   └── benchmark_and_visualize.py    # Leak-free benchmark vs YOLO26x-seg
├── persian_tumor_app/                # Version 1 (Python/PySide6) + ONNX exporter
│   └── export_onnx.py                # PyTorch -> ONNX converter & parity verifier
├── v2_react_native_ts/               # Version 2 Cross-Platform App (React Native + TypeScript)
│   ├── src/App.tsx                   # Black & Neon-Purple Persian RTL UI
│   ├── src/inference/onnxEngine.ts   # Offline ONNX Runtime Web (WASM) engine
│   ├── setup_wizard/SetupWizard.cs   # Native .NET Windows Setup Wizard
│   ├── android-apk/                  # Native Android WebView + Offline Asset host
│   ├── ios-xtool/                    # iOS SwiftPM / xtool build target
│   └── CROSS_PLATFORM_BUILD.md       # Build instructions for Windows, macOS, Android, iOS
├── PATCH_NOTES_v2.0.md               # Detailed Version 2.0 release notes
├── README.fa.md                      # Complete Persian README
└── LICENSE                           # MIT License
```

---

## ⚠️ Medical Disclaimer
This software is developed as an academic and research Computer-Aided Diagnosis (CAD) tool and is **not** a certified medical device. It must never replace the clinical judgment of a qualified radiologist or neurosurgeon.

---
---

<div dir="rtl" align="right">

# 🧠 سامانه هوشمند تشخیص تومور مغزی از تصاویر MRI (نسخه ۲.۰)

**نسخه کامل فارسی در فایل [README.fa.md](README.fa.md) نیز قرار دارد.**

### 🎓 مشخصات دانشگاهی و توسعه‌دهنده
- **طراح و توسعه‌دهنده:** حمیدرضا نباتی حسن کیاده (`RESIDENT TRACE`)
- **استاد مربوطه پروژه:** **دکتر محمد مهدی دلیری**
- **دانشگاه:** دانشگاه آزاد اسلامی واحد رشت

### ✨ معرفی و ویژگی‌های کلیدی
این پروژه یک سامانه **متن‌باز (Open Source)** و **۱۰۰٪ آفلاین** مبتنی بر یادگیری عمیق است که با دریافت یک تصویر MRI مغز، هم‌زمان دو کار انجام می‌دهد:
1. **طبقه‌بندی ۴کلاسه:** تشخیص **مغز سالم (بدون تومور)**، **گلیوما (Glioma)**، **مننژیوما (Meningioma)** و **تومور هیپوفیز (Pituitary)**.
2. **قطعه‌بندی دقیق پیکسل‌به‌پیکسل:** رسم **خط فیروزه‌ای** (مرز دقیق تومور)، **کادر زرد** (محدوده شناسایی‌شده)، **پوشش قرمز** و **نقشه حرارتی احتمال**.

### 🧬 معماری و نتایج علمی
- مبتنی بر مدل برگزیده **`ResNet34-TransUNet`** (۲۴.۵ میلیون پارامتر — ۳ برابر سبک‌تر از `YOLO26x-seg` با ۷۰.۵ میلیون پارامتر).
- دارای رمزگذار ۵ مرحله‌ای **ResNet-34**، تنگنای **ترنسفورمر دوبعدی** برای بررسی تقارن دو نیمکره مغز، و رمزگشای **U-Net با بلوک توجه scSE**.
- دقت طبقه‌بندی **۹۸.۵۲٪** روی مجموعه Figshare، ویژگی **۱۰۰٪** روی مغزهای سالم IXI، و پس از آموزش تکمیلی نیمه‌نظارتی روی ۹٬۶۵۰ تصویر جدید، جهش تشخیص درست مغز سالم (`notumor`) از **۳۲.۰۳٪ به ۱۰۰.۰۰٪** (۴۸۷ از ۴۸۷ تصویر) و دقت کل به **۹۶.۱۱٪**.
- تبدیل‌شده به **ONNX** با خطای عددی ناچیز (`0.000005`) برای اجرای سریع (~۱۰۰ میلی‌ثانیه) بدون نیاز به پایتون، اینترنت یا کارت گرافیک.

### 📦 فایل‌های نصبی و انتشار
- **نصاب ویندوز ۶۴ بیتی:** `BrainTumorDetector_v2.0_Setup.exe` (همراه با نصب خودکار پیش‌نیاز `Microsoft Visual C++ x64`)
- **فایل نصبی اندروید:** `BrainTumorDetector_v2.0_Android.apk` (امضاشده با RSA-2048 V3 و اسکن پاک در Windows Defender)
- **بسته سورس کد متن‌باز:** `BrainTumorDetector_v2.0_OpenSource_GitHub.zip`

### ⚠️ یادآوری پزشکی
این نرم‌افزار یک ابزار کمک‌تشخیصی پژوهشی و دانشگاهی است و جایگزین تشخیص نهایی پزشک متخصص رادیولوژی نمی‌شود.

</div>
