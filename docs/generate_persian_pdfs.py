"""
Generate two publication-grade Persian (RTL) PDF documents on the user's Desktop
using PySide6 QtWebEngine (Chromium headless HTML-to-PDF):
  1. Gozaresh_Proje_Tashkhis_Tumor_Maghzi_FA.pdf
  2. Rahnama_Erae_Be_Ostad_va_Tozih_Code_FA.pdf
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QMarginsF, QTimer, QUrl
from PySide6.QtGui import QPageLayout, QPageSize
from PySide6.QtWidgets import QApplication
from PySide6.QtWebEngineWidgets import QWebEngineView

DESKTOP_DIR = Path(r"C:\Users\HAMIDREZANHK\Desktop")
DOCS_DIR = Path(r"C:\Download\brain_tumor\docs")
DOCS_DIR.mkdir(parents=True, exist_ok=True)

COMMON_CSS = """
@page { size: A4; margin: 16mm 15mm 18mm 15mm; }
* { box-sizing: border-box; }
body {
  direction: rtl;
  text-align: right;
  font-family: "Tahoma", "Segoe UI", "Vazirmatn", sans-serif;
  color: #1e293b;
  font-size: 11pt;
  line-height: 1.85;
  margin: 0;
  padding: 0;
}
.cover {
  background: linear-gradient(135deg, #0b132b 0%, #1c2541 55%, #0e7490 100%);
  color: #ffffff;
  border-radius: 14px;
  padding: 36px 32px;
  margin-bottom: 24px;
}
.cover .badge {
  display: inline-block;
  background: rgba(6, 182, 212, 0.25);
  border: 1px solid #22d3ee;
  color: #cffafe;
  padding: 4px 14px;
  border-radius: 20px;
  font-size: 9.5pt;
  margin-bottom: 14px;
}
.cover h1 { font-size: 21pt; margin: 0 0 10px 0; line-height: 1.5; }
.cover p { font-size: 11pt; color: #e2e8f0; margin: 6px 0; }
.meta-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 10px;
  margin-top: 22px;
}
.meta-box {
  background: rgba(255,255,255,0.1);
  border: 1px solid rgba(255,255,255,0.2);
  border-radius: 8px;
  padding: 10px 12px;
  font-size: 9.5pt;
}
.meta-box strong { display: block; color: #67e8f9; font-size: 9pt; }

h2 {
  color: #0f172a;
  font-size: 14pt;
  border-right: 5px solid #0284c7;
  padding-right: 12px;
  margin-top: 24px;
  margin-bottom: 10px;
  background: #f1f5f9;
  padding-top: 6px;
  padding-bottom: 6px;
  border-radius: 4px;
  page-break-after: avoid;
}
h3 {
  color: #0369a1;
  font-size: 11.5pt;
  margin-top: 14px;
  margin-bottom: 6px;
  page-break-after: avoid;
}
p { margin: 6px 0 10px 0; text-align: justify; }
ul, ol { margin: 6px 0 12px 0; padding-right: 22px; }
li { margin-bottom: 5px; }

table {
  width: 100%;
  border-collapse: collapse;
  margin: 14px 0 18px 0;
  font-size: 9.5pt;
  page-break-inside: avoid;
}
th {
  background: #0f172a;
  color: #f8fafc;
  padding: 9px 7px;
  border: 1px solid #334155;
  text-align: center;
}
td {
  padding: 8px 7px;
  border: 1px solid #cbd5e1;
  text-align: center;
}
tr:nth-child(even) td { background: #f8fafc; }
tr.highlight td { background: #ecfeff; font-weight: bold; color: #0f172a; }

.callout {
  background: #f0f9ff;
  border: 1px solid #bae6fd;
  border-right: 5px solid #0284c7;
  border-radius: 8px;
  padding: 12px 15px;
  margin: 12px 0;
  page-break-inside: avoid;
}
.warn {
  background: #fffbeb;
  border: 1px solid #fde68a;
  border-right: 5px solid #d97706;
  border-radius: 8px;
  padding: 12px 15px;
  margin: 12px 0;
  page-break-inside: avoid;
}
.code-box {
  direction: ltr;
  text-align: left;
  font-family: "Consolas", "Courier New", monospace;
  font-size: 9pt;
  background: #0f172a;
  color: #e2e8f0;
  padding: 12px 14px;
  border-radius: 8px;
  margin: 10px 0;
  white-space: pre-wrap;
  line-height: 1.5;
  page-break-inside: avoid;
}
.qa-card {
  border: 1px solid #cbd5e1;
  border-radius: 9px;
  padding: 12px 14px;
  margin-bottom: 11px;
  background: #ffffff;
  page-break-inside: avoid;
}
.qa-q { color: #0369a1; font-weight: bold; margin-bottom: 5px; }
.qa-a { color: #334155; margin: 0; }
.page-break { page-break-before: always; }
"""

REPORT_HTML = f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head><meta charset="UTF-8"><style>{COMMON_CSS}</style></head>
<body>

<div class="cover">
  <div class="badge">گزارش کامل پروژه دانشگاهی و مستندات فنی محصول — نسخه ۲.۰</div>
  <h1>سامانه هوشمند تشخیص، طبقه‌بندی و قطعه‌بندی تومور مغزی از تصاویر MRI</h1>
  <p>مبتنی بر معماری ترکیبی ResNet34-TransUNet، استنتاج آفلاین ONNX و نرم‌افزار چندسکویی React Native + TypeScript</p>
  <div class="meta-grid">
    <div class="meta-box"><strong>مدل برگزیده</strong>ResNet34-TransUNet (۲۴.۵M پارامتر)</div>
    <div class="meta-box"><strong>دقت طبقه‌بندی (Figshare)</strong>۹۸.۵۲٪ | ویژگی سالم IXI: ۱۰۰٪</div>
    <div class="meta-box"><strong>پلتفرم‌های هدف نسخه ۲</strong>Windows, macOS, Android, iOS (xtool)</div>
  </div>
</div>

<h2>۱. چکیده و اهداف پروژه</h2>
<p>
تشخیص دقیق و به‌موقع تومورهای مغزی از تصاویر تشدید مغناطیسی (MRI) یکی از چالش‌های حیاتی در حوزه رادیولوژی و جراحی مغز و اعصاب است. بررسی دستی صدها برش تصویر MRI توسط پزشک علاوه بر زمان‌بر بودن، در معرض خستگی چشمی و خطای انسانی قرار دارد. در این پروژه، یک سامانه جامع کمک‌تشخیصی مبتنی بر یادگیری عمیق طراحی، آموزش، ارزیابی و به صورت یک نرم‌افزار کاربردی کاملاً آفلاین پیاده‌سازی شده است.
</p>
<p>
این سامانه هم‌زمان دو وظیفه کلیدی را در یک گذر (Multi-Task Learning) انجام می‌دهد:
</p>
<ul>
  <li><strong>قطعه‌بندی دقیق پیکسل‌به‌پیکسل (Semantic Segmentation):</strong> استخراج ماسک دقیق محل تومور، محاسبه مساحت درصدی و پیکسلی، رسم مرز (Contour) و کادر تشخیص (Bounding Box).</li>
  <li><strong>طبقه‌بندی چهارکلاسه تومور (4-Class Classification):</strong> تفکیک تصاویر به چهار گروه <em>سالم (بدون تومور)</em>، <em>گلیوما (Glioma)</em>، <em>مننژیوما (Meningioma)</em> و <em>تومور هیپوفیز (Pituitary)</em>.</li>
</ul>

<h2>۲. مجموعه داده‌ها و پروتکل ارزیابی بدون نشت داده (Leak-Free)</h2>
<p>
یکی از مهم‌ترین نقاط قوت پژوهشی این پروژه، استفاده از سه دیتاست استاندارد بین‌المللی با <strong>تفکیک اکید در سطح بیمار (Patient-Disjoint Split)</strong> است. در بسیاری از پروژه‌های مشابه، برش‌های مختلف یک بیمار به اشتباه هم در داده آموزش و هم در داده آزمون قرار می‌گیرند که باعث ایجاد دقت کاذب (Data Leakage) می‌شود. در این پروژه تمامی بیماران مجموعه آزمون به هیچ عنوان در مرحله آموزش دیده نشده‌اند:
</p>
<ul>
  <li><strong>Figshare Brain Tumor MRI (Cheng et al.):</strong> شامل ۱۸۸ بیمار آموزش (۲٬۵۲۲ برش) و ۴۵ بیمار کاملاً مستقل آزمون (۵۴۲ برش) در سه کلاس گلیوما، مننژیوما و هیپوفیز.</li>
  <li><strong>TCGA-LGG MRI Segmentation + Clinical:</strong> شامل ۸۸ بیمار آموزش و ۲۲ بیمار کاملاً دیده‌نشده در مجموعه آزمون (۲۷۰ برش مثبت و ۵۵۷ برش منفی) به همراه بردار بالینی/ژنومی ۱۲ بعدی.</li>
  <li><strong>IXI Healthy Brain Controls:</strong> شامل ۲۴۰ فرد سالم برای آموزش و ۶۰ مغز سالم کاملاً مستقل برای ارزیابی نرخ خطای مثبت کاذب (Specificity).</li>
</ul>

<h2>۳. معماری شبکه عصبی برگزیده: ResNet34-TransUNet</h2>
<p>
در بخش پژوهشی پروژه، چهار معماری مدرن پزشکی طراحی و با مدل مطرح <code>Ultralytics YOLO26x-seg</code> (۷۰.۴۸ میلیون پارامتر) مقایسه شدند. معماری برگزیده <strong>ResNet34-TransUNet</strong> یک شبکه ترکیبی CNN-Transformer با ساختار زیر است:
</p>
<ol>
  <li><strong>رمزگذار (Encoder) مبتنی بر ResNet-34 پیش‌آموزش‌دیده:</strong> استخراج ویژگی‌های چندمقیاسی در ۵ سطح فضایی (از <code>H/2</code> تا <code>H/32</code> با ۶۴ تا ۵۱۲ کانال) با بهره‌گیری از وزن‌های ImageNet.</li>
  <li><strong>تنگنای ترنسفورمر دوبعدی (2D Transformer Bottleneck):</strong> دو لایه Multi-Head Self-Attention (۸ سر توجه، بعد ۲۵۶) مجهز به کدگذاری مکانی سینوسی-کسینوسی دوبعدی. این بخش برخلاف کانولوشن محلی، <strong>ارتباط سراسری کل مغز و تقارن نیمکره چپ و راست</strong> را درک می‌کند.</li>
  <li><strong>شرطی‌سازی بالینی FiLM (ClinicalFiLM):</strong> امکان ادغام ویژگی‌های بالینی/ژنومی ۱۲ بعدی از طریق مدولاسیون خطی <code>feat * (1 + gamma) + beta</code>.</li>
  <li><strong>رمزگشای U-Net با بلوک‌های توجه scSE:</strong> ترکیب توجه کانالی و فضایی (Concurrent Spatial &amp; Channel Squeeze-and-Excitation) به همراه اتصال پرشی مرز تصویر (Boundary Skip) و نظارت عمیق (Deep Supervision) در سطوح میانی.</li>
  <li><strong>سر طبقه‌بندی چهارکلاسه (Multi-Task Head):</strong> ادغام Global Average Pooling روی ویژگی‌های تنگنا برای پیش‌بینی هم‌زمان نوع تومور.</li>
</ol>

<div class="page-break"></div>

<h2>۴. نتایج آزمایشگاهی و مقایسه علمی معماری‌ها</h2>
<p>
جدول زیر نتایج ارزیابی مستقیم تمامی مدل‌ها را روی داده‌های آزمون کاملاً دیده‌نشده (بدون نشت داده) نشان می‌دهد. تمامی مدل‌های طراحی‌شده نسبت به <code>YOLO26x-seg</code> در مجموعه Figshare برتری معنادار آماری داشته‌اند (آزمون Wilcoxon با <code>p &lt; 10⁻⁵⁶</code>):
</p>

<table>
  <thead>
    <tr>
      <th>معماری مدل</th>
      <th>تعداد پارامتر</th>
      <th>Figshare Mean Dice</th>
      <th>دقت کلاس‌بندی Figshare</th>
      <th>TCGA-LGG Median Dice</th>
      <th>ویژگی سالم IXI</th>
      <th>میانگین ترکیبی Dice</th>
    </tr>
  </thead>
  <tbody>
    <tr class="highlight">
      <td>ResNet34-TransUNet (مدل برگزیده)</td>
      <td>۲۴.۵۰ میلیون</td>
      <td>۸۱.۳۰٪</td>
      <td>۹۸.۵۲٪</td>
      <td>۸۹.۳۸٪</td>
      <td>۱۰۰.۰٪</td>
      <td>۷۹.۱۷٪</td>
    </tr>
    <tr>
      <td>EfficientNet-B0 + CBAM U-Net</td>
      <td>۵.۸۰ میلیون</td>
      <td>۸۲.۳۲٪</td>
      <td>۹۷.۲۳٪</td>
      <td>۸۸.۹۲٪</td>
      <td>۱۰۰.۰٪</td>
      <td>۷۸.۹۸٪</td>
    </tr>
    <tr>
      <td>nnU-Net-Lite (Res-SE-ASPP)</td>
      <td>۶.۷۶ میلیون</td>
      <td>۷۷.۴۱٪</td>
      <td>۹۱.۷۰٪</td>
      <td>۸۶.۷۳٪</td>
      <td>۱۰۰.۰٪</td>
      <td>۷۵.۲۲٪</td>
    </tr>
    <tr>
      <td>Attention-UNet++ (Nested Dense)</td>
      <td>۲.۴۲ میلیون</td>
      <td>۷۵.۰۵٪</td>
      <td>۹۲.۴۴٪</td>
      <td>۸۴.۶۱٪</td>
      <td>۱۰۰.۰٪</td>
      <td>۷۳.۵۰٪</td>
    </tr>
    <tr>
      <td>Hybrid Ensemble (EffNet + TransUNet)</td>
      <td>۳۰.۲۹ میلیون</td>
      <td>۸۲.۵۸٪</td>
      <td>۹۸.۵۲٪</td>
      <td>۸۹.۸۷٪</td>
      <td>۱۰۰.۰٪</td>
      <td>۸۰.۱۸٪</td>
    </tr>
    <tr>
      <td>Ultralytics YOLO26x-seg (Baseline)</td>
      <td>۷۰.۴۸ میلیون</td>
      <td>۳۷.۶۰٪</td>
      <td>—</td>
      <td>۹۰.۶۸٪</td>
      <td>۱۰۰.۰٪</td>
      <td>۵۹.۶۸٪</td>
    </tr>
  </tbody>
</table>

<div class="callout">
  <strong>تحلیل کلیدی برای ارائه:</strong> اگرچه مدل <code>YOLO26x-seg</code> تقریباً ۳ برابر بزرگ‌تر است (۷۰.۵M پارامتر)، در مجموعه Figshare دچار افت شدید تعمیم‌پذیری می‌شود (Mean Dice برابر ۳۷.۶٪). در مقابل، <strong>ResNet34-TransUNet</strong> با ۲۴.۵M پارامتر به دقت طبقه‌بندی <strong>۹۸.۵۲٪</strong>، تشخیص تومور <strong>۹۵.۵۷٪</strong>، ویژگی <strong>۱۰۰٪</strong> روی مغزهای سالم IXI و میانگین ترکیبی <strong>۷۹.۱۷٪</strong> دست می‌یابد.
</div>

<h2>۵. بهینه‌سازی استنتاج آفلاین با ONNX Runtime</h2>
<p>
برای اجرای سریع نرم‌افزار روی هر رایانه معمولی بدون نیاز به کارت گرافیک NVIDIA یا نصب PyTorch، وزن‌های آموزش‌دیده <code>best_resnet34_transunet.pt</code> به فرمت استاندارد <strong>ONNX (Opset 17)</strong> با حجم ۹۳.۵۳ مگابایت تبدیل شدند. صحت عددی مدل ONNX در مقایسه با PyTorch بررسی شد:
</p>
<ul>
  <li>حداکثر اختلاف مطلق در خروجی ماسک (<code>mask_logits</code>): <strong>۰.۰۰۰۰۰۴</strong></li>
  <li>حداکثر اختلاف مطلق در خروجی کلاس‌بندی (<code>cls_logits</code>): <strong>۰.۰۰۰۰۰۱</strong></li>
  <li>زمان پردازش هر تصویر MRI روی CPU معمولی (حتی با فعال بودن TTA دوگذره): حدود <strong>۱۰۰ تا ۲۵۰ میلی‌ثانیه</strong>.</li>
</ul>

<h2>۶. مهندسی نرم‌افزار: تکامل از نسخه ۱.۰ به نسخه ۲.۰</h2>
<ul>
  <li><strong>نسخه ۱.۰ (آرشیو شده در <code>BrainTumorDetector_v1.0_OpenSource.zip</code>):</strong> پیاده‌سازی شده با Python 3.12 و PySide6 به صورت تک‌فایل قابل حمل <code>.exe</code>. محدودیت اصلی نسخه ۱، وابستگی به دسکتاپ ویندوز و احتمال بروز هشدار کاذب آنتی‌ویروس به دلیل بوت‌لودر خوداستخراج PyInstaller بود.</li>
  <li><strong>نسخه ۲.۰ (معماری تولیدی و چندسکویی — <code>v2_react_native_ts/</code>):</strong> بازنویسی کامل رابط کاربری و موتور پردازش با <strong>React Native + TypeScript</strong> و <strong>ONNX Runtime (WASM / Native)</strong>. ویژگی‌های کلیدی نسخه ۲ عبارتند از:
    <ul>
      <li>رابط کاربری فارسی کاملاً راست‌به‌چپ (RTL) با قابلیت تغییر تم تیره و روشن، تاریخچه بررسی‌ها، تب نتایج علمی، دکمه‌های نمونه آزمایشی یک‌کلیکه، اسلایدر حساسیت و شفافیت آنی، و خروجی گزارش تصویری PNG.</li>
      <li><strong>نصاب استاندارد ویندوز (NSIS Setup Wizard):</strong> <code>BrainTumorDetector_v2.0_Setup.exe</code> بدون بوت‌لودر PyInstaller و همراه با اسکریپت امضای دیجیتال (Code Signing) برای محیط تولید.</li>
      <li><strong>چندسکویی واقعی:</strong> پشتیبانی ساخت برای <strong>Windows</strong> (NSIS Setup)، <strong>macOS</strong> (DMG)، <strong>Android</strong> (Expo / React Native + <code>onnxruntime-react-native</code>) و <strong>iOS با ابزار xtool</strong> (بسته SwiftPM + WKWebView قابل ساخت روی WSL/Linux بدون نیاز به مک).</li>
    </ul>
  </li>
</ul>

<h2>۷. نقشه راه تبدیل به محصول بالینی (Production Roadmap)</h2>
<ol>
  <li><strong>پشتیبانی بومی از فرمت DICOM (.dcm) و NIfTI (.nii.gz):</strong> خواندن مستقیم تصاویر دستگاه‌های MRI با تنظیم پنجره کنتراست (Window/Level) و بازسازی سه‌بعدی حجمی تومور.</li>
  <li><strong>گواهی امضای دیجیتال EV Code Signing:</strong> امضای نصاب ویندوز و نوتاریزیشن اپل (Apple Notarization) برای حذف کامل هشدارهای SmartScreen و Gatekeeper.</li>
  <li><strong>ممیزی بالینی و استانداردهای پزشکی:</strong> دریافت تأییدیه‌های بالینی (اداره کل تجهیزات پزشکی IMED، استاندارد ISO 13485 و IEC 62304) و اعتبارسنجی چندمرکزی روی دستگاه‌های MRI ۱.۵ و ۳ تسلا.</li>
</ol>

<div class="warn">
  <strong>سلب مسئولیت پزشکی:</strong> این سامانه در وضعیت فعلی یک ابزار پژوهشی و کمک‌تشخیصی (CAD) است و نتایج آن باید صرفاً به عنوان نظر دوم در کنار تشخیص پزشک متخصص رادیولوژی مورد استفاده قرار گیرد.
</div>

</body>
</html>
"""

PROFESSOR_GUIDE_HTML = f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head><meta charset="UTF-8"><style>{COMMON_CSS}</style></head>
<body>

<div class="cover">
  <div class="badge">راهنمای جامع دفاع دانشگاهی و ارائه کد — ویژه ارائه به استاد</div>
  <h1>چگونه پروژه را به استاد ارائه دهیم و کدها را توضیح دهیم؟</h1>
  <p>سناریوی گام‌به‌گام ارائه، نحوه اجرای زنده (Live Demo)، تشریح فایل‌های کلیدی کد و پاسخ به ۱۰ سؤال چالشی استادان</p>
  <div class="meta-grid">
    <div class="meta-box"><strong>زمان پیشنهادی ارائه</strong>۱۰ تا ۱۵ دقیقه + ۵ دقیقه دمو</div>
    <div class="meta-box"><strong>نقطه قوت اصلی</strong>پروتکل Leak-Free + دقت ۹۸.۵۲٪</div>
    <div class="meta-box"><strong>مزیت مهندسی</strong>نصب آسان نسخه ۲ بدون نیاز به GPU</div>
  </div>
</div>

<h2>۱. سناریوی گام‌به‌گام صحبت در جلسه ارائه (اسلاید به اسلاید)</h2>
<ol>
  <li><strong>مقدمه و بیان مسئله (۲ دقیقه):</strong> بگویید هدف ما ساخت یک سامانه هوش مصنوعی است که فقط «وجود تومور» را نگوید، بلکه هم‌زمان <em>نوع تومور</em> (گلیوما، مننژیوما، هیپوفیز یا سالم) را تشخیص دهد و <em>مرز دقیق پیکسل‌به‌پیکسل</em> آن را برای پزشک مشخص کند.</li>
  <li><strong>چرا نتایج ما قابل اعتماد است؟ — تفکیک بیمار (۲ دقیقه):</strong> تأکید کنید که داده‌های ما از سه منبع معتبر جهانی (Figshare، TCGA-LGG و IXI) جمع‌آوری شده و تفکیک Train/Test کاملاً <strong>Patient-Disjoint (در سطح بیمار)</strong> بوده است؛ یعنی هیچ برشی از بیماران تست در آموزش نبوده تا از Data Leakage جلوگیری شود.</li>
  <li><strong>معماری و نوآوری مدل (۳ دقیقه):</strong> توضیح دهید که ۴ معماری پزشکی پیاده‌سازی و با <code>YOLO26x-seg</code> مقایسه شدند. مدل برگزیده <strong>ResNet34-TransUNet</strong> از ترکیب CNN (برای جزئیات بافت محلی) و 2D Transformer (برای درک تقارن دو نیمکره مغز) استفاده می‌کند و با وجود ۳ برابر پارامتر کمتر نسبت به YOLO، میانگین Dice ترکیبی ۷۹.۱۷٪ در برابر ۵۹.۶۸٪ کسب کرده و روی مغزهای سالم IXI، ۱۰۰٪ بدون خطای مثبت کاذب بوده است.</li>
  <li><strong>مهندسی استقرار و نسخه ۲ (۲ دقیقه):</strong> توضیح دهید که مدل PyTorch را به <strong>ONNX</strong> تبدیل کردیم (خطای عددی کمتر از ۴ میلیونیم) تا روی هر لپ‌تاپ معمولی و حتی موبایل بدون نیاز به GPU در ~۱۰۰ میلی‌ثانیه اجرا شود. همچنین نرم‌افزار را از نسخه ۱ (پایتون) به نسخه ۲ با <strong>React Native + TypeScript</strong> و نصاب ویندوز (Setup) ارتقا دادیم.</li>
  <li><strong>اجرای زنده / Live Demo (۳ دقیقه):</strong> نرم‌افزار نسخه ۲ را باز کنید، ابتدا روی دکمه <em>«نمونه سالم»</em> کلیک کنید تا استاد ببیند مدل هیچ خطای مثبت کاذبی ندارد (۹۶.۷٪ سالم)، سپس روی <em>«نمونه تومور»</em> کلیک کنید تا مرز فیروزه‌ای، کادر زرد، نقشه حرارتی و تشخیص گلیوما (۹۶.۹٪) نمایش داده شود. در نهایت تب <em>«معماری و نتایج علمی»</em> را نشان دهید.</li>
</ol>

<h2>۲. چگونه کدهای کلیدی پروژه را برای استاد توضیح دهیم؟</h2>

<h3>الف) فایل <code>fast_tumor_nn/models.py</code> — قلب هوش مصنوعی پروژه</h3>
<p>اگر استاد خواست کد مدل را ببیند، کلاس <code>ResNet34TransUNet</code> (خطوط ۴۷۰ تا ۵۴۵) را باز کنید و بگویید:</p>
<ul>
  <li><strong>Encoder:</strong> از <code>torchvision.models.resnet34</code> پیش‌آموزش‌دیده در ۴ مرحله (<code>layer1</code> تا <code>layer4</code>) برای استخراج ویژگی‌ها استفاده می‌کنیم.</li>
  <li><strong>TransformerBottleneck2D:</strong> خروجی <code>layer4</code> را به توکن‌های فضایی تبدیل می‌کنیم، کدگذاری مکانی دوبعدی سینوسی-کسینوسی اضافه می‌کنیم و از ۲ لایه Self-Attention عبور می‌دهیم تا دو نیمکره مغز با هم مقایسه شوند.</li>
  <li><strong>Decoder + Multi-Task:</strong> از ۴ مرحله <code>DecoderStage</code> مجهز به توجه <code>scSE</code> برای بازسازی ماسک استفاده می‌کنیم و هم‌زمان از خروجی تنگنا یک <code>cls_head</code> برای پیش‌بینی ۴ کلاس تومور می‌گیریم.</li>
</ul>

<div class="code-box">s0 = self.stem(xn)                  # H/2, 64ch  (ResNet-34 Stem)
s1..s4 = self.layer1..layer4(...)   # Multi-scale Encoder Features
b = self.transformer(self.trans_proj(s4))  # 2D Global Self-Attention
cls_logits = self.cls_head(b)       # 4-Class Tumor Classification
u4..u1 = self.d4..d1(b, s3..s0)     # scSE-Gated U-Net Decoder
mask_logits = self.d0(cat([u0, x])) # Pixel-level Segmentation Mask</div>

<h3>ب) فایل <code>fast_tumor_nn/data_pipeline.py</code> — تضمین نبود نشت داده</h3>
<p>به استاد نشان دهید که در خط ۹۸ این فایل، ابتدا شناسه یکتای بیماران (<code>unique_fig_pids</code>) استخراج و شافل می‌شوند و سپس بر اساس <strong>شناسه بیمار</strong> تقسیم می‌شوند، نه بر اساس برش تصویر. همچنین فایل <code>test-00000-of-00001.parquet</code> اصلاً در زمان آموزش بارگذاری نمی‌شود.</p>

<h3>پ) فایل <code>persian_tumor_app/export_onnx.py</code> — تبدیل مدل به فرمت قابل حمل</h3>
<p>توضیح دهید که یک <code>InferenceWrapper</code> نوشتیم که بردار بالینی صفر را به صورت خودکار تزریق می‌کند تا مدل فقط یک ورودی تصویر <code>[1, 3, 256, 256]</code> بگیرد، سپس با <code>torch.onnx.export</code> خروجی گرفته و در همان اسکریپت با <code>assert mask_diff &lt; 1e-3</code> تطابق عددی PyTorch و ONNX Runtime را اثبات کردیم.</p>

<h3>ت) فایل‌های <code>v2_react_native_ts/src/inference/onnxEngine.ts</code> و <code>App.tsx</code></h3>
<p>توضیح دهید که در نسخه ۲ هیچ وابستگی به پایتون وجود ندارد. کلاس <code>BrainTumorOnnxEngine</code> با <code>onnxruntime-web</code> مدل را بارگذاری می‌کند، تصویر را روی Canvas به ۲۵۶×۲۵۶ تغییر اندازه می‌دهد، به فرمت <code>CHW Float32 [0,1]</code> می‌برد، TTA افقی (تقارن تصویر) را اجرا می‌کند و سپس نقشه احتمال را با روش Bilinear به اندازه اصلی تصویر برمی‌گرداند و مرز (Contour) و نقشه حرارتی (Heatmap) را رندر می‌کند.</p>

<div class="page-break"></div>

<h2>۳. ده سؤال پرتکرار استادان در جلسه دفاع و بهترین پاسخ‌ها</h2>

<div class="qa-card">
  <div class="qa-q">سؤال ۱: چرا به جای یک مدل معروف مثل YOLO یا فقط U-Net ساده، از ResNet34-TransUNet استفاده کردید؟</div>
  <p class="qa-a"><strong>پاسخ:</strong> ما هر دو را دقیقاً آزمایش کردیم! YOLO26x-seg (با ۷۰ میلیون پارامتر) برای اشیای روزمره طراحی شده و در MRIهای Figshare دقت Dice آن به ۳۷.۶٪ افت کرد. U-Net ساده هم فقط دید محلی دارد. ترکیب ResNet-34 (ویژگی‌های غنی پیش‌آموزش‌دیده) با ترنسفورمر دوبعدی در تنگنا باعث می‌شود شبکه تقارن دو نیمکره مغز را ببیند و به دقت طبقه‌بندی ۹۸.۵۲٪ برسد.</p>
</div>

<div class="qa-card">
  <div class="qa-q">سؤال ۲: تفاوت معیارهای Dice، IoU و HD95 چیست و چرا فقط Accuracy گزارش نکردید؟</div>
  <p class="qa-a"><strong>پاسخ:</strong> در تصاویر MRI، تومور معمولاً کمتر از ۵٪ کل پیکسل‌ها است؛ بنابراین اگر مدلی کل تصویر را سیاه (سالم) پیش‌بینی کند باز هم Pixel Accuracy بالای ۹۵٪ می‌گیرد! به همین دلیل در پردازش تصاویر پزشکی از Dice و IoU (هم‌پوشانی ناحیه تومور) و HD95 (حداکثر خطای مرزی در صدک ۹۵) استفاده می‌کنیم.</p>
</div>

<div class="qa-card">
  <div class="qa-q">سؤال ۳: چگونه مطمئن شدید مدل روی داده‌های تست تقلب (Overfit / Data Leakage) نکرده است؟</div>
  <p class="qa-a"><strong>پاسخ:</strong> تقسیم‌بندی داده‌ها کاملاً Patient-Disjoint بوده است (۴۵ بیمار Figshare، ۲۲ بیمار TCGA-LGG و ۶۰ فرد سالم IXI به هیچ عنوان در آموزش نبوده‌اند). همچنین مدل را روی سه دیتاست با دستگاه‌ها و کنتراست‌های متفاوت سنجیدیم.</p>
</div>

<div class="qa-card">
  <div class="qa-q">سؤال ۴: TTA (Test-Time Augmentation) که در نرم‌افزار هست چه کاری انجام می‌دهد؟</div>
  <p class="qa-a"><strong>پاسخ:</strong> هنگام استنتاج، علاوه بر خود تصویر MRI، قرینه افقی آن را هم به شبکه می‌دهیم، خروجی قرینه را برمی‌گردانیم و میانگین دو نقشه احتمال را می‌گیریم. این کار نویز مرزی را کاهش و پایداری تشخیص را افزایش می‌دهد.</p>
</div>

<div class="qa-card">
  <div class="qa-q">سؤال ۵: چرا مدل را به ONNX تبدیل کردید و مستقیماً از PyTorch استفاده نکردید؟</div>
  <p class="qa-a"><strong>پاسخ:</strong> بسته PyTorch حجمی بالای ۱ تا ۲.۵ گیگابایت دارد و روی سیستم‌های فاقد GPU سنگین است. با تبدیل به ONNX (با خطای عددی ناچیز ۴e-6)، مدل فقط ۹۳ مگابایت است، روی CPU در حدود ۱۰۰ میلی‌ثانیه اجرا می‌شود و در ویندوز، مک، اندروید و iOS قابل استفاده است.</p>
</div>

<div class="qa-card">
  <div class="qa-q">سؤال ۶: اگر تصویر یک مغز سالم به سیستم بدهیم، آیا به اشتباه تومور تشخیص می‌دهد؟</div>
  <p class="qa-a"><strong>پاسخ:</strong> خیر. در ارزیابی روی ۶۰ فرد سالم مجموعه IXI، ویژگی (Specificity) مدل ۱۰۰٪ بوده است و علاوه بر آن یک آستانه حذف نویز پیکسلی (حداقل ۱۵ پیکسل در مقیاس ۲۵۶) نیز اعمال شده است.</p>
</div>

<div class="qa-card">
  <div class="qa-q">سؤال ۷: چرا در نسخه ۲ از پایتون به React Native + TypeScript مهاجرت کردید؟</div>
  <p class="qa-a"><strong>پاسخ:</strong> دو دلیل اصلی: اول قابلیت چندسکویی (یک کدبیس برای Windows، macOS، Android و iOS با xtool) و رابط کاربری بسیار مدرن‌تر؛ دوم حذف بوت‌لودر PyInstaller که در نسخه ۱ باعث هشدار کاذب آنتی‌ویروس می‌شد و جایگزینی آن با نصاب استاندارد ویندوز (NSIS Setup).</p>
</div>

<div class="qa-card">
  <div class="qa-q">سؤال ۸: این نرم‌افزار برای استفاده در بیمارستان واقعی چه کمبودهایی دارد؟</div>
  <p class="qa-a"><strong>پاسخ:</strong> پاسخ صادقانه و علمی باعث امتیاز بالا می‌شود: در فاز محصول بالینی باید پشتیبانی مستقیم از فایل‌های DICOM، تحلیل سه‌بعدی کل اسکن (3D Volumetric)، اعتبارسنجی روی دستگاه‌های MRI بیمارستان‌های داخلی و دریافت مجوزهای پزشکی (IMED/CE) اضافه شود.</p>
</div>

<div class="qa-card">
  <div class="qa-q">سؤال ۹: تابع خطای آموزش مدل چیست؟</div>
  <p class="qa-a"><strong>پاسخ:</strong> از ترکیب خطای قطعه‌بندی (Dice / BCE) برای مقابله با عدم تعادل شدید کلاس تومور و پس‌زمینه، به همراه Deep Supervision روی سطوح میانی رمزگشا و Cross-Entropy برای سر طبقه‌بندی چهارکلاسه استفاده شده است.</p>
</div>

<div class="qa-card">
  <div class="qa-q">سؤال ۱۰: اگر بخواهید دقت را باز هم بالاتر ببرید چه پیشنهادی دارید؟</div>
  <p class="qa-a"><strong>پاسخ:</strong> همان‌طور که در جدول نتایج ما دیده می‌شود، ترکیب (Ensemble) دو مدل ResNet34-TransUNet و EfficientNet-B0+CBAM میانگین Dice ترکیبی را از ۷۹.۱۷٪ به ۸۰.۱۸٪ می‌رساند. همچنین آموزش روی ورودی سه‌بعدی (2.5D یا 3D) با ترکیب برش‌های مجاور دقت تشخیص گلیوما را بیشتر می‌کند.</p>
</div>

</body>
</html>
"""


def render_pdfs():
    app = QApplication(sys.argv)
    jobs = [
        (REPORT_HTML, DESKTOP_DIR / "Gozaresh_Proje_Tashkhis_Tumor_Maghzi_FA.pdf", DOCS_DIR / "Gozaresh_Proje_Tashkhis_Tumor_Maghzi_FA.pdf"),
        (PROFESSOR_GUIDE_HTML, DESKTOP_DIR / "Rahnama_Erae_Be_Ostad_va_Tozih_Code_FA.pdf", DOCS_DIR / "Rahnama_Erae_Be_Ostad_va_Tozih_Code_FA.pdf"),
    ]

    view = QWebEngineView()
    layout = QPageLayout(
        QPageSize(QPageSize.PageSizeId.A4),
        QPageLayout.Orientation.Portrait,
        QMarginsF(14, 14, 14, 16),
        QPageLayout.Unit.Millimeter,
    )

    state = {"idx": 0}

    def start_next():
        if state["idx"] >= len(jobs):
            print("[OK] All Persian PDFs generated successfully!")
            app.quit()
            return
        html, out_desk, _ = jobs[state["idx"]]
        print(f"Rendering [{state['idx']+1}/{len(jobs)}]: {out_desk.name} ...")
        view.setHtml(html, QUrl("file:///"))

    def on_load_finished(ok: bool):
        if not ok:
            print("ERROR: Failed to load HTML into QtWebEngine")
            app.exit(1)
            return
        _, out_desk, out_doc = jobs[state["idx"]]
        view.page().printToPdf(str(out_desk), layout)

    def on_pdf_finished(file_path: str, success: bool):
        if not success:
            print(f"ERROR: Failed to write PDF: {file_path}")
            app.exit(1)
            return
        _, out_desk, out_doc = jobs[state["idx"]]
        out_doc.write_bytes(out_desk.read_bytes())
        sz_kb = out_desk.stat().st_size / 1024.0
        print(f"  -> Saved: {out_desk} ({sz_kb:.1f} KB)")
        state["idx"] += 1
        QTimer.singleShot(100, start_next)

    view.loadFinished.connect(on_load_finished)
    view.page().pdfPrintingFinished.connect(on_pdf_finished)
    start_next()
    sys.exit(app.exec())


if __name__ == "__main__":
    render_pdfs()
