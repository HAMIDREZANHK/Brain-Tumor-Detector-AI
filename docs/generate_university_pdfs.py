"""
Generate two clean, university-ready Persian (RTL) PDF documents on Desktop:
  1. Gozaresh_Kar_Proje_Daneshgahi_FA.pdf  (Starts with بسم الله, includes University, Author, Professor, clear AI explanation)
  2. Patch_Notes_v2.0_FA.pdf               (Detailed v2.0 Patch Notes + AI working details)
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

CSS = """
@page { size: A4; margin: 15mm 15mm 17mm 15mm; }
* { box-sizing: border-box; }
body {
  direction: rtl;
  text-align: right;
  font-family: "Tahoma", "Segoe UI", "Vazirmatn", sans-serif;
  color: #1e293b;
  font-size: 10.8pt;
  line-height: 1.9;
  margin: 0;
  padding: 0;
}
.bismillah {
  text-align: center;
  font-size: 15pt;
  font-weight: bold;
  color: #0f172a;
  margin-bottom: 14px;
  padding-bottom: 8px;
  border-bottom: 2px solid #0284c7;
}
.cover {
  background: linear-gradient(135deg, #0b132b 0%, #162447 55%, #0e7490 100%);
  color: #ffffff;
  border-radius: 14px;
  padding: 28px 30px;
  margin-bottom: 22px;
}
.cover .uni {
  display: inline-block;
  background: rgba(6, 182, 212, 0.22);
  border: 1px solid #38bdf8;
  color: #e0f2fe;
  padding: 4px 14px;
  border-radius: 20px;
  font-size: 10pt;
  font-weight: bold;
  margin-bottom: 12px;
}
.cover h1 { font-size: 19pt; margin: 0 0 8px 0; line-height: 1.55; }
.cover p { font-size: 10.5pt; color: #e2e8f0; margin: 4px 0; }
.meta-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 10px;
  margin-top: 18px;
}
.meta-box {
  background: rgba(255,255,255,0.12);
  border: 1px solid rgba(255,255,255,0.22);
  border-radius: 8px;
  padding: 9px 12px;
  font-size: 9.5pt;
}
.meta-box strong { display: block; color: #67e8f9; font-size: 8.8pt; margin-bottom: 2px; }

h2 {
  color: #0f172a;
  font-size: 13.5pt;
  border-right: 5px solid #0284c7;
  padding: 6px 12px;
  margin-top: 20px;
  margin-bottom: 10px;
  background: #f1f5f9;
  border-radius: 4px;
  page-break-after: avoid;
}
h3 {
  color: #0369a1;
  font-size: 11.2pt;
  margin-top: 13px;
  margin-bottom: 5px;
  page-break-after: avoid;
}
p { margin: 5px 0 9px 0; text-align: justify; }
ul, ol { margin: 5px 0 11px 0; padding-right: 22px; }
li { margin-bottom: 5px; }

.step-card {
  border: 1px solid #cbd5e1;
  border-right: 4px solid #06b6d4;
  border-radius: 8px;
  padding: 10px 14px;
  margin-bottom: 10px;
  background: #f8fafc;
  page-break-inside: avoid;
}
.step-title { color: #0e7490; font-weight: bold; font-size: 10.8pt; margin-bottom: 4px; }

table {
  width: 100%;
  border-collapse: collapse;
  margin: 12px 0 16px 0;
  font-size: 9.3pt;
  page-break-inside: avoid;
}
th {
  background: #0f172a;
  color: #f8fafc;
  padding: 8px 6px;
  border: 1px solid #334155;
  text-align: center;
}
td {
  padding: 7px 6px;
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
  padding: 11px 14px;
  margin: 12px 0;
  page-break-inside: avoid;
}
.warn {
  background: #fffbeb;
  border: 1px solid #fde68a;
  border-right: 5px solid #d97706;
  border-radius: 8px;
  padding: 11px 14px;
  margin: 12px 0;
  page-break-inside: avoid;
}
.page-break { page-break-before: always; }
"""

REPORT_HTML = f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head><meta charset="UTF-8"><style>{CSS}</style></head>
<body>

<div class="bismillah">به نام خداوند بخشنده و مهربان</div>

<div class="cover">
  <div class="uni">دانشگاه آزاد اسلامی واحد رشت</div>
  <h1>گزارش کار پروژه: سامانه هوشمند تشخیص و قطعه‌بندی تومور مغزی از تصاویر MRI</h1>
  <p>تشریح ساده، گام‌به‌گام و دقیق نحوه عملکرد هوش مصنوعی (ResNet34-TransUNet)، نتایج علمی و نرم‌افزار نسخه ۲.۰</p>
  <div class="meta-grid">
    <div class="meta-box"><strong>طراح و توسعه‌دهنده</strong>حمیدرضا نباتی حسن کیاده</div>
    <div class="meta-box"><strong>استاد مربوطه پروژه</strong>دکتر محمد مهدی دلیری</div>
    <div class="meta-box"><strong>معماری و نسخه</strong>ResNet34-TransUNet | نسخه ۲.۰</div>
  </div>
</div>

<h2>۱. مقدمه و معرفی پروژه</h2>
<p>
<strong>به نام خداوند بخشنده و مهربان.</strong> این پروژه در <strong>دانشگاه آزاد اسلامی واحد رشت</strong> توسط <strong>حمیدرضا نباتی حسن کیاده</strong> (طراح و توسعه‌دهنده) و زیر نظر استاد گرامی <strong>دکتر محمد مهدی دلیری</strong> (استاد مربوطه پروژه) به منظور طراحی و پیاده‌سازی یک سامانه هوشمند تشخیص تومور مغزی از روی تصاویر MRI انجام شده است.
</p>
<p>
در پزشکی مدرن، بررسی تصاویر MRI مغز برای تشخیص تومور کاری بسیار دقیق، زمان‌بر و حساس است. پزشک متخصص باید علاوه بر تشخیص اینکه آیا اصلاً توموری وجود دارد یا خیر، نوع تومور و مرز دقیق آن را نیز مشخص کند. هدف ما در این پروژه ساخت یک نرم‌افزار کاملاً فارسی و آفلاین بود که کاربر (پزشک یا پژوهشگر) تنها تصویر MRI را به آن بدهد و هوش مصنوعی در کمتر از یک ثانیه و بدون نیاز به کارت گرافیک، پاسخ دقیق همراه با تصویر رنگ‌آمیزی‌شده ناحیه تومور را نمایش دهد.
</p>

<h2>۲. این هوش مصنوعی دقیقاً چگونه کار می‌کند؟ (توضیح ساده و با جزئیات)</h2>
<p>
قلب این سامانه یک شبکه عصبی عمیق ترکیبی به نام <strong>ResNet34-TransUNet</strong> (دارای ۲۴.۵ میلیون پارامتر) است. این هوش مصنوعی دو کار را به صورت هم‌زمان انجام می‌دهد: اول می‌گوید تصویر متعلق به کدام یک از ۴ حالت (سالم، گلیوما، مننژیوما یا هیپوفیز) است، و دوم دقیقاً پیکسل‌های محل تومور را رنگ‌آمیزی و دور آن کادر می‌کشد. مسیر پردازش یک تصویر در ۶ گام ساده به شکل زیر است:
</p>

<div class="step-card">
  <div class="step-title">گام ۱: آماده‌سازی تصویر ورودی (Preprocessing)</div>
  تصویر MRI انتخاب‌شده (با هر فرمت PNG، JPG، BMP یا TIFF) به ابعاد استاندارد <strong>۲۵۶×۲۵۶ پیکسل</strong> تغییر اندازه داده می‌شود و روشنایی پیکسل‌ها به بازه عددی ۰ تا ۱ نرمال‌سازی می‌شود تا مدل در برابر تفاوت اندازه و روشنایی تصاویر پایدار باشد.
</div>

<div class="step-card">
  <div class="step-title">گام ۲: استخراج ویژگی‌های بافت مغز با شبکه ResNet-34 (رمزگذار / Encoder)</div>
  تصویر وارد شبکه معروف <strong>ResNet-34</strong> (پیش‌آموزش‌دیده روی ImageNet) می‌شود. این شبکه در ۵ مرحله پیاپی تصویر را بررسی می‌کند؛ لایه‌های ابتدایی لبه‌ها و شکل جمجمه را تشخیص می‌دهند و لایه‌های عمیق‌تر بافت غیرعادی و ساختار تومور را استخراج می‌کنند. وجود اتصالات پرشی (Residual Connections) در ResNet باعث می‌شود اطلاعات مهم در لایه‌های عمیق از بین نرود.
</div>

<div class="step-card">
  <div class="step-title">گام ۳: مقایسه کل مغز و تشخیص عدم تقارن با ترنسفورمر دوبعدی (2D Transformer)</div>
  در عمیق‌ترین بخش شبکه (Bottleneck)، یک <strong>ترنسفورمر دوبعدی (Multi-Head Self-Attention)</strong> قرار دارد. از آنجا که مغز سالم تقریباً متقارن است، این لایه تمام نقاط مغز را به صورت هم‌زمان با هم مقایسه می‌کند. برخلاف شبکه‌های معمولی که فقط اطراف هر پیکسل را می‌بینند، ترنسفورمر بلافاصله متوجه می‌شود که در یک نیمکره مغز توده‌ای وجود دارد که در نیمکره مقابل نیست!
</div>

<div class="step-card">
  <div class="step-title">گام ۴: تشخیص نوع تومور (شاخه طبقه‌بندی ۴کلاسه)</div>
  از ویژگی‌های عمیق مرحله قبل، یک شاخه طبقه‌بندی (Classification Head) جدا می‌شود و با استفاده از تابع Softmax، درصد احتمال هر یک از ۴ کلاس <strong>سالم (بدون تومور)</strong>، <strong>گلیوما (Glioma)</strong>، <strong>مننژیوما (Meningioma)</strong> و <strong>تومور هیپوفیز (Pituitary)</strong> را محاسبه می‌کند.
</div>

<div class="step-card">
  <div class="step-title">گام ۵: رسم دقیق مرز تومور روی تصویر (رمزگشای U-Net با توجه scSE)</div>
  هم‌زمان، بخش رمزگشا (Decoder) تصویر را دوباره مرحله‌به‌مرحله به اندازه اصلی برمی‌گرداند و به کمک <strong>اتصالات پرشی (Skip Connections)</strong> جزئیات دقیق مرزی را از ResNet-34 می‌گیرد. بلوک‌های توجه <strong>scSE</strong> باعث می‌شوند شبکه روی تومور تمرکز کند و بافت سالم را نادیده بگیرد. خروجی این بخش یک نقشه احتمال پیکسلی است که نرم‌افزار روی آن مرز فیروزه‌ای، کادر زرد و نقشه حرارتی رسم کرده و مساحت تومور را محاسبه می‌کند.
</div>

<div class="step-card">
  <div class="step-title">گام ۶: افزایش دقت در زمان اجرا (TTA) و حذف نویز</div>
  هنگام اجرا (با فعال بودن گزینه TTA)، تصویر یک بار به حالت عادی و یک بار به حالت قرینه افقی توسط هوش مصنوعی بررسی شده و میانگین دو خروجی محاسبه می‌شود. همچنین یک آستانه حذف نویز (حداقل ۱۵ پیکسل) مانع از آن می‌شود که نقاط بسیار ریز تصادفی به اشتباه تومور گزارش شوند.
</div>

<div class="page-break"></div>

<h2>۳. داده‌های آموزشی و مقایسه علمی مدل‌ها</h2>
<p>
مدل پایه ابتدا روی سه مجموعه داده معتبر بین‌المللی (<strong>Figshare</strong>، <strong>TCGA-LGG</strong> و <strong>IXI Healthy Controls</strong>) با تفکیک کامل در سطح بیمار (Patient-Disjoint — بدون هیچ‌گونه نشت داده بین آموزش و آزمون) آموزش داده شد و با سه معماری دیگر و مدل سنگین <code>YOLO26x-seg</code> مقایسه گردید:
</p>

<table>
  <thead>
    <tr>
      <th>معماری مدل</th>
      <th>تعداد پارامتر</th>
      <th>Figshare Dice</th>
      <th>دقت کلاس‌بندی</th>
      <th>TCGA Median Dice</th>
      <th>ویژگی سالم IXI</th>
      <th>میانگین ترکیبی</th>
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
      <td>Attention-UNet++</td>
      <td>۲.۴۲ میلیون</td>
      <td>۷۵.۰۵٪</td>
      <td>۹۲.۴۴٪</td>
      <td>۸۴.۶۱٪</td>
      <td>۱۰۰.۰٪</td>
      <td>۷۳.۵۰٪</td>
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

<h2>۴. آموزش تکمیلی روی داده‌های طبقه‌بندی جدید (رفع خطای مثبت کاذب)</h2>
<p>
در تست عملی روی مجموعه جدیدی از تصاویر MRI (شامل ۹٬۶۵۰ تصویر آموزش و ۲٬۴۱۴ تصویر آزمون در چهار پوشه <code>notumor</code>، <code>glioma</code>، <code>meningioma</code> و <code>pituitary</code> که فاقد ماسک پیکسلی بودند)، مشاهده شد که به دلیل تفاوت کنتراست و زاویه تصویربرداری، مدل اولیه روی بخشی از مغزهای سالم (<code>notumor</code>) خطای مثبت کاذب می‌دهد.
</p>
<p>
برای حل این مشکل بدون آنکه مدل توانایی قطعه‌بندی خود را فراموش کند، ابتدا نسخه پشتیبان کامل (Backup با قابلیت Restore یک‌کلیکه) گرفته شد و سپس یک <strong>آموزش تکمیلی نیمه‌نظارتی (Joint Semi-Supervised Fine-Tuning)</strong> به مدت ۸ ایپاک روی کارت گرافیک <strong>RTX 3060</strong> انجام شد:
</p>
<ul>
  <li>روی تصاویر سالم جدید (<code>notumor</code>): هم برچسب کلاس «سالم» و هم <strong>ماسک دقیق تماماً صفر</strong> آموزش داده شد.</li>
  <li>روی تصاویر توموردار بدون ماسک جدید: فقط خطای کلاس‌بندی اعمال شد تا به بخش قطعه‌بندی آسیب نرسد.</li>
  <li>هم‌زمان داده‌های ماسک‌دار قبلی در هر ایپاک مجدداً مرور (Replay) شدند تا دقت رسم مرز تومور کاملاً حفظ شود.</li>
</ul>

<table>
  <thead>
    <tr>
      <th>معیار ارزیابی روی ۲٬۴۱۴ تصویر تست جدید (Images\Test)</th>
      <th>قبل از آموزش تکمیلی</th>
      <th>بعد از آموزش تکمیلی</th>
    </tr>
  </thead>
  <tbody>
    <tr class="highlight">
      <td>تشخیص درست ماسک خالی در مغزهای سالم (notumor — ۴۸۷ تصویر)</td>
      <td>۳۲.۰۳٪</td>
      <td>۱۰۰.۰۰٪ (۴۸۷ از ۴۸۷ سالم!)</td>
    </tr>
    <tr>
      <td>دقت کلاس‌بندی تصاویر سالم (notumor)</td>
      <td>۱۹.۹۲٪</td>
      <td>۹۹.۱۸٪</td>
    </tr>
    <tr class="highlight">
      <td>دقت کل طبقه‌بندی ۴کلاسه (۲٬۴۱۴ تصویر)</td>
      <td>۶۸.۲۷٪</td>
      <td>۹۶.۱۱٪</td>
    </tr>
    <tr>
      <td>نرخ شناسایی وجود تومور در تصاویر توموردار</td>
      <td>۹۴.۱۹٪</td>
      <td>۹۶.۰۰٪</td>
    </tr>
    <tr>
      <td>حفظ دقت قطعه‌بندی روی مجموعه ارزیابی ماسک‌دار اصلی (Pos Dice)</td>
      <td>۸۰.۰۹٪</td>
      <td>۷۸.۷۴٪ (حفظ کامل قطعه‌بندی)</td>
    </tr>
  </tbody>
</table>

<h2>۵. پیاده‌سازی نرم‌افزار و استقرار آفلاین (ONNX + نسخه ۲.۰)</h2>
<p>
برای اجرای سریع نرم‌افزار روی هر رایانه معمولی بدون نیاز به نصب Python یا کارت گرافیک، مدل نهایی به فرمت استاندارد <strong>ONNX</strong> (حجم ۹۳.۵ مگابایت) با خطای عددی بسیار ناچیز (<code>۰.۰۰۰۰۰۵</code>) تبدیل شد. نرم‌افزار در نسخه ۲.۰ با <strong>React Native + TypeScript</strong> بازنویسی شد و به صورت نصاب رسمی ویندوز (<code>BrainTumorDetector_v2.0_Setup.exe</code>) همراه با پشتیبانی ساخت برای macOS، Android و iOS (با ابزار <code>xtool</code>) آماده گردید.
</p>

<div class="warn">
  <strong>یادآوری پزشکی:</strong> این نرم‌افزار به عنوان یک سامانه کمک‌تشخیصی پژوهشی و دانشگاهی طراحی شده است و خروجی آن جهت کمک به بررسی اولیه است و جایگزین نظر پزشک متخصص رادیولوژی نمی‌شود.
</div>

</body>
</html>
"""

PATCH_NOTES_HTML = f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head><meta charset="UTF-8"><style>{CSS}</style></head>
<body>

<div class="bismillah">به نام خداوند بخشنده و مهربان</div>

<div class="cover">
  <div class="uni">دانشگاه آزاد اسلامی واحد رشت  |  یادداشت‌های انتشار (Patch Notes)</div>
  <h1>نسخه ۲.۰ سامانه هوشمند تشخیص تومور مغزی از تصاویر MRI</h1>
  <p>شرح کامل تغییرات نسخه ۲.۰ نسبت به نسخه ۱.۰، نحوه عملکرد هوش مصنوعی و ارتقای دقت روی داده‌های جدید</p>
  <div class="meta-grid">
    <div class="meta-box"><strong>طراح و توسعه‌دهنده</strong>حمیدرضا نباتی حسن کیاده</div>
    <div class="meta-box"><strong>استاد مربوطه پروژه</strong>دکتر محمد مهدی دلیری</div>
    <div class="meta-box"><strong>وضعیت نسخه</strong>نسخه ۲.۰.۰ (همراه با نصاب Setup)</div>
  </div>
</div>

<h2>۱. خلاصه عملکرد هوش مصنوعی در نسخه ۲.۰</h2>
<p>
این سامانه با استفاده از مدل ترکیبی <strong>ResNet34-TransUNet</strong> (بهینه‌شده در قالب فایل آفلاین <strong>ONNX</strong> با حجم ۹۳.۵ مگابایت) در هر اجرا ۶ مرحله را طی می‌کند: استانداردسازی تصویر MRI به ۲۵۶×۲۵۶، استخراج ویژگی‌های بافتی توسط ResNet-34، بررسی تقارن دو نیمکره مغز توسط ترنسفورمر دوبعدی، طبقه‌بندی در ۴ گروه (سالم، گلیوما، مننژیوما، هیپوفیز)، بازسازی دقیق مرز تومور توسط رمزگشای U-Net مجهز به توجه scSE، و در نهایت میانگین‌گیری دوگذره (TTA) و حذف نویز مرزی.
</p>

<h2>۲. تغییرات و بهبودهای کلیدی نسخه ۲.۰ نسبت به نسخه ۱.۰</h2>
<ul>
  <li><strong>مهاجرت کامل به React Native + TypeScript:</strong> بازنویسی کامل نرم‌افزار از Python/PySide6 (نسخه ۱ آرشیوشده در <code>BrainTumorDetector_v1.0_OpenSource.zip</code>) به رابط مدرن، سریع و کاملاً فارسی راست‌به‌چپ (RTL).</li>
  <li><strong>آموزش تکمیلی هوش مصنوعی (Semi-Supervised Fine-Tuning):</strong> آموزش تکمیلی مدل روی ۹٬۶۵۰ تصویر جدید با حفظ داده‌های ماسک‌دار قبلی. نتیجه روی ۲٬۴۱۴ تصویر تست جدید: جهش تشخیص درست مغز سالم (<code>notumor</code>) از <strong>۳۲.۰۳٪ به ۱۰۰.۰۰٪</strong> و جهش دقت کل کلاس‌بندی از <strong>۶۸.۲۷٪ به ۹۶.۱۱٪</strong>.</li>
  <li><strong>سیستم پشتیبان‌گیری و بازگردانی (Backup &amp; Restore):</strong> ذخیره کامل نسخه قبل از آموزش جدید همراه با فایل یک‌کلیکه <code>RESTORE_NOW.bat</code> برای بازگشت فوری در صورت نیاز.</li>
  <li><strong>رابط کاربری بسیار زیباتر و کاربرپسندتر:</strong>
    <ul>
      <li>قابلیت تغییر <strong>تم تیره و روشن (Dark / Light Clinical Mode)</strong>.</li>
      <li>سه تب منظم: <em>تشخیص هوشمند</em>، <em>تاریخچه بررسی‌ها</em> و <em>معماری و نتایج علمی</em>.</li>
      <li>افزودن دکمه‌های <strong>نمونه آزمایشی یک‌کلیکه</strong> (نمونه سالم / نمونه تومور) برای تست و ارائه سریع به استاد.</li>
      <li>افزودن اسلایدرهای آنی <strong>حساسیت تشخیص (Threshold)</strong> و <strong>شفافیت رنگ تومور</strong> + خروجی گزارش تصویری PNG.</li>
    </ul>
  </li>
  <li><strong>نصاب اختصاصی ویندوز بدون بوت‌لودر PyInstaller:</strong> ساخت نصاب فارسی <code>BrainTumorDetector_v2.0_Setup.exe</code> با کامپایلر رسمی C# / .NET (بدون بسته‌بندی UPX و بدون بوت‌لودر خوداستخراج PyInstaller که عامل اصلی هشدار کاذب آنتی‌ویروس‌هاست) به همراه میانبر دسکتاپ، منوی استارت و Uninstaller رسمی.</li>
  <li><strong>پشتیبانی چندسکویی (Cross-Platform):</strong> آماده برای Windows (Setup)، macOS (DMG)، Android (Expo / React Native) و iOS از طریق ابزار <code>xtool</code>.</li>
  <li><strong>پاکسازی کامل پروژه:</strong> حذف تمامی فایل‌ها و مدل‌های قدیمی SNN و نگهداری صرفاً مدل‌های استاندارد شبکه عصبی عمیق.</li>
</ul>

<div class="callout">
  <strong>اطلاعات اعتبارسنجی نسخه ۲.۰:</strong> تطابق عددی مدل ONNX با PyTorch با حداکثر خطای <code>۰.۰۰۰۰۰۵</code> تأیید شده است و در تست مستقیم ONNX روی ۲۰ نمونه جدید از هر چهار کلاس <code>Images\Test</code>، دقت تشخیص و کلاس‌بندی <strong>۲۰ از ۲۰ (۱۰۰٪)</strong> ثبت گردید.
</div>

</body>
</html>
"""


def main():
    app = QApplication(sys.argv)
    jobs = [
        (
            REPORT_HTML,
            DESKTOP_DIR / "Gozaresh_Kar_Proje_Daneshgahi_FA.pdf",
            DOCS_DIR / "Gozaresh_Kar_Proje_Daneshgahi_FA.pdf",
        ),
        (
            PATCH_NOTES_HTML,
            DESKTOP_DIR / "Patch_Notes_v2.0_FA.pdf",
            DOCS_DIR / "Patch_Notes_v2.0_FA.pdf",
        ),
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
            print("[OK] University Report & Patch Notes PDFs generated!")
            app.quit()
            return
        html, out_desk, _ = jobs[state["idx"]]
        print(f"Rendering [{state['idx']+1}/{len(jobs)}]: {out_desk.name} ...")
        view.setHtml(html, QUrl("file:///"))

    def on_load(ok: bool):
        if not ok:
            app.exit(1)
            return
        _, out_desk, _ = jobs[state["idx"]]
        view.page().printToPdf(str(out_desk), layout)

    def on_pdf(path: str, ok: bool):
        if not ok:
            app.exit(1)
            return
        _, out_desk, out_doc = jobs[state["idx"]]
        out_doc.write_bytes(out_desk.read_bytes())
        print(f"  -> Saved: {out_desk} ({out_desk.stat().st_size / 1024:.1f} KB)")
        state["idx"] += 1
        QTimer.singleShot(100, start_next)

    view.loadFinished.connect(on_load)
    view.page().pdfPrintingFinished.connect(on_pdf)
    start_next()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
