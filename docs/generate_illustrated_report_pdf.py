"""
Generate a concise, easy-to-understand, illustrated Persian (RTL) university report PDF on Desktop:
  C:\\Users\\HAMIDREZANHK\\Desktop\\Gozaresh_Kar_Proje_Daneshgahi_FA.pdf
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QMarginsF, QUrl
from PySide6.QtGui import QPageLayout, QPageSize
from PySide6.QtWidgets import QApplication
from PySide6.QtWebEngineWidgets import QWebEngineView

DESKTOP_DIR = Path(r"C:\Users\HAMIDREZANHK\Desktop")
DOCS_DIR = Path(r"C:\Download\brain_tumor\docs")
RES_DIR = Path(r"C:\Download\brain_tumor\fast_tumor_nn\results")
FIG_DIR = DOCS_DIR / "figures"


def uri(path: Path) -> str:
    return path.resolve().as_uri()


CSS = """
@page { size: A4; margin: 13mm 14mm 14mm 14mm; }
* { box-sizing: border-box; }
body {
  direction: rtl;
  text-align: right;
  font-family: "Tahoma", "Segoe UI", "Vazirmatn", sans-serif;
  color: #1e293b;
  font-size: 10.4pt;
  line-height: 1.82;
  margin: 0;
  padding: 0;
}
.bismillah {
  text-align: center;
  font-size: 14.5pt;
  font-weight: bold;
  color: #1e1033;
  margin-bottom: 10px;
  padding-bottom: 6px;
  border-bottom: 2px solid #9333ea;
}
.cover {
  background: linear-gradient(135deg, #05040a 0%, #170b2e 55%, #7e22ce 100%);
  color: #ffffff;
  border: 1.5px solid #a855f7;
  border-radius: 12px;
  padding: 20px 24px;
  margin-bottom: 14px;
}
.cover-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
}
.cover-logo {
  width: 68px;
  height: 68px;
  background: #ffffff;
  border: 2px solid #c084fc;
  border-radius: 14px;
  padding: 5px;
  flex-shrink: 0;
}
.cover-logo img { width: 100%; height: 100%; object-fit: contain; display: block; }
.cover .uni {
  display: inline-block;
  background: rgba(168, 85, 247, 0.25);
  border: 1px solid #c084fc;
  color: #f3e8ff;
  padding: 3px 12px;
  border-radius: 18px;
  font-size: 9.5pt;
  font-weight: bold;
  margin-bottom: 8px;
}
.cover h1 { font-size: 16.5pt; margin: 0 0 6px 0; line-height: 1.45; }
.cover p { font-size: 9.8pt; color: #e9d5ff; margin: 2px 0; }
.meta-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8px;
  margin-top: 12px;
}
.meta-box {
  background: rgba(168, 85, 247, 0.14);
  border: 1px solid rgba(192, 132, 252, 0.35);
  border-radius: 7px;
  padding: 7px 10px;
  font-size: 9pt;
}
.meta-box strong { display: block; color: #d8b4fe; font-size: 8.3pt; }

h2 {
  color: #1e1033;
  font-size: 12.2pt;
  border-right: 4px solid #9333ea;
  padding: 4px 10px;
  margin-top: 14px;
  margin-bottom: 7px;
  background: #f5f3ff;
  border-radius: 4px;
  page-break-after: avoid;
}
p { margin: 4px 0 8px 0; text-align: justify; }
ul { margin: 4px 0 8px 0; padding-right: 20px; }
li { margin-bottom: 3px; }

.flow-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 7px;
  margin: 8px 0 10px 0;
  page-break-inside: avoid;
}
.flow-node {
  background: #0a0614;
  color: #f5f3ff;
  border: 1px solid #a855f7;
  border-radius: 8px;
  padding: 8px 9px;
  text-align: center;
  font-size: 8.7pt;
}
.flow-node .num {
  display: inline-block;
  background: #9333ea;
  color: #fff;
  width: 20px;
  height: 20px;
  line-height: 20px;
  border-radius: 50%;
  font-weight: bold;
  margin-bottom: 3px;
}
.flow-node strong { display: block; color: #c084fc; font-size: 9.2pt; margin-bottom: 2px; }

.info-box {
  background: #faf5ff;
  border: 1px solid #d8b4fe;
  border-right: 4px solid #9333ea;
  border-radius: 8px;
  padding: 9px 12px;
  margin: 8px 0 10px 0;
  page-break-inside: avoid;
}

.fig-box {
  border: 1px solid #cbd5e1;
  border-radius: 9px;
  padding: 8px;
  margin: 10px 0 12px 0;
  background: #ffffff;
  text-align: center;
  page-break-inside: avoid;
}
.fig-box img { max-width: 100%; height: auto; border-radius: 6px; display: block; margin: 0 auto; }
.fig-cap { font-size: 8.8pt; color: #475569; margin-top: 6px; font-weight: bold; }

.bar-chart {
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-radius: 9px;
  padding: 10px 12px;
  margin: 8px 0 10px 0;
  page-break-inside: avoid;
}
.bar-row { margin-bottom: 8px; }
.bar-lbl { font-size: 9.2pt; font-weight: bold; color: #0f172a; margin-bottom: 3px; }
.bar-line { display: flex; align-items: center; gap: 8px; font-size: 8.5pt; margin-bottom: 2px; }
.bar-tag { width: 88px; color: #475569; }
.bar-bg { flex: 1; height: 12px; background: #e2e8f0; border-radius: 6px; overflow: hidden; }
.bar-val-before { height: 100%; background: #94a3b8; border-radius: 6px; }
.bar-val-after { height: 100%; background: linear-gradient(90deg, #7e22ce, #c084fc); border-radius: 6px; }
.bar-pct { width: 48px; font-weight: bold; text-align: left; }

table { width: 100%; border-collapse: collapse; margin: 8px 0 12px 0; font-size: 9pt; page-break-inside: avoid; }
th { background: #0d071a; color: #f3e8ff; padding: 6px 5px; border: 1px solid #4c1d95; text-align: center; }
td { padding: 5px 5px; border: 1px solid #d8b4fe; text-align: center; }
tr:nth-child(even) td { background: #faf5ff; }
tr.highlight td { background: #f3e8ff; font-weight: bold; color: #3b0764; }

.student-box {
  background: #faf5ff;
  border: 1.5px solid #a855f7;
  border-right: 5px solid #7e22ce;
  border-radius: 10px;
  padding: 13px 16px;
  margin: 10px 0 14px 0;
  font-size: 9.8pt;
  line-height: 1.85;
  white-space: pre-wrap;
}
.warn {
  background: #fffbeb;
  border: 1px solid #fde68a;
  border-right: 4px solid #d97706;
  border-radius: 8px;
  padding: 8px 12px;
  margin-top: 10px;
  font-size: 9.2pt;
  page-break-inside: avoid;
}
.page-break { page-break-before: always; }
"""


def build_html() -> str:
    img_logo = uri(FIG_DIR / "dev_logo.png")
    img_4cls = uri(FIG_DIR / "live_v2_4class_showcase.png")
    img_dash = uri(RES_DIR / "architecture_benchmark_dashboard.png")
    img_figshare = uri(RES_DIR / "figshare_test_comparison_vs_yolo26x.png")
    img_3d = uri(RES_DIR / "brain_tumor_3d_reconstruction_matplotlib.png")

    return f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head><meta charset="UTF-8"><style>{CSS}</style></head>
<body>

<div class="bismillah">به نام خداوند بخشنده و مهربان</div>

<div class="cover">
  <div class="cover-top">
    <div>
      <div class="uni">دانشگاه آزاد اسلامی واحد رشت</div>
      <h1>گزارش کار پروژه: سامانه هوشمند تشخیص تومور مغزی از روی عکس MRI</h1>
      <p>توضیح ساده، روان و مصور نحوه کارکرد هوش مصنوعی، مقایسه با YOLO26x و نرم‌افزار فارسی نسخه ۲.۰</p>
    </div>
    <div class="cover-logo"><img src="{img_logo}" alt="Developer Logo" /></div>
  </div>
  <div class="meta-grid">
    <div class="meta-box"><strong>طراح و توسعه‌دهنده</strong>حمیدرضا نباتی حسن کیاده</div>
    <div class="meta-box"><strong>استاد مربوطه پروژه</strong>دکتر محمد مهدی دلیری</div>
    <div class="meta-box"><strong>مدل و نرم‌افزار</strong>ResNet34-TransUNet | نسخه ۲.۰</div>
  </div>
</div>

<h2>یادداشت و توضیحات مستقیم دانشجو خطاب به استاد</h2>
<div class="student-box">به نام خدا
درود استاد
من حمیدرضا نباتی هستم و این توضیحات مربوط به پروژه رو خودم دارم می‌نویسم
متأسفانه به خاطر تداخلی که کلاس تعمیرات لپ‌تاپ مجتمع پل، توی مطهری، نزدیک به صیقلان ، با کلاس شما داشته ، نمی‌تونم برای ارائهٔ حضوری حاضر بشم
من رو بابت این مورد ببخشید 
پروژه مربوط می‌شه به تعلیم یک هوش مصنوعی برای تشخیص تومور از عکس های MRI مغز
که این عنوان پروژه رو تو SMS ازتون پرسیدم و شما تأیید کردین
پیشتر می‌خواستم برای کسب و کار شرکت خودم " شرکت تولیدی و بسته‌بندی سبزیجات سبزچوم " یک مدل هوش مصنوعی برای حسابداری درست کنم که با مختلف شما مواجه شد

یکی از دلایلی که شروع پروژه این‌قدر طول کشید این بود که نیاز به یک حساب هوش مصنوعی داشتم که بتونه در VS Code بهم کمک کنه و به دلیل این‌که تحریم هستیم ، تغییر Region حساب Google یکم طول کشید

من از هوش مصنوعی Antigravity که ساخت شرکت Google هست برای ساخت این پروژه استفاده کردم ، یک اشتراک Pro به مدت 6 ماه خریداری کردم و خدا رو شکر جز حساب هایی که به دلیل ایرانی بودن بن شده بودن ، بن نشد

این پروژه 2 نسخهٔ متفاوت داره که در ادامه توضیح می‌دم

هوش مصنوعی ای که تعلیم دادم 4 نوع برای تصاویر MRI تشخیص متفاوت داره:
گلیوما
مننژیوما
هیپوفیز
این پروژه امکان این رو داره که محل تومور مغزی رو با یک نقشهٔ حرارتی نشون بده
در نرم‌افزار " که براتون در Telegram خواهم فرستاد " نقشهٔ حرارتی به 3 بخش تقسیم شده
خط فیروزه ای: مرز دقیق تومور
کادر زرد: محدودهٔ شناسایی شده 
پوشش قرمز: بافت مشکوک به تومور

طرز کار این هوش مصنوعی به 6 بخش تقسیم شده
1" مرتب سازی عکس:
تصویر باید به صورت اندازهٔ استانداردی برسه و نورش تنظیم بشه ، " 256 × 256 "
2" دیدن بافت ها " بخش مربوط به معماری " ( در ادامه توضیح خواهم داد ):
بافت های مغز و بخش هایی که مشکوک هستن رو در 5 مرحله برسی می‌کنه " شروع با جزئیات و پایان با کلیات "
یعنی توی هر مرحله اندازهٔ تصویر نصف می‌شه و تعداد فیلتر ها بیشتر می‌شه
به بیان دیگه:
مرحلهٔ 1: اندازهٔ 128 × 128 همراه با 64 فیلتر
یعنی لبه ها و خطوط رو ساده برسی می‌کنه و فقط می‌خواد بدونه که مرز جمجمه تا چه حد هستش
مرحلهٔ 2: اندازهٔ 64 × 64 همراه با 64 فیلتر
یعنی بافت های ریز و لبه های ضریف 
برای کنار هم گذاشتن خطوط ساده که بتونه چین خوردگی های سطحی مغز رو تشخیص بده
مرحلهٔ 3: اندازهٔ 32 × 32 همراه با 128 فیلتر
برای الگو ها و اشکال میانی ، یعنی این‌که تشخیص بده که بافت های سالم و بافت های غیر سالم کدوم ها هستن
مرحلهٔ 4: اندازهٔ 16 × 16 همراه با 256 فیلتر
ساختار بزرگ تر ، یعنی تشخیص بخش های اصلی مغز و شکل تقریبی یک تودهٔ غیر عادی
مرحلهٔ 5: اندازهٔ 8 × 8 همراه با 512 فیلتر 
مرحلهٔ آخر کار که تشخیص بده که واقعأ توده ای در تصویر وجود داره یا نه ، این‌که چه شکلیه و در کدوم موقعیت تصویر قرار داره
به طور خلاصه در این معماری ، تصویر طی 5 مرحله نصف می‌شه و تعداد کانال ها هم دو برابر می‌شن ، مراحل اول از تشخیص لبه ها و بافت ها شروع می‌شن و مراحل آخر ساختار کلی تومور رو تشخیص می‌دن

3" مقایسهٔ دو طرف تصویر مغز که تشخیص بدیم کاملآ تصویر متقارن هست یا نه

4" این‌که چه توموری در تصویر تشخیص داده می‌شه " گلیوما و مننژیوما و هیپوفیز " و یا تشخیص داده نمی‌شه " مغز سالم " 

5" رسم مرز و موقعیت و رنگ آمیزی محل تومور

6" در مرحلهٔ آخر تصویر قرینه می‌شه تا خطای تصادفی حذف بشه

یه توضیح خلاصه دربارهٔ مدل رقیب و قدرتمند " YOLO26X "

من برای مقایسه مدل خودم ، از یه مدل خیلی قدرتمند استفاده کردم به نام YOLO26X 
اسم این مدل به معنای این هستش که " فقط یک بار نگاه کن " یا " You Only Look Once "
مدلی که با یک بار نگاه کردن ، اشیاء رو پیدا می‌کنه
جدید ترین نسخهٔ و قوی ترین نسخه 26X نام داره
عدد 26 به معنای جدید بودن یا قدیمی بودن نسخه و عبارت X به معنای قدرتمند بودن یا Lite بودن نسخه

تا به این‌جا دربارهٔ نسخهٔ 1 صحبت کردم ولی نسخهٔ 1 در برسی تصاویر MRI مغز های سالم ، به مشکل برخورده بود و مغز های سالم رو همراه با تومور تشخیص می‌داد
من تصاویر مربوط به مغز های بدون تومور رو برای تعلیم دادم تا دقت تشخیص برای شناسایی مغز سالم بالا تر بره
نتیجه نزدیک به 70% رشد برای تشخیص مغز سالم بود

می‌رسیم به ساختار پروژه فایل Models.py
خط 470
مدل ResNet34 ویژگی هایی که مربوط به تصویر می‌شه رو می‌خونه
و Transformer Bottleneck 2D تقارن مربوط به چپ و راست مغز رو برسی می‌کنه که این‌جا تشخیص می‌ده که مغز سالمه یا یکی از سه حالت های تومور رو داره
این کار رو به این صورت انجام می‌ده که مانند حرف U تصویر رو " اول سمت چپ " تصویر رو به مرور کوچیک می‌کنه تا تشخیص بده تو تصویر چی وجود داره
و بعدش دقیقاً مثل سمت راست ، تصویر رو به مرور بزرگ می‌کنه تا محل تومور رو تشخیص بده ، این‌که واقعأ تومور وجود داره یا نه
مثل رابطهٔ درجهٔ دوم می‌مونه
F(x) = ax² +bx + c
ولی این کار رو به کمک scSE هم انجام می‌ده که حساسیت بین موقعیت های مهم در تصویر رو کم و زیاد کنه
یعنی عملاً قرار نیست که کل تصویر پردازش بشه و scSE بخش های مهم رو به نوعی Highlight می‌کنه که اون جا ها بیشتر برسی بشن

فایل Data_pipeline.py
خط 98
این فایل داده ها رو آماده می‌کنه و اول کد بیمار ها رو جدا می‌کنه و بر اساس بیمار ها تقسیم می‌کنیم نه بر اساس عکس ها و فایل Test این‌جا ذخیره نمی‌شه که هیچ اطلاعاتی Leak نشه

فایل Finrtune_classification_image.py 
این فایل ، فایل مربوط به تصاویر Notumor هستش که برای این نوع تصاویر ماسک تماما صفر اختصاص دادیم

فایل export_onnx.py
فایل مربوط به تبدیل مدل سنگین کتابخانه های Python به مدل سبک ONNX 
دلیل: حجم بالای 2GB از Pytorch و نصب نسبتأ سخت
وقتی به ONNX تبدیل می‌شه ، قابلیت اجرای کاملآ Offline روی Windows رو بدون کارت گرافیک های دارای هوش مصنوعی در حدود 100ms اجرا می‌کنه</div>

<div class="page-break"></div>

<h2>۱. خلاصه فنی و مصور پروژه</h2>
<p>
<strong>به نام خداوند بخشنده و مهربان.</strong> این پروژه در <strong>دانشگاه آزاد اسلامی واحد رشت</strong> توسط <strong>حمیدرضا نباتی حسن کیاده</strong> (طراح و توسعه‌دهنده) و زیر نظر <strong>دکتر محمد مهدی دلیری</strong> (استاد مربوطه پروژه) ساخته شده است.
</p>
<p>
هدف ما ساخت یک نرم‌افزار فارسی و ساده بود که شما فقط یک عکس MRI مغز به آن بدهید و هوش مصنوعی در کمتر از یک ثانیه (بدون نیاز به اینترنت و بدون نیاز به کارت گرافیک) دو کار را هم‌زمان انجام دهد:
</p>
<ul>
  <li><strong>تشخیص نوع تصویر:</strong> بگوید مغز <strong>سالم</strong> است یا تومور دارد، و اگر تومور دارد از کدام نوع است (<strong>گلیوما</strong>، <strong>مننژیوما</strong> یا <strong>هیپوفیز</strong>).</li>
  <li><strong>مشخص کردن دقیق جای تومور:</strong> دقیقاً دور تومور خط فیروزه‌ای و کادر زرد بکشد، مساحت آن را حساب کند و نقشه حرارتی نشان دهد.</li>
</ul>

<h2>۲. این هوش مصنوعی چطور کار می‌کنه؟ (خیلی ساده در ۶ قدم)</h2>
<p>
مغز این نرم‌افزار مدلی به نام <strong>ResNet34-TransUNet</strong> است که مثل یک پزشک دیجیتال، عکس MRI را در ۶ قدم بررسی می‌کند:
</p>

<div class="flow-grid">
  <div class="flow-node"><div class="num">۱</div><strong>مرتب‌سازی عکس</strong>عکس را به اندازه استاندارد ۲۵۶×۲۵۶ می‌آورد و نورش را تنظیم می‌کند.</div>
  <div class="flow-node"><div class="num">۲</div><strong>دیدن بافت‌ها (ResNet-34)</strong>بافت‌های مغز و بخش‌های مشکوک را در ۵ مرحله عمیق بررسی می‌کند.</div>
  <div class="flow-node"><div class="num">۳</div><strong>مقایسه دو طرف مغز</strong>لایه ترنسفورمر چپ و راست مغز را مقایسه می‌کند تا توده نامتقارن را پیدا کند!</div>
  <div class="flow-node"><div class="num">۴</div><strong>تشخیص نوع تومور</strong>احتمال ۴ حالت (سالم، گلیوما، مننژیوما، هیپوفیز) را به درصد حساب می‌کند.</div>
  <div class="flow-node"><div class="num">۵</div><strong>رسم دقیق مرز (U-Net)</strong>دقیقاً پیکسل‌های تومور را رنگ‌آمیزی می‌کند و دور آن کادر می‌کشد.</div>
  <div class="flow-node"><div class="num">۶</div><strong>دوباره‌چک کردن (TTA)</strong>عکس را یک بار هم برعکس (قرینه) چک می‌کند تا خطای تصادفی حذف شود.</div>
</div>

<p style="margin-top:6px;">
<strong>۵ مرحله بررسی بافت در ResNet-34 (از جزئیات ریز تا دید کلی):</strong> در گام ۲، عکس <code>256×256</code> طی ۵ مرحله پیاپی کوچک‌تر ولی عمیق‌تر بررسی می‌شود (شبیه خواندن کتاب از حروف تا درک کل داستان) و بعد رمزگشای U-Net از هر ۵ سطح برای رسم دقیق مرز تومور کمک می‌گیرد:
</p>
<table>
  <thead>
    <tr>
      <th>مرحله</th>
      <th>بخش در کد</th>
      <th>ابعاد</th>
      <th>تعداد فیلتر</th>
      <th>دقیقاً چه چیزی را می‌بیند؟</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>۱</td><td><code>stem</code></td><td>۱۲۸×۱۲۸</td><td>۶۴</td><td>لبه‌های ساده، مرز جمجمه و نقاط روشن و تاریک اولیه</td></tr>
    <tr><td>۲</td><td><code>layer1</code></td><td>۶۴×۶۴</td><td>۶۴</td><td>بافت‌های ریز و چین‌خوردگی‌های سطحی مغز</td></tr>
    <tr><td>۳</td><td><code>layer2</code></td><td>۳۲×۳۲</td><td>۱۲۸</td><td>تفاوت بافت سالم مغز با لکه‌ها و نواحی مشکوک</td></tr>
    <tr><td>۴</td><td><code>layer3</code></td><td>۱۶×۱۶</td><td>۲۵۶</td><td>ساختارهای بزرگ‌تر مغز و شکل تقریبی توده غیرعادی</td></tr>
    <tr class="highlight"><td>۵</td><td><code>layer4</code></td><td>۸×۸</td><td>۵۱۲</td><td>مفهوم کلی و محل تومور (ورودی لایه ترنسفورمر)</td></tr>
  </tbody>
</table>

<h2>۳. مدل YOLO26x چیه و چرا مدل خودمون ازش بهتر شد؟</h2>
<div class="info-box">
  <p style="margin-bottom:4px;">
    <strong>YOLO</strong> مخفف <em>«فقط یک بار نگاه کن» (You Only Look Once)</em> است؛ یک هوش مصنوعی معروف که با یک نگاه سریع به عکس، اشیاء را پیدا می‌کند. <strong>YOLO26x</strong> جدیدترین و بزرگ‌ترین مدل این خانواده (نسل ۲۰۲۶، سایز <strong>Extra-Large</strong> با <strong>۷۰ میلیون پارامتر</strong>) است که ما آن را به عنوان <strong>رقیب معروف</strong> کنار مدل خودمان تست کردیم.
  </p>
  <p style="margin-bottom:0;">
    <strong>نتیجه چه شد؟</strong> <code>YOLO26x</code> مثل یک نگهبان دوربین مداربسته برای پیدا کردن ماشین و آدم عالی است، اما تومور مغزی در عکس MRI لبه‌های محو و هم‌رنگ بافت مغز دارد. برای همین وقتی عکس‌های سخت‌تر (<code>Figshare</code>) را به آن دادیم، نصف تومورها را ندید و نمره‌اش به <strong>۳۷.۶٪</strong> افت کرد! اما مدل تخصصی خودمان (<code>ResNet34-TransUNet</code>) با اینکه <strong>۳ برابر سبک‌تر</strong> است (۲۴.۵ میلیون پارامتر)، دو طرف مغز را مقایسه می‌کند و روی همان عکس‌ها نمره <strong>۸۱.۳٪</strong> و دقت تشخیص نوع تومور <strong>۹۸.۵٪</strong> گرفت.
  </p>
</div>

<div class="page-break"></div>

<h2>۴. خروجی واقعی نرم‌افزار نسخه ۲ روی ۴ نمونه عکس تست</h2>
<p>
در شکل زیر خروجی واقعی هوش مصنوعی ما را روی ۴ عکس دیده‌نشده (یک مغز سالم و سه نوع تومور) می‌بینید. همان‌طور که مشخص است، روی مغز سالم هیچ کادر اشتباهی نکشیده و روی هر سه تومور دقیقاً محل و نوع آن را درست تشخیص داده است:
</p>

<div class="fig-box">
  <img src="{img_4cls}" alt="خروجی ۴ کلاسه" />
  <div class="fig-cap">شکل ۱: تست واقعی مدل نهایی نسخه ۲ روی ۴ کلاس (مغز سالم، گلیوما، مننژیوما و هیپوفیز)</div>
</div>

<h2>۵. آموزش تکمیلی: چطور خطای تشخیص اشتباه مغز سالم را به صفر رساندیم؟</h2>
<p>
در تست روی یک مجموعه جدید (۹٬۶۵۰ عکس آموزش و ۲٬۴۱۴ عکس تست بدون ماسک)، متوجه شدیم مدل اولیه بعضی عکس‌های <strong>مغز سالم (notumor)</strong> را به اشتباه تومور تشخیص می‌دهد. برای حل این مشکل، اول یک <strong>بکاپ کامل با قابلیت بازگردانی یک‌کلیکه</strong> گرفتیم و بعد مدل را روی کارت گرافیک <strong>RTX 3060</strong> دوباره آموزش دادیم (به مدل یاد دادیم روی عکس‌های سالم جدید هیچ ماسکی نکشد و هم‌زمان درس‌های قبلی‌اش را هم مرور کند تا رسم مرز تومور را فراموش نکند):
</p>

<div class="bar-chart">
  <div class="bar-row">
    <div class="bar-lbl">تشخیص درست مغز سالم بدون خطای اشتباه (۴۸۷ عکس تست سالم)</div>
    <div class="bar-line"><span class="bar-tag">قبل از آموزش:</span><div class="bar-bg"><div class="bar-val-before" style="width:32.03%"></div></div><span class="bar-pct">۳۲.۰۳٪</span></div>
    <div class="bar-line"><span class="bar-tag">بعد از آموزش:</span><div class="bar-bg"><div class="bar-val-after" style="width:100%"></div></div><span class="bar-pct" style="color:#059669">۱۰۰.۰۰٪</span></div>
  </div>
  <div class="bar-row" style="margin-bottom:0">
    <div class="bar-lbl">دقت کل تشخیص ۴ کلاس روی کل عکس‌های تست جدید (۲٬۴۱۴ عکس)</div>
    <div class="bar-line"><span class="bar-tag">قبل از آموزش:</span><div class="bar-bg"><div class="bar-val-before" style="width:68.27%"></div></div><span class="bar-pct">۶۸.۲۷٪</span></div>
    <div class="bar-line"><span class="bar-tag">بعد از آموزش:</span><div class="bar-bg"><div class="bar-val-after" style="width:96.11%"></div></div><span class="bar-pct" style="color:#0284c7">۹۶.۱۱٪</span></div>
  </div>
</div>

<div class="page-break"></div>

<h2>۶. تصاویر مقایسه علمی با YOLO26x و بازسازی سه‌بعدی</h2>

<div class="fig-box">
  <img src="{img_dash}" alt="داشبورد مقایسه" style="max-height: 290px;" />
  <div class="fig-cap">شکل ۲: مقایسه سرعت، حجم و دقت ۴ مدل طراحی‌شده با مدل معروف YOLO26x-seg</div>
</div>

<div class="fig-box">
  <img src="{img_figshare}" alt="مقایسه بصری" style="max-height: 280px;" />
  <div class="fig-cap">شکل ۳: مقایسه مرز تشخیص مدل ما (فیروزه‌ای) با نظر پزشک (سبز) و YOLO26x (بنفش)</div>
</div>

<div class="fig-box">
  <img src="{img_3d}" alt="بازسازی سه‌بعدی" style="max-height: 270px;" />
  <div class="fig-cap">شکل ۴: نمایش سه‌بعدی (3D) تومور بازسازی‌شده از روی برش‌های متوالی MRI</div>
</div>

<table>
  <thead>
    <tr>
      <th>نام مدل</th>
      <th>حجم (پارامتر)</th>
      <th>دقت Figshare</th>
      <th>تشخیص نوع تومور</th>
      <th>مغز سالم IXI</th>
      <th>میانگین کل</th>
    </tr>
  </thead>
  <tbody>
    <tr class="highlight">
      <td>ResNet34-TransUNet (مدل ما)</td>
      <td>۲۴.۵ میلیون</td>
      <td>۸۱.۳۰٪</td>
      <td>۹۸.۵۲٪</td>
      <td>۱۰۰٪</td>
      <td>۷۹.۱۷٪</td>
    </tr>
    <tr>
      <td>EfficientNet-B0 + CBAM</td>
      <td>۵.۸ میلیون</td>
      <td>۸۲.۳۲٪</td>
      <td>۹۷.۲۳٪</td>
      <td>۱۰۰٪</td>
      <td>۷۸.۹۸٪</td>
    </tr>
    <tr>
      <td>YOLO26x-seg (رقیب معروف)</td>
      <td>۷۰.۵ میلیون</td>
      <td>۳۷.۶۰٪</td>
      <td>—</td>
      <td>۱۰۰٪</td>
      <td>۵۹.۶۸٪</td>
    </tr>
  </tbody>
</table>

<h2>۷. ساخت نرم‌افزار نسخه ۲ و پیش‌نیازهای سیستم (۶۴ بیتی)</h2>
<p>
در پایان، مدل هوش مصنوعی را به فرمت سبک <strong>ONNX</strong> تبدیل کردیم تا بدون نیاز به پایتون، اینترنت یا کارت گرافیک، روی هر کامپیوتر معمولی ۶۴ بیتی در حدود ۱۰۰ میلی‌ثانیه اجرا شود. نرم‌افزار در نسخه ۲ با <strong>React Native + TypeScript</strong> و تم مشکی-نئون بنفش ساخته شده و نصاب اختصاصی ویندوز آن (<code>BrainTumorDetector_v2.0_Setup.exe</code>) پیش‌نیاز <strong>Microsoft Visual C++ Redistributable (x64)</strong> را نیز به صورت خودکار بررسی و نصب می‌کند.
</p>

<table>
  <thead>
    <tr>
      <th>مشخصات سیستم</th>
      <th>حداقل مورد نیاز (Minimum)</th>
      <th>سیستم پیشنهادی (Recommended)</th>
    </tr>
  </thead>
  <tbody>
    <tr class="highlight">
      <td>سیستم‌عامل و معماری</td>
      <td>Windows 10 نسخه ۶۴ بیتی (x64)</td>
      <td>Windows 10 / 11 نسخه ۶۴ بیتی (x64)</td>
    </tr>
    <tr>
      <td>پردازنده (CPU)</td>
      <td>۲ هسته‌ای ۶۴ بیتی (Core i3 / Ryzen 3)</td>
      <td>۴ هسته‌ای یا بالاتر (Core i5/i7 / Ryzen 5+)</td>
    </tr>
    <tr>
      <td>حافظه رم (RAM)</td>
      <td>۴ گیگابایت</td>
      <td>۸ گیگابایت یا بیشتر</td>
    </tr>
    <tr>
      <td>کارت گرافیک (GPU)</td>
      <td>نیاز نیست (اجرای کامل روی CPU)</td>
      <td>نیاز نیست (گرافیک آنبورد کاملاً کافی است)</td>
    </tr>
    <tr>
      <td>فضای دیسک و پیش‌نیاز</td>
      <td>۱.۵ گیگابایت فضای خالی + VC++ x64 (نصب خودکار در Setup)</td>
      <td>۲ گیگابایت روی SSD + نمایشگر Full HD (1920×1080)</td>
    </tr>
  </tbody>
</table>

<div class="warn">
  <strong>نکته پایانی:</strong> این نرم‌افزار به عنوان پروژه دانشگاهی در <strong>دانشگاه آزاد اسلامی واحد رشت</strong> (طراحی و توسعه: <strong>حمیدرضا نباتی حسن کیاده</strong> | استاد مربوطه: <strong>دکتر محمد مهدی دلیری</strong>) ساخته شده و ابزار کمک‌تشخیصی است؛ تشخیص قطعی پزشکی همواره بر عهده پزشک متخصص رادیولوژی است.
</div>

</body>
</html>
"""


def main():
    app = QApplication(sys.argv)
    out_desk = DESKTOP_DIR / "Gozaresh_Kar_Proje_Daneshgahi_FA.pdf"
    out_doc = DOCS_DIR / "Gozaresh_Kar_Proje_Daneshgahi_FA.pdf"
    html_file = DOCS_DIR / "_tmp_illustrated_report.html"
    html_file.write_text(build_html(), encoding="utf-8")

    view = QWebEngineView()
    layout = QPageLayout(
        QPageSize(QPageSize.PageSizeId.A4),
        QPageLayout.Orientation.Portrait,
        QMarginsF(12, 12, 12, 13),
        QPageLayout.Unit.Millimeter,
    )

    def on_load(ok: bool):
        if not ok:
            app.exit(1)
            return
        view.page().printToPdf(str(out_desk), layout)

    def on_pdf(path: str, ok: bool):
        if not ok:
            app.exit(1)
            return
        out_doc.write_bytes(out_desk.read_bytes())
        print(f"[OK] Simple Illustrated PDF saved: {out_desk} ({out_desk.stat().st_size / 1024:.1f} KB)")
        app.quit()

    view.loadFinished.connect(on_load)
    view.page().pdfPrintingFinished.connect(on_pdf)
    view.load(QUrl.fromLocalFile(str(html_file)))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
