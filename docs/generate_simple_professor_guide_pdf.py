"""
Generate a simple, concise, black & neon-purple Persian (RTL) Professor Defense & Code Guide PDF on Desktop:
  C:\\Users\\HAMIDREZANHK\\Desktop\\Rahnama_Erae_Be_Ostad_va_Tozih_Code_FA.pdf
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
FIG_DIR = DOCS_DIR / "figures"

CSS = """
@page { size: A4; margin: 13mm 14mm 14mm 14mm; }
* { box-sizing: border-box; }
body {
  direction: rtl;
  text-align: right;
  font-family: "Tahoma", "Segoe UI", "Vazirmatn", sans-serif;
  color: #1e293b;
  font-size: 10.3pt;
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
  padding: 18px 22px;
  margin-bottom: 14px;
}
.cover-top { display: flex; align-items: center; justify-content: space-between; gap: 14px; }
.cover-logo {
  width: 64px; height: 64px; background: #ffffff; border: 2px solid #c084fc;
  border-radius: 13px; padding: 4px; flex-shrink: 0;
}
.cover-logo img { width: 100%; height: 100%; object-fit: contain; display: block; }
.cover .uni {
  display: inline-block; background: rgba(168, 85, 247, 0.25); border: 1px solid #c084fc;
  color: #f3e8ff; padding: 3px 12px; border-radius: 18px; font-size: 9.2pt; font-weight: bold; margin-bottom: 6px;
}
.cover h1 { font-size: 15.8pt; margin: 0 0 5px 0; line-height: 1.45; }
.cover p { font-size: 9.5pt; color: #e9d5ff; margin: 2px 0; }
.meta-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 11px; }
.meta-box {
  background: rgba(168, 85, 247, 0.14); border: 1px solid rgba(192, 132, 252, 0.35);
  border-radius: 7px; padding: 6px 10px; font-size: 8.8pt;
}
.meta-box strong { display: block; color: #d8b4fe; font-size: 8.1pt; }

h2 {
  color: #1e1033; font-size: 12pt; border-right: 4px solid #9333ea;
  padding: 4px 10px; margin-top: 14px; margin-bottom: 7px; background: #f5f3ff;
  border-radius: 4px; page-break-after: avoid;
}
p { margin: 4px 0 7px 0; text-align: justify; }
ul, ol { margin: 4px 0 9px 0; padding-right: 20px; }
li { margin-bottom: 4px; }

.talk-card {
  background: #faf5ff; border: 1px solid #d8b4fe; border-right: 4px solid #9333ea;
  border-radius: 8px; padding: 8px 12px; margin-bottom: 8px; page-break-inside: avoid;
}
.talk-title { color: #6b21a8; font-weight: bold; font-size: 10pt; margin-bottom: 3px; }

.file-card {
  background: #0a0614; color: #f5f3ff; border: 1px solid #a855f7;
  border-radius: 8px; padding: 9px 12px; margin-bottom: 8px; page-break-inside: avoid;
}
.file-name {
  direction: ltr; text-align: left; font-family: "Consolas", monospace;
  color: #c084fc; font-weight: bold; font-size: 9.2pt; margin-bottom: 4px;
}
.file-desc { font-size: 9.4pt; color: #e9d5ff; margin: 0; }

.qa-card {
  border: 1px solid #d8b4fe; border-radius: 8px; padding: 8px 12px;
  margin-bottom: 8px; background: #ffffff; page-break-inside: avoid;
}
.qa-q { color: #7e22ce; font-weight: bold; font-size: 9.8pt; margin-bottom: 3px; }
.qa-a { color: #334155; font-size: 9.5pt; margin: 0; }
.page-break { page-break-before: always; }
"""


def build_html() -> str:
    img_logo = (FIG_DIR / "dev_logo.png").resolve().as_uri()
    return f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head><meta charset="UTF-8"><style>{CSS}</style></head>
<body>

<div class="bismillah">به نام خداوند بخشنده و مهربان</div>

<div class="cover">
  <div class="cover-top">
    <div>
      <div class="uni">دانشگاه آزاد اسلامی واحد رشت  |  تقلبِ مجاز و راهنمای ساده ارائه!</div>
      <h1>راهنمای خیلی ساده ارائه به استاد و نحوه توضیح کدها</h1>
      <p>دقیقاً چی بگیم، نرم‌افزار رو چطور نشون بدیم، کدها رو در ۲ خط چطور توضیح بدیم و جواب سؤالات استاد چیه؟</p>
    </div>
    <div class="cover-logo"><img src="{img_logo}" alt="RESIDENT TRACE Logo" /></div>
  </div>
  <div class="meta-grid">
    <div class="meta-box"><strong>طراح و توسعه‌دهنده</strong>حمیدرضا نباتی حسن کیاده</div>
    <div class="meta-box"><strong>استاد مربوطه پروژه</strong>دکتر محمد مهدی دلیری</div>
    <div class="meta-box"><strong>زمان ارائه پیشنهادی</strong>۱۰ دقیقه صحبت + ۳ دقیقه دمو</div>
  </div>
</div>

<h2>۱. سر جلسه دقیقاً چی بگیم؟ (سناریوی آماده در ۵ قدم ساده)</h2>

<div class="talk-card">
  <div class="talk-title">قدم ۱ — سلام و معرفی هدف (۱ دقیقه)</div>
  «با سلام خدمت استاد دکتر دلیری. هدف پروژه من ساخت یک نرم‌افزار فارسی و آفلاین هست که عکس MRI مغز رو می‌گیره و هم‌زمان دو کار انجام می‌ده: اول می‌گه مغز سالمه یا تومور داره (و نوعش چیه)، دوم دقیقاً دور تومور خط می‌کشه و جاش رو روی عکس نشون می‌ده.»
</div>

<div class="talk-card">
  <div class="talk-title">قدم ۲ — چرا مدل ما تقلب (Overfit) نکرده؟ (۲ دقیقه)</div>
  «داده‌های ما از سه دیتاست معتبر جهانی (Figshare، TCGA-LGG و IXI) بوده و تفکیک داده‌های آموزش و تست کاملاً <strong>در سطح بیمار</strong> بوده؛ یعنی هیچ عکسی از بیمارهای امتحان توی آموزش نبوده تا دقت کاذب پیش نیاد.»
</div>

<div class="talk-card">
  <div class="talk-title">قدم ۳ — چرا مدل خودمون از YOLO26x بهتر شد؟ (۲ دقیقه)</div>
  «ما ۴ مدل پزشکی رو با مدل معروف <strong>YOLO26x</strong> (که ۷۰ میلیون پارامتر داره و برای عکس‌های معمولی مثل ماشین و آدم ساخته شده) مقایسه کردیم. چون تومور مغزی لبه‌های محو داره، YOLO26x روی عکس‌های سخت‌تر نمره‌اش اومد روی ۳۷.۶٪؛ ولی مدل ما (<strong>ResNet34-TransUNet</strong>) با ۳ برابر حجم کمتر، دو نیمکره چپ و راست مغز رو با هم مقایسه می‌کنه و نمره ۸۱.۳٪ و دقت کلاس‌بندی ۹۸.۵٪ گرفت.»
</div>

<div class="talk-card">
  <div class="talk-title">قدم ۴ — چطور خطای عکس‌های سالم جدید رو صفر کردیم؟ (۲ دقیقه)</div>
  «وقتی عکس‌های جدید بدون ماسک (پوشه Images) رو تست کردیم، دیدیم بعضی مغزهای سالم اشتباه تومور تشخیص داده می‌شن. اول از مدل قبلی بکاپ گرفتیم، بعد با آموزش تکمیلی روی RTX 3060 به مدل یاد دادیم روی عکس‌های سالم جدید ماسک صفر بده ولی درس‌های قبلی‌اش یادش نره. نتیجه: تشخیص درست مغز سالم از <strong>۳۲٪ رسید به ۱۰۰٪</strong> (۴۸۷ از ۴۸۷ عکس)!»
</div>

<div class="talk-card">
  <div class="talk-title">قدم ۵ — اجرای زنده (Live Demo) در ۳ دقیقه</div>
  نرم‌افزار نسخه ۲ رو باز کن: ① اول روی <strong>«نمونه سالم»</strong> بزن تا استاد ببینه هیچ خطایی نمی‌گیره. ② بعد روی <strong>«نمونه تومور»</strong> بزن تا مرز فیروزه‌ای، کادر زرد و نقشه حرارتی بیاد بالا. ③ روی عکس کلیک کن تا <strong>زوم بزرگ</strong> بشه و اسلایدر حساسیت رو تکون بده. ④ آخرش تب <strong>«معماری و نتایج علمی»</strong> رو نشون بده!
</div>

<div class="page-break"></div>

<h2>۲. اگه استاد گفت «کدها رو نشون بده و توضیح بده»، در ۲ خط چی بگیم؟</h2>

<div class="file-card">
  <div class="file-name">1) fast_tumor_nn/models.py  (کلاس ResNet34TransUNet — خط ۴۷۰)</div>
  <p class="file-desc">«اینجا قلب هوش مصنوعی ماست: اول ResNet-34 ویژگی‌های عکس رو می‌خونه، بعد لایه <code>TransformerBottleneck2D</code> کل مغز و تقارن چپ و راست رو بررسی می‌کنه، از همینجا یه شاخه نوع تومور (۴ کلاس) رو می‌گه و شاخه دوم (U-Net با توجه scSE) مرز دقیق تومور رو روی عکس می‌کشه.»</p>
</div>

<div class="file-card">
  <div class="file-name">2) fast_tumor_nn/data_pipeline.py  (خط ۹۸)</div>
  <p class="file-desc">«این فایل داده‌ها رو آماده می‌کنه. نکته مهمش اینه که اول کدِ بیمارها (<code>pid</code>) رو جدا می‌کنیم و بر اساس بیمار تقسیم می‌کنیم نه بر اساس عکس؛ و فایل تست اصلاً اینجا لود نمی‌شه که هیچ نشت داده‌ای نداشته باشیم.»</p>
</div>

<div class="file-card">
  <div class="file-name">3) fast_tumor_nn/finetune_classification_images.py</div>
  <p class="file-desc">«این فایل آموزش تکمیلی روی ۹٬۶۵۰ عکس جدید بود. برای عکس‌های سالم (<code>notumor</code>) ماسک تماماً صفر دادیم، برای عکس‌های توموردار بدون ماسک فقط خطای نوع تومور رو حساب کردیم، و هم‌زمان عکس‌های ماسک‌دار قبلی رو مرور کردیم تا مدل رسم مرز رو فراموش نکنه.»</p>
</div>

<div class="file-card">
  <div class="file-name">4) persian_tumor_app/export_onnx.py</div>
  <p class="file-desc">«اینجا مدل سنگین PyTorch رو به یک فایل سبک ۹۳ مگابایتی <strong>ONNX</strong> تبدیل کردیم و با کد چک کردیم اختلاف خروجی‌اش با PyTorch کمتر از ۵ میلیونیم باشه، تا بدون نیاز به پایتون و کارت گرافیک روی هر لپ‌تاپ و گوشی اجرا بشه.»</p>
</div>

<div class="file-card">
  <div class="file-name">5) v2_react_native_ts/src/inference/onnxEngine.ts  و  App.tsx</div>
  <p class="file-desc">«اینجا نرم‌افزار نسخه ۲ با <strong>React Native و TypeScript</strong> نوشته شده. فایل <code>onnxEngine.ts</code> عکس رو ۲۵۶×۲۵۶ می‌کنه، مدل ONNX رو کاملاً آفلاین روی CPU اجرا می‌کنه، قرینه افقی (TTA) می‌گیره و مرز فیروزه‌ای و کادر زرد رو می‌کشه. فایل <code>App.tsx</code> هم ظاهر فارسی مشکی-نئون بنفش، تاریخچه و زوم تصاویر رو می‌سازه.»</p>
</div>

<div class="page-break"></div>

<h2>۳. هشت سؤال پرتکرار استاد و جواب‌های کوتاه و نمره‌آور</h2>

<div class="qa-card">
  <div class="qa-q">۱. چرا به جای Accuracy معمولی از معیار Dice استفاده کردید؟</div>
  <p class="qa-a"><strong>جواب ساده:</strong> چون تومور معمولاً کمتر از ۵٪ کل عکسه! اگه یه مدل تنبل کل عکس رو سیاه (سالم) بزنه باز هم Accuracy بالای ۹۵٪ می‌گیره. ولی Dice فقط هم‌پوشانی روی خود ناحیه تومور رو می‌سنجه و گول نمی‌خوره.</p>
</div>

<div class="qa-card">
  <div class="qa-q">۲. چرا از YOLO26x به عنوان مدل اصلی استفاده نکردید؟</div>
  <p class="qa-a"><strong>جواب ساده:</strong> YOLO26x با ۷۰ میلیون پارامتر برای اشیای روزمره عالیه، اما روی MRIهای Figshare نمره‌اش به ۳۷.۶٪ افت کرد. مدل تخصصی خودمون با ۳ برابر حجم کمتر، نمره ۸۱.۳٪ و دقت کلاس‌بندی ۹۸.۵٪ گرفت.</p>
</div>

<div class="qa-card">
  <div class="qa-q">۳. لایه ترنسفورمر (Transformer) دقیقاً چه فایده‌ای در این مدل داره؟</div>
  <p class="qa-a"><strong>جواب ساده:</strong> مغز سالم متقارنه. شبکه‌های معمولی فقط اطراف هر پیکسل رو می‌بینن، ولی ترنسفورمر کل مغز رو یکجا می‌بینه و با مقایسه نیمکره چپ و راست، توده غیرعادی رو خیلی بهتر تشخیص می‌ده.</p>
</div>

<div class="qa-card">
  <div class="qa-q">۴. گزینه TTA که توی نرم‌افزار هست چیکار می‌کنه؟</div>
  <p class="qa-a"><strong>جواب ساده:</strong> عکس رو یه بار عادی و یه بار قرینه افقی به هوش مصنوعی می‌ده و میانگین دو تا نتیجه رو می‌گیره تا لرزش و نویز لبه‌ها کم بشه و تشخیص مطمئن‌تر بشه.</p>
</div>

<div class="qa-card">
  <div class="qa-q">۵. چرا مدل رو به ONNX تبدیل کردید؟</div>
  <p class="qa-a"><strong>جواب ساده:</strong> چون PyTorch بالای ۲ گیگابایت حجم داره و نصبش سخته. با تبدیل به ONNX (با خطای ناچیز ۰.۰۰۰۰۰۵)، نرم‌افزار کاملاً آفلاین روی هر ویندوز و گوشی اندرویدی بدون کارت گرافیک در حدود ۱۰۰ میلی‌ثانیه اجرا می‌شه.</p>
</div>

<div class="qa-card">
  <div class="qa-q">۶. چطور مطمئن شدید روی عکس‌های مغز سالم اشتباه نمی‌کنه؟</div>
  <p class="qa-a"><strong>جواب ساده:</strong> هم روی ۶۰ مغز سالم دیتاست IXI و هم روی ۴۸۷ مغز سالم دیتاست جدید <code>Images\Test\notumor</code> تست کردیم و هر دو <strong>۱۰۰٪</strong> درست (بدون تومور) تشخیص داده شدن.</p>
</div>

<div class="qa-card">
  <div class="qa-q">۷. چرا نسخه ۲ رو با React Native + TypeScript و نصاب اختصاصی ساختید؟</div>
  <p class="qa-a"><strong>جواب ساده:</strong> تا هم ظاهر مدرن‌تر و کاربرپسندتری داشته باشه، هم بتونیم خروجی ویندوز و اندروید (APK) بگیریم و هم مشکل خطای کاذب آنتی‌ویروس فایل‌های PyInstaller نسخه ۱ برطرف بشه.</p>
</div>

<div class="qa-card">
  <div class="qa-q">۸. برای استفاده واقعی در بیمارستان چه چیزهایی در آینده باید اضافه بشه؟</div>
  <p class="qa-a"><strong>جواب ساده:</strong> خواندن مستقیم فرمت پزشکی DICOM (<code>.dcm</code>)، تحلیل سه‌بعدی کل اسکن مغز، تست روی دستگاه‌های MRI بیمارستان‌های داخلی و دریافت مجوز رسمی تجهیزات پزشکی.</p>
</div>

</body>
</html>
"""


def main():
    app = QApplication(sys.argv)
    out_desk = DESKTOP_DIR / "Rahnama_Erae_Be_Ostad_va_Tozih_Code_FA.pdf"
    out_doc = DOCS_DIR / "Rahnama_Erae_Be_Ostad_va_Tozih_Code_FA.pdf"
    html_file = DOCS_DIR / "_tmp_simple_guide.html"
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
        print(f"[OK] Simple Professor Guide PDF saved: {out_desk} ({out_desk.stat().st_size / 1024:.1f} KB)")
        app.quit()

    view.loadFinished.connect(on_load)
    view.page().pdfPrintingFinished.connect(on_pdf)
    view.load(QUrl.fromLocalFile(str(html_file)))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
