"""
نرم‌افزار هوشمند تشخیص تومور مغزی از تصاویر MRI (مبتنی بر ResNet34-TransUNet)
Standalone Persian (RTL) Desktop Application using PySide6 + ONNX Runtime CPU.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from PIL import Image
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QFont, QImage, QPixmap, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from inference import CLASS_NAMES_FA, DetectionResult, TumorDetectorEngine

PERSIAN_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def fa_num(text: str) -> str:
    return str(text).translate(PERSIAN_DIGITS)


def pil_to_qpixmap(pil_img: Image.Image) -> QPixmap:
    rgb = pil_img.convert("RGB")
    w, h = rgb.size
    data = rgb.tobytes("raw", "RGB")
    qimg = QImage(data, w, h, w * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


class ModelLoaderWorker(QThread):
    loaded = Signal(object)
    failed = Signal(str)

    def run(self):
        try:
            engine = TumorDetectorEngine()
            self.loaded.emit(engine)
        except Exception as exc:
            self.failed.emit(str(exc))


class InferenceWorker(QThread):
    finished_result = Signal(object)
    failed = Signal(str)

    def __init__(self, engine: TumorDetectorEngine, image_path: Path, use_tta: bool):
        super().__init__()
        self.engine = engine
        self.image_path = image_path
        self.use_tta = use_tta

    def run(self):
        try:
            res = self.engine.predict_image(self.image_path, use_tta=self.use_tta)
            self.finished_result.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class ImageCard(QFrame):
    """Reusable dark clinical image viewport card with aspect-preserving scaling."""

    def __init__(self, title: str, placeholder: str = "تصویری بارگذاری نشده است"):
        super().__init__()
        self.setObjectName("ImageCard")
        self._pixmap: Optional[QPixmap] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(8)

        self.title_lbl = QLabel(title)
        self.title_lbl.setObjectName("CardTitle")
        self.title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.img_lbl = QLabel(placeholder)
        self.img_lbl.setObjectName("ImageViewport")
        self.img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.img_lbl.setMinimumSize(240, 240)
        self.img_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        layout.addWidget(self.title_lbl)
        layout.addWidget(self.img_lbl, stretch=1)

    def set_pixmap(self, pixmap: Optional[QPixmap], placeholder: str = ""):
        self._pixmap = pixmap
        if pixmap is None:
            self.img_lbl.setPixmap(QPixmap())
            self.img_lbl.setText(placeholder)
        else:
            self._update_scaled()

    def _update_scaled(self):
        if self._pixmap is None or self._pixmap.isNull():
            return
        scaled = self._pixmap.scaled(
            self.img_lbl.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.img_lbl.setPixmap(scaled)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_scaled()


class BrainTumorApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("سامانه هوشمند تشخیص تومور مغزی از MRI")
        self.resize(1280, 780)
        self.setMinimumSize(1024, 680)
        self.setAcceptDrops(True)
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)

        self.engine: Optional[TumorDetectorEngine] = None
        self.current_image_path: Optional[Path] = None
        self.current_result: Optional[DetectionResult] = None
        self.current_visuals: Optional[dict] = None
        self._worker: Optional[QThread] = None

        self._build_ui()
        self._apply_styles()
        self._load_model_async()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(12)

        # ---- Header ----
        header = QFrame()
        header.setObjectName("HeaderCard")
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(18, 12, 18, 12)

        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        app_title = QLabel("سامانه هوشمند تشخیص تومور مغزی از تصاویر MRI")
        app_title.setObjectName("AppTitle")
        app_sub = QLabel("مبتنی بر شبکه عصبی ترکیبی ResNet34-TransUNet  |  اجرای کاملاً آفلاین روی CPU")
        app_sub.setObjectName("AppSubtitle")
        title_box.addWidget(app_title)
        title_box.addWidget(app_sub)

        self.model_status_lbl = QLabel("در حال بارگذاری مدل هوش مصنوعی...")
        self.model_status_lbl.setObjectName("StatusPillLoading")
        self.model_status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

        h_lay.addLayout(title_box, stretch=1)
        h_lay.addWidget(self.model_status_lbl)
        root.addWidget(header)

        # ---- Main Body (RTL: Right = Controls & Report, Left = 3 Image Viewports) ----
        body = QHBoxLayout()
        body.setSpacing(14)

        # Side Panel (Diagnostic Report & Controls)
        side_panel = QFrame()
        side_panel.setObjectName("SidePanel")
        side_panel.setFixedWidth(340)
        s_lay = QVBoxLayout(side_panel)
        s_lay.setContentsMargins(16, 16, 16, 16)
        s_lay.setSpacing(12)

        # Action buttons
        self.btn_open = QPushButton("📂  انتخاب تصویر MRI")
        self.btn_open.setObjectName("PrimaryBtn")
        self.btn_open.setMinimumHeight(44)
        self.btn_open.clicked.connect(self.select_image)

        self.btn_analyze = QPushButton("🔍  تحلیل و تشخیص تومور")
        self.btn_analyze.setObjectName("AccentBtn")
        self.btn_analyze.setMinimumHeight(44)
        self.btn_analyze.setEnabled(False)
        self.btn_analyze.clicked.connect(self.run_analysis)

        self.btn_save = QPushButton("💾  ذخیره تصویر گزارش")
        self.btn_save.setObjectName("SecondaryBtn")
        self.btn_save.setMinimumHeight(38)
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(self.save_report_image)

        s_lay.addWidget(self.btn_open)
        s_lay.addWidget(self.btn_analyze)
        s_lay.addWidget(self.btn_save)

        # Options box
        opt_frame = QFrame()
        opt_frame.setObjectName("InnerCard")
        o_lay = QVBoxLayout(opt_frame)
        o_lay.setContentsMargins(12, 10, 12, 10)
        o_lay.setSpacing(8)

        thr_row = QHBoxLayout()
        thr_title = QLabel("آستانه حساسیت تشخیص:")
        self.thr_val_lbl = QLabel(fa_num("0.50"))
        self.thr_val_lbl.setObjectName("MonoValue")
        thr_row.addWidget(thr_title)
        thr_row.addStretch()
        thr_row.addWidget(self.thr_val_lbl)

        self.thr_slider = QSlider(Qt.Orientation.Horizontal)
        self.thr_slider.setRange(20, 85)
        self.thr_slider.setValue(50)
        self.thr_slider.valueChanged.connect(self.on_threshold_changed)

        self.chk_tta = QCheckBox("حالت دقت بالاتر (TTA — تقارن افقی)")
        self.chk_tta.setChecked(True)

        o_lay.addLayout(thr_row)
        o_lay.addWidget(self.thr_slider)
        o_lay.addWidget(self.chk_tta)
        s_lay.addWidget(opt_frame)

        # Diagnostic Result Card
        res_frame = QFrame()
        res_frame.setObjectName("InnerCard")
        r_lay = QVBoxLayout(res_frame)
        r_lay.setContentsMargins(12, 12, 12, 12)
        r_lay.setSpacing(10)

        res_header = QLabel("نتیجه تحلیل هوش مصنوعی")
        res_header.setObjectName("SectionTitle")
        r_lay.addWidget(res_header)

        self.verdict_lbl = QLabel("منتظر انتخاب تصویر MRI...")
        self.verdict_lbl.setObjectName("VerdictNeutral")
        self.verdict_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.verdict_lbl.setWordWrap(True)
        r_lay.addWidget(self.verdict_lbl)

        # Metrics Grid
        m_grid = QGridLayout()
        m_grid.setSpacing(6)
        self.lbl_type_val = QLabel("—")
        self.lbl_area_val = QLabel("—")
        self.lbl_conf_val = QLabel("—")
        self.lbl_time_val = QLabel("—")

        for row_idx, (k_txt, v_lbl) in enumerate([
            ("نوع احتمالی:", self.lbl_type_val),
            ("مساحت ناحیه:", self.lbl_area_val),
            ("حداکثر احتمال ماسک:", self.lbl_conf_val),
            ("زمان پردازش:", self.lbl_time_val),
        ]):
            k_lbl = QLabel(k_txt)
            k_lbl.setObjectName("MetricKey")
            v_lbl.setObjectName("MetricVal")
            v_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            m_grid.addWidget(k_lbl, row_idx, 0)
            m_grid.addWidget(v_lbl, row_idx, 1)

        r_lay.addLayout(m_grid)

        # Class probability bars
        prob_hdr = QLabel("احتمال کلاس‌های تشخیصی:")
        prob_hdr.setObjectName("MetricKey")
        r_lay.addWidget(prob_hdr)

        self.cls_bars = []
        self.cls_pct_lbls = []
        for cname in CLASS_NAMES_FA:
            row_w = QWidget()
            rw_lay = QVBoxLayout(row_w)
            rw_lay.setContentsMargins(0, 0, 0, 0)
            rw_lay.setSpacing(2)

            top_r = QHBoxLayout()
            nl = QLabel(cname)
            nl.setObjectName("SmallLabel")
            pl = QLabel(fa_num("0.0%"))
            pl.setObjectName("SmallValue")
            top_r.addWidget(nl)
            top_r.addStretch()
            top_r.addWidget(pl)

            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setFixedHeight(8)

            rw_lay.addLayout(top_r)
            rw_lay.addWidget(bar)
            r_lay.addWidget(row_w)
            self.cls_bars.append(bar)
            self.cls_pct_lbls.append(pl)

        s_lay.addWidget(res_frame, stretch=1)
        body.addWidget(side_panel)

        # Image Viewports Area
        views_panel = QVBoxLayout()
        views_panel.setSpacing(12)

        hint_lbl = QLabel("💡 نکته: می‌توانید تصویر MRI (فرمت‌های PNG، JPG، BMP، TIFF) را مستقیماً بکشید و در این پنجره رها کنید.")
        hint_lbl.setObjectName("HintBar")
        views_panel.addWidget(hint_lbl)

        cards_row = QHBoxLayout()
        cards_row.setSpacing(12)
        self.card_orig = ImageCard("۱. تصویر اصلی MRI", "تصویر MRI را انتخاب کنید")
        self.card_overlay = ImageCard("۲. ناحیه تومور شناسایی‌شده", "خروجی تشخیص اینجا نمایش داده می‌شود")
        self.card_heat = ImageCard("۳. نقشه حرارتی احتمال", "نقشه احتمال پیکسل‌به‌پیکسل")

        cards_row.addWidget(self.card_orig, stretch=1)
        cards_row.addWidget(self.card_overlay, stretch=1)
        cards_row.addWidget(self.card_heat, stretch=1)
        views_panel.addLayout(cards_row, stretch=1)

        body.addLayout(views_panel, stretch=1)
        root.addLayout(body, stretch=1)

        # ---- Footer Medical Disclaimer ----
        footer = QLabel(
            "⚠️ توجه پزشکی: این نرم‌افزار یک ابزار کمک‌تشخیصی مبتنی بر هوش مصنوعی برای اهداف پژوهشی و آموزشی است "
            "و هرگز جایگزین بررسی و تشخیص پزشک متخصص رادیولوژی یا جراح مغز و اعصاب نمی‌شود."
        )
        footer.setObjectName("DisclaimerBar")
        footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        footer.setWordWrap(True)
        root.addWidget(footer)

    def _apply_styles(self):
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #0b1120;
                color: #e2e8f0;
                font-family: "Segoe UI", "Tahoma", "Vazirmatn", sans-serif;
                font-size: 13px;
            }
            #HeaderCard {
                background-color: #111c33;
                border: 1px solid #1e293b;
                border-radius: 12px;
            }
            #AppTitle {
                font-size: 19px;
                font-weight: bold;
                color: #f8fafc;
            }
            #AppSubtitle {
                font-size: 12px;
                color: #94a3b8;
            }
            #StatusPillLoading {
                background-color: #334155;
                color: #fde047;
                padding: 6px 14px;
                border-radius: 14px;
                font-weight: bold;
                font-size: 12px;
            }
            #StatusPillReady {
                background-color: #064e3b;
                color: #6ee7b7;
                padding: 6px 14px;
                border-radius: 14px;
                font-weight: bold;
                font-size: 12px;
            }
            #StatusPillError {
                background-color: #7f1d1d;
                color: #fca5a5;
                padding: 6px 14px;
                border-radius: 14px;
                font-weight: bold;
                font-size: 12px;
            }
            #SidePanel {
                background-color: #111c33;
                border: 1px solid #1e293b;
                border-radius: 12px;
            }
            #InnerCard {
                background-color: #0f172a;
                border: 1px solid #1e293b;
                border-radius: 10px;
            }
            #ImageCard {
                background-color: #111c33;
                border: 1px solid #1e293b;
                border-radius: 12px;
            }
            #CardTitle {
                font-size: 14px;
                font-weight: bold;
                color: #38bdf8;
                padding-bottom: 4px;
            }
            #ImageViewport {
                background-color: #070b14;
                border: 1px dashed #334155;
                border-radius: 8px;
                color: #64748b;
                font-size: 13px;
            }
            #HintBar {
                background-color: #111c33;
                border: 1px solid #1e293b;
                border-radius: 8px;
                padding: 8px 12px;
                color: #cbd5e1;
                font-size: 12px;
            }
            #SectionTitle {
                font-size: 14px;
                font-weight: bold;
                color: #f8fafc;
            }
            #VerdictNeutral {
                background-color: #1e293b;
                color: #94a3b8;
                padding: 10px;
                border-radius: 8px;
                font-weight: bold;
                font-size: 14px;
            }
            #VerdictTumor {
                background-color: #7f1d1d;
                border: 1px solid #ef4444;
                color: #fee2e2;
                padding: 10px;
                border-radius: 8px;
                font-weight: bold;
                font-size: 14px;
            }
            #VerdictHealthy {
                background-color: #064e3b;
                border: 1px solid #10b981;
                color: #d1fae5;
                padding: 10px;
                border-radius: 8px;
                font-weight: bold;
                font-size: 14px;
            }
            #MetricKey {
                color: #94a3b8;
                font-size: 12px;
            }
            #MetricVal {
                color: #f8fafc;
                font-weight: bold;
                font-size: 12px;
            }
            #SmallLabel {
                color: #cbd5e1;
                font-size: 11px;
            }
            #SmallValue {
                color: #38bdf8;
                font-weight: bold;
                font-size: 11px;
            }
            #MonoValue {
                color: #38bdf8;
                font-weight: bold;
            }
            QPushButton#PrimaryBtn {
                background-color: #0284c7;
                color: #ffffff;
                border: none;
                border-radius: 8px;
                font-weight: bold;
                font-size: 14px;
            }
            QPushButton#PrimaryBtn:hover {
                background-color: #0369a1;
            }
            QPushButton#AccentBtn {
                background-color: #059669;
                color: #ffffff;
                border: none;
                border-radius: 8px;
                font-weight: bold;
                font-size: 14px;
            }
            QPushButton#AccentBtn:hover {
                background-color: #047857;
            }
            QPushButton#AccentBtn:disabled, QPushButton#SecondaryBtn:disabled {
                background-color: #1e293b;
                color: #64748b;
            }
            QPushButton#SecondaryBtn {
                background-color: #334155;
                color: #f8fafc;
                border: 1px solid #475569;
                border-radius: 8px;
                font-weight: bold;
                font-size: 13px;
            }
            QPushButton#SecondaryBtn:hover {
                background-color: #475569;
            }
            QProgressBar {
                background-color: #1e293b;
                border-radius: 4px;
            }
            QProgressBar::chunk {
                background-color: #06b6d4;
                border-radius: 4px;
            }
            #DisclaimerBar {
                background-color: #172033;
                border: 1px solid #334155;
                border-radius: 8px;
                padding: 8px 14px;
                color: #fbbf24;
                font-size: 11.5px;
            }
        """)

    # ---- Model Loading ----
    def _load_model_async(self):
        self._loader = ModelLoaderWorker()
        self._loader.loaded.connect(self._on_model_loaded)
        self._loader.failed.connect(self._on_model_failed)
        self._loader.start()

    def _on_model_loaded(self, engine: TumorDetectorEngine):
        self.engine = engine
        self.model_status_lbl.setText("✓  مدل ResNet34-TransUNet آماده است")
        self.model_status_lbl.setObjectName("StatusPillReady")
        self.model_status_lbl.style().unpolish(self.model_status_lbl)
        self.model_status_lbl.style().polish(self.model_status_lbl)
        if self.current_image_path is not None:
            self.btn_analyze.setEnabled(True)

    def _on_model_failed(self, err: str):
        self.model_status_lbl.setText("✗  خطا در بارگذاری مدل")
        self.model_status_lbl.setObjectName("StatusPillError")
        self.model_status_lbl.style().unpolish(self.model_status_lbl)
        self.model_status_lbl.style().polish(self.model_status_lbl)
        QMessageBox.critical(self, "خطای بارگذاری مدل", f"امکان بارگذاری مدل هوش مصنوعی وجود ندارد:\n{err}")

    # ---- Drag & Drop ----
    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        if not urls:
            return
        path = Path(urls[0].toLocalFile())
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}:
            self.load_image(path)
        else:
            QMessageBox.warning(self, "فرمت نامعتبر", "لطفاً یک فایل تصویر معتبر (PNG, JPG, BMP, TIFF) انتخاب کنید.")

    # ---- Image Selection & Inference ----
    def select_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "انتخاب تصویر MRI مغز",
            "",
            "تصاویر پزشکی (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;همه فایل‌ها (*.*)",
        )
        if file_path:
            self.load_image(Path(file_path))

    def load_image(self, path: Path):
        try:
            pil_img = Image.open(path).convert("RGB")
        except Exception as exc:
            QMessageBox.critical(self, "خطای باز کردن تصویر", f"امکان خواندن تصویر وجود ندارد:\n{exc}")
            return

        self.current_image_path = path
        self.current_result = None
        self.current_visuals = None
        self.card_orig.set_pixmap(pil_to_qpixmap(pil_img))
        self.card_overlay.set_pixmap(None, "در حال آماده‌سازی برای تحلیل...")
        self.card_heat.set_pixmap(None, "در حال آماده‌سازی برای تحلیل...")
        self.btn_save.setEnabled(False)

        if self.engine is not None:
            self.btn_analyze.setEnabled(True)
            self.run_analysis()
        else:
            self.verdict_lbl.setText("تصویر بارگذاری شد؛ منتظر آماده شدن مدل...")

    def run_analysis(self):
        if self.engine is None or self.current_image_path is None:
            return
        self.btn_open.setEnabled(False)
        self.btn_analyze.setEnabled(False)
        self.btn_save.setEnabled(False)
        self.verdict_lbl.setText("⏳  در حال پردازش تصویر MRI...")
        self.verdict_lbl.setObjectName("VerdictNeutral")
        self.verdict_lbl.style().unpolish(self.verdict_lbl)
        self.verdict_lbl.style().polish(self.verdict_lbl)

        self._worker = InferenceWorker(self.engine, self.current_image_path, self.chk_tta.isChecked())
        self._worker.finished_result.connect(self._on_analysis_done)
        self._worker.failed.connect(self._on_analysis_failed)
        self._worker.start()

    def _on_analysis_done(self, result: DetectionResult):
        self.current_result = result
        self.btn_open.setEnabled(True)
        self.btn_analyze.setEnabled(True)
        self.btn_save.setEnabled(True)
        self._render_result()

    def _on_analysis_failed(self, err: str):
        self.btn_open.setEnabled(True)
        self.btn_analyze.setEnabled(True)
        QMessageBox.critical(self, "خطا در تحلیل", f"در هنگام پردازش تصویر خطایی رخ داد:\n{err}")

    def on_threshold_changed(self, value: int):
        thr = value / 100.0
        self.thr_val_lbl.setText(fa_num(f"{thr:.2f}"))
        if self.current_result is not None:
            self._render_result()

    def _render_result(self):
        if self.current_result is None:
            return
        thr = self.thr_slider.value() / 100.0
        vis = self.current_result.build_visuals(threshold=thr)
        self.current_visuals = vis

        self.card_overlay.set_pixmap(pil_to_qpixmap(vis["overlay_img"]))
        self.card_heat.set_pixmap(pil_to_qpixmap(vis["heatmap_img"]))

        if vis["has_tumor"]:
            self.verdict_lbl.setText("⚠️  تومور مغزی شناسایی شد")
            self.verdict_lbl.setObjectName("VerdictTumor")
        else:
            self.verdict_lbl.setText("✓  تومور مغزی مشاهده نشد (سالم)")
            self.verdict_lbl.setObjectName("VerdictHealthy")
        self.verdict_lbl.style().unpolish(self.verdict_lbl)
        self.verdict_lbl.style().polish(self.verdict_lbl)

        self.lbl_type_val.setText(vis["tumor_cls_name_fa"])
        self.lbl_area_val.setText(fa_num(f"{vis['area_pct']:.2f}% ({vis['area_px']:,} پیکسل)"))
        self.lbl_conf_val.setText(fa_num(f"{vis['max_prob'] * 100.0:.1f}%"))
        self.lbl_time_val.setText(fa_num(f"{self.current_result.elapsed_ms:.0f} میلی‌ثانیه"))

        for idx, prob in enumerate(self.current_result.cls_probs):
            pct = float(prob) * 100.0
            self.cls_bars[idx].setValue(int(round(pct * 10)))
            self.cls_pct_lbls[idx].setText(fa_num(f"{pct:.1f}%"))

    def save_report_image(self):
        if self.current_result is None or self.current_visuals is None:
            return
        default_name = f"{self.current_image_path.stem}_tumor_result.png" if self.current_image_path else "tumor_result.png"
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "ذخیره تصویر خروجی تشخیص",
            default_name,
            "تصویر PNG (*.png);;تصویر JPG (*.jpg)",
        )
        if not out_path:
            return

        orig_pil = Image.fromarray(self.current_result.orig_rgb)
        ov_pil = self.current_visuals["overlay_img"]
        hm_pil = self.current_visuals["heatmap_img"]
        w, h = orig_pil.size
        gap = 12
        canvas = Image.new("RGB", (w * 3 + gap * 4, h + gap * 2), (11, 17, 32))
        canvas.paste(orig_pil, (gap, gap))
        canvas.paste(ov_pil, (w + gap * 2, gap))
        canvas.paste(hm_pil, (w * 2 + gap * 3, gap))
        canvas.save(out_path)
        QMessageBox.information(self, "ذخیره موفق", f"تصویر نتیجه با موفقیت ذخیره شد:\n{out_path}")


def main():
    app = QApplication(sys.argv)
    app.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
    font = QFont("Segoe UI", 10)
    app.setFont(font)

    win = BrainTumorApp()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
