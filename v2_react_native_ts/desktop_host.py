"""
Minimal native Chromium desktop shell for Brain Tumor Detector v2.0
(React Native + TypeScript + ONNX Runtime Web WASM).
Serves the compiled `dist/` bundle on a local loopback port for full WASM & offline model loading.
"""
from __future__ import annotations

import functools
import http.server
import socketserver
import sys
import threading
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow
from PySide6.QtWebEngineCore import QWebEngineDownloadRequest, QWebEngineSettings
from PySide6.QtWebEngineWidgets import QWebEngineView


def get_dist_dir() -> Path:
    if getattr(sys, "frozen", False):
        base = Path(sys.executable).resolve().parent
        for cand in [base / "dist", base / "_internal" / "dist"]:
            if cand.exists():
                return cand
    return Path(__file__).resolve().parent / "dist"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".mjs": "application/javascript",
        ".js": "application/javascript",
        ".wasm": "application/wasm",
        ".onnx": "application/octet-stream",
    }

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format, *args):
        pass


class ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def start_local_server(dist_dir: Path) -> tuple[ThreadedTCPServer, int]:
    handler = functools.partial(QuietHandler, directory=str(dist_dir))
    server = ThreadedTCPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, port


class DesktopWindow(QMainWindow):
    def __init__(self, url: str):
        super().__init__()
        self.setWindowTitle("سامانه هوشمند تشخیص تومور مغزی — نسخه ۲.۰")
        self.resize(1360, 840)
        self.setMinimumSize(1024, 700)
        self.setLayoutDirection(Qt.LayoutDirection.RightToLeft)

        self.view = QWebEngineView(self)
        settings = self.view.settings()
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptEnabled, True)

        profile = self.view.page().profile()
        profile.downloadRequested.connect(self._on_download)

        self.view.setUrl(QUrl(url))
        self.setCentralWidget(self.view)

    def _on_download(self, req: QWebEngineDownloadRequest):
        suggested = req.downloadFileName() or "tumor_report_v2.png"
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "ذخیره تصویر گزارش تشخیص تومور",
            suggested,
            "تصویر PNG (*.png)",
        )
        if out_path:
            req.setDownloadDirectory(str(Path(out_path).parent))
            req.setDownloadFileName(Path(out_path).name)
            req.accept()
        else:
            req.cancel()


def main():
    dist_dir = get_dist_dir()
    server, port = start_local_server(dist_dir)
    app = QApplication(sys.argv)
    app.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
    win = DesktopWindow(f"http://127.0.0.1:{port}/index.html")
    win.show()
    code = app.exec()
    server.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
