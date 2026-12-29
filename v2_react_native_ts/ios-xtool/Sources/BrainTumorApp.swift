import SwiftUI
import WebKit

/// Native iOS SwiftUI + WKWebView shell for xtool (Linux / WSL / macOS cross-compilation).
/// Hosts the compiled React Native + TypeScript Persian UI (`dist/`) and bundled ONNX model offline.
@main
struct BrainTumorDetectorV2App: App {
    var body: some Scene {
        WindowGroup {
            OfflineWebShell()
                .ignoresSafeArea(.container, edges: .bottom)
        }
    }
}

struct OfflineWebShell: UIViewRepresentable {
    func makeUIView(context: Context) -> WKWebView {
        let cfg = WKWebViewConfiguration()
        cfg.allowsInlineMediaPlayback = true
        cfg.preferences.setValue(true, forKey: "allowFileAccessFromFileURLs")
        let webView = WKWebView(frame: .zero, configuration: cfg)
        webView.scrollView.bounces = false
        webView.backgroundColor = UIColor(red: 0.027, green: 0.051, blue: 0.098, alpha: 1.0)

        if let indexURL = Bundle.module.url(forResource: "index", withExtension: "html", subdirectory: "Resources/dist") {
            let rootDir = indexURL.deletingLastPathComponent()
            webView.loadFileURL(indexURL, allowingReadAccessTo: rootDir)
        }
        return webView
    }

    func updateUIView(_ uiView: WKWebView, context: Context) {}
}
