package ir.residenttrace.braintumordetector;

import android.content.Intent;
import android.net.Uri;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebView;

public class ImageChooserChromeClient extends WebChromeClient {
    private final MainActivity activity;

    public ImageChooserChromeClient(MainActivity activity) {
        this.activity = activity;
    }

    @Override
    public boolean onShowFileChooser(
            WebView view,
            ValueCallback<Uri[]> callback,
            FileChooserParams params
    ) {
        return activity.openImageChooser(callback);
    }
}
