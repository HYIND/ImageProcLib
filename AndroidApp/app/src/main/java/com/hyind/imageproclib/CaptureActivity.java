package com.hyind.imageproclib;

import android.content.ContentValues;
import android.graphics.Bitmap;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.os.Handler;
import android.os.Looper;
import android.provider.MediaStore;
import android.text.TextUtils;
import android.util.Log;
import android.view.View;
import android.widget.CheckBox;
import android.widget.LinearLayout;
import android.widget.TextView;

import androidx.appcompat.app.AlertDialog;
import androidx.appcompat.app.AppCompatActivity;

import com.hyind.imageproclib.databinding.ActivityCaptureBinding;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** 抓拍后：调整四边形 → 矫正 → 文档增强 → 保存。 */
public class CaptureActivity extends AppCompatActivity {

    private static final class EnhanceOptions {
        boolean shadowRemoval = false;
        int mode = NativeScanner.MODE_COLOR;

        boolean isDefault() {
            return !shadowRemoval && mode == NativeScanner.MODE_COLOR;
        }

        void reset() {
            shadowRemoval = false;
            mode = NativeScanner.MODE_COLOR;
        }
    }

    private ActivityCaptureBinding binding;
    private Bitmap sourceBitmap;
    private Bitmap correctedBitmap;
    private Bitmap previewBitmap;
    private final EnhanceOptions options = new EnhanceOptions();

    /** 仅在 worker 单线程上创建、调用和释放，避免并发访问同一个 Scanner。 */
    private NativeScanner scanner;
    private ExecutorService worker;
    private Handler mainHandler;
    private boolean busy = false;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        binding = ActivityCaptureBinding.inflate(getLayoutInflater());
        setContentView(binding.getRoot());

        sourceBitmap = CaptureStore.bitmap();
        final float[] quad = CaptureStore.quad();
        if (sourceBitmap == null || quad == null) {
            finish();
            return;
        }

        worker = Executors.newSingleThreadExecutor();
        mainHandler = new Handler(Looper.getMainLooper());

        binding.quadView.setImage(sourceBitmap, quad);
        binding.retakeButton.setOnClickListener(v -> finish());
        binding.correctButton.setOnClickListener(v -> correctAndShowResult());
        binding.enhanceButton.setOnClickListener(v -> showEnhanceDialog());
        binding.resetButton.setOnClickListener(v -> {
            options.reset();
            applyOptions();
        });
        binding.backToEditButton.setOnClickListener(v -> showEditStage());
        binding.saveButton.setOnClickListener(v -> saveCurrent());

        showEditStage();
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (worker != null) {
            // 排到同一线程上释放，保证不会和正在执行的 correct / postprocess 并发
            worker.execute(() -> {
                if (scanner != null) {
                    scanner.close();
                    scanner = null;
                }
            });
            worker.shutdown();
        }
    }

    /** 只能在 worker 线程调用；correct / postprocess 不依赖模型，无需 init。 */
    private NativeScanner scanner() {
        if (scanner == null) {
            scanner = new NativeScanner();
        }
        return scanner;
    }

    private void showEditStage() {
        binding.quadView.setVisibility(View.VISIBLE);
        binding.resultImage.setVisibility(View.GONE);
        binding.editBar.setVisibility(View.VISIBLE);
        binding.resultBar.setVisibility(View.GONE);
        binding.statusText.setText(R.string.hint_edit_quad);
    }

    private void showResultStage() {
        binding.quadView.setVisibility(View.GONE);
        binding.resultImage.setVisibility(View.VISIBLE);
        binding.editBar.setVisibility(View.GONE);
        binding.resultBar.setVisibility(View.VISIBLE);
        binding.resultImage.setImageBitmap(previewBitmap);
        updateResultStatus();
    }

    private void correctAndShowResult() {
        if (busy) {
            return;
        }
        final float[] quad = binding.quadView.getQuad();
        setBusy(true);
        binding.statusText.setText(R.string.status_correcting);
        worker.execute(() -> {
            Bitmap result = null;
            try {
                final int w = sourceBitmap.getWidth();
                final int h = sourceBitmap.getHeight();
                final int[] px = new int[w * h];
                sourceBitmap.getPixels(px, 0, w, 0, 0, w, h);
                final int[] outSize = new int[2];
                final int[] corrected = scanner().correct(px, w, h, quad, outSize);
                if (corrected != null) {
                    result = Bitmap.createBitmap(corrected, outSize[0], outSize[1],
                            Bitmap.Config.ARGB_8888);
                    Log.i("ScanLab", "capture correct: " + outSize[0] + "x" + outSize[1]);
                } else {
                    Log.w("ScanLab", "capture correct failed: quad=" + java.util.Arrays.toString(quad));
                }
            } catch (Throwable e) {
                Log.e("ScanLab", "capture correct error", e);
                result = null;
            }
            final Bitmap corrected = result;
            mainHandler.post(() -> {
                if (isFinishing() || isDestroyed()) {
                    return;
                }
                setBusy(false);
                if (corrected == null) {
                    binding.statusText.setText(R.string.correct_failed);
                    return;
                }
                correctedBitmap = corrected;
                previewBitmap = corrected;
                options.reset();
                showResultStage();
            });
        });
    }

    private void applyOptions() {
        if (busy || correctedBitmap == null) {
            return;
        }
        if (options.isDefault()) {
            previewBitmap = correctedBitmap;
            binding.resultImage.setImageBitmap(previewBitmap);
            updateResultStatus();
            return;
        }
        final boolean shadow = options.shadowRemoval;
        final int mode = options.mode;
        setBusy(true);
        binding.statusText.setText(R.string.status_processing);
        worker.execute(() -> {
            Bitmap result = null;
            try {
                final int w = correctedBitmap.getWidth();
                final int h = correctedBitmap.getHeight();
                final int[] px = new int[w * h];
                correctedBitmap.getPixels(px, 0, w, 0, 0, w, h);
                final int[] processed = scanner().postprocess(px, w, h, shadow, mode);
                if (processed != null) {
                    result = Bitmap.createBitmap(processed, w, h, Bitmap.Config.ARGB_8888);
                    Log.i("ScanLab", "capture postprocess: shadow=" + shadow + " mode=" + mode
                            + " " + w + "x" + h);
                } else {
                    Log.w("ScanLab", "capture postprocess failed: shadow=" + shadow + " mode=" + mode);
                }
            } catch (Throwable e) {
                Log.e("ScanLab", "capture postprocess error", e);
                result = null;
            }
            final Bitmap processed = result;
            mainHandler.post(() -> {
                if (isFinishing() || isDestroyed()) {
                    return;
                }
                setBusy(false);
                if (processed == null) {
                    binding.statusText.setText(R.string.enhance_failed);
                    return;
                }
                previewBitmap = processed;
                binding.resultImage.setImageBitmap(previewBitmap);
                updateResultStatus();
            });
        });
    }

    private void updateResultStatus() {
        final List<String> parts = new ArrayList<>();
        if (options.shadowRemoval) {
            parts.add(getString(R.string.enhance_shadow));
        }
        if (options.mode == NativeScanner.MODE_BINARIZE) {
            parts.add(getString(R.string.enhance_binarize));
        } else if (options.mode == NativeScanner.MODE_GRAY) {
            parts.add(getString(R.string.enhance_gray));
        }
        if (parts.isEmpty()) {
            binding.statusText.setText(R.string.status_preview_original);
        } else {
            binding.statusText.setText(getString(R.string.status_preview_prefix) + TextUtils.join(" + ", parts));
        }
        binding.resetButton.setEnabled(!busy && !options.isDefault());
    }

    private void setBusy(boolean value) {
        busy = value;
        final boolean enable = !value;
        binding.retakeButton.setEnabled(enable);
        binding.correctButton.setEnabled(enable);
        binding.enhanceButton.setEnabled(enable);
        binding.backToEditButton.setEnabled(enable);
        binding.saveButton.setEnabled(enable);
        binding.resetButton.setEnabled(enable && !options.isDefault());
    }

    private void showEnhanceDialog() {
        final float density = getResources().getDisplayMetrics().density;
        final int pad = (int) (20f * density);

        final LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        layout.setPadding(pad, pad / 2, pad, 0);

        final TextView hint = new TextView(this);
        hint.setText(R.string.enhance_hint);
        hint.setTextSize(13f);
        layout.addView(hint);

        final CheckBox shadowBox = new CheckBox(this);
        shadowBox.setText(R.string.enhance_shadow);
        shadowBox.setChecked(options.shadowRemoval);
        layout.addView(shadowBox);

        final CheckBox grayBox = new CheckBox(this);
        grayBox.setText(R.string.enhance_gray);
        layout.addView(grayBox);

        final CheckBox binBox = new CheckBox(this);
        binBox.setText(R.string.enhance_binarize);
        layout.addView(binBox);

        final boolean bin = options.mode == NativeScanner.MODE_BINARIZE;
        binBox.setChecked(bin);
        grayBox.setChecked(bin || options.mode == NativeScanner.MODE_GRAY);
        grayBox.setEnabled(!bin);
        binBox.setOnCheckedChangeListener((buttonView, isChecked) -> {
            grayBox.setEnabled(!isChecked);
            if (isChecked) {
                grayBox.setChecked(true);
            }
        });

        new AlertDialog.Builder(this)
                .setTitle(R.string.enhance_title)
                .setView(layout)
                .setPositiveButton(R.string.dialog_ok, (dialog, which) -> {
                    options.shadowRemoval = shadowBox.isChecked();
                    if (binBox.isChecked()) {
                        options.mode = NativeScanner.MODE_BINARIZE;
                    } else if (grayBox.isChecked()) {
                        options.mode = NativeScanner.MODE_GRAY;
                    } else {
                        options.mode = NativeScanner.MODE_COLOR;
                    }
                    applyOptions();
                })
                .setNegativeButton(R.string.dialog_cancel, null)
                .show();
    }

    private void saveCurrent() {
        if (busy || previewBitmap == null) {
            return;
        }
        final Bitmap bitmap = previewBitmap;
        final String name = "capture_" + new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US)
                .format(new Date()) + ".png";
        setBusy(true);
        binding.statusText.setText(R.string.status_saving);
        worker.execute(() -> {
            String message;
            try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    final ContentValues values = new ContentValues();
                    values.put(MediaStore.Images.Media.DISPLAY_NAME, name);
                    values.put(MediaStore.Images.Media.MIME_TYPE, "image/png");
                    values.put(MediaStore.Images.Media.RELATIVE_PATH,
                            Environment.DIRECTORY_PICTURES + "/ImageProcLib");
                    values.put(MediaStore.Images.Media.IS_PENDING, 1);
                    final Uri uri = getContentResolver().insert(
                            MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values);
                    if (uri == null) {
                        throw new IOException("无法创建媒体库记录");
                    }
                    try (OutputStream out = getContentResolver().openOutputStream(uri)) {
                        if (out == null || !bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)) {
                            throw new IOException("编码 PNG 失败");
                        }
                    }
                    values.clear();
                    values.put(MediaStore.Images.Media.IS_PENDING, 0);
                    getContentResolver().update(uri, values, null, null);
                    message = "已保存到相册：Pictures/ImageProcLib/" + name;
                } else {
                    final File dir = new File(getExternalFilesDir(Environment.DIRECTORY_PICTURES), "ImageProcLib");
                    if (!dir.exists() && !dir.mkdirs()) {
                        throw new IOException("无法创建保存目录");
                    }
                    final File file = new File(dir, name);
                    try (OutputStream out = new FileOutputStream(file)) {
                        if (!bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)) {
                            throw new IOException("编码 PNG 失败");
                        }
                    }
                    message = "已保存：" + file.getAbsolutePath();
                }
            } catch (Exception e) {
                message = "保存失败：" + e.getMessage();
            }
            final String text = message;
            mainHandler.post(() -> {
                if (isFinishing() || isDestroyed()) {
                    return;
                }
                setBusy(false);
                binding.statusText.setText(text);
            });
        });
    }
}
