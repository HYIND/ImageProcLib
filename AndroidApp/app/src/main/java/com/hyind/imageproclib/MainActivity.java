package com.hyind.imageproclib;

import android.Manifest;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.ImageFormat;
import android.graphics.Matrix;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.os.Bundle;
import android.os.SystemClock;
import android.util.Log;
import android.util.Size;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.appcompat.app.AppCompatActivity;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.ImageProxy;
import androidx.camera.core.Preview;
import androidx.camera.core.resolutionselector.AspectRatioStrategy;
import androidx.camera.core.resolutionselector.ResolutionSelector;
import androidx.camera.core.resolutionselector.ResolutionStrategy;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.core.content.ContextCompat;

import com.google.common.util.concurrent.ListenableFuture;
import com.hyind.imageproclib.databinding.ActivityMainBinding;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

public class MainActivity extends AppCompatActivity {

    private ActivityMainBinding binding;
    private ProcessCameraProvider cameraProvider;
    private ExecutorService cameraExecutor;
    private ActivityResultLauncher<String> cameraPermissionLauncher;

    /** 整个 Activity 共用一个 NativeScanner；只在 cameraExecutor 线程上创建、调用和释放。 */
    private volatile NativeScanner scanner;

    private final AtomicBoolean captureRequested = new AtomicBoolean(false);
    private final AtomicBoolean paused = new AtomicBoolean(false);
    private volatile boolean cameraReady = false;

    /** 相机页实时检测间隔（毫秒），避免每帧都跑模型。 */
    private static final long LIVE_DETECT_INTERVAL_MS = 400L;
    /** 预设分辨率档位（4:3，从高到低）；启动时逐级检查，选第一个设备支持的档位并固定使用。 */
    private static final Size[] PRESET_RESOLUTIONS = {
            new Size(1920, 1440),
            new Size(1280, 960),
            new Size(640, 480),
    };
    /** 最近一次实时检测的时间（uptimeMillis），只在 cameraExecutor 线程读写。 */
    private volatile long lastLiveDetectMs = 0L;
    /** 最近一次实时检测状态：-1=初始, 0=未检测到, 1=已检测到（用于避免重复刷新状态文字）。 */
    private volatile int lastLiveState = -1;
    private int loggedFrameW = 0;
    private int loggedFrameH = 0;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        binding = ActivityMainBinding.inflate(getLayoutInflater());
        setContentView(binding.getRoot());

        cameraExecutor = Executors.newSingleThreadExecutor();

        // 启动时验证 libscanlab_jni.so（ImageCore + OpenCV）已正确加载
        try {
            Log.i("ScanLab", "native: " + NativeScanner.nativeCoreInfo());
        } catch (Throwable t) {
            Log.e("ScanLab", "native init failed", t);
        }

        // 在相机分析同一个单线程 executor 上初始化 Scanner（保证与后续 detect 串行），
        // 模型优先用 assets/model/doc_unet.onnx（首次启动复制到 filesDir），缺失时 core 会退回 Canny。
        cameraExecutor.execute(this::initScanner);

        cameraPermissionLauncher = registerForActivityResult(
                new ActivityResultContracts.RequestPermission(),
                granted -> {
                    if (granted) {
                        openCamera();
                    } else {
                        binding.statusText.setText(R.string.camera_permission_denied);
                    }
                });

        binding.captureButton.setOnClickListener(v -> {
            if (!cameraReady || paused.get()) {
                return;
            }
            binding.captureButton.setEnabled(false);
            binding.statusText.setText(R.string.status_capturing);
            captureRequested.set(true);
        });

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            openCamera();
        } else {
            binding.statusText.setText(R.string.camera_requesting_permission);
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA);
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        paused.set(false);
        captureRequested.set(false);
        lastLiveDetectMs = 0L;
        lastLiveState = -1;
        if (binding != null && cameraReady) {
            binding.captureButton.setEnabled(true);
            binding.statusText.setText(R.string.camera_ready);
            binding.detectOverlay.clear();
        }
    }

    private void openCamera() {
        binding.statusText.setText(R.string.camera_starting);
        final ListenableFuture<ProcessCameraProvider> providerFuture = ProcessCameraProvider.getInstance(this);
        providerFuture.addListener(() -> {
            try {
                cameraProvider = providerFuture.get();
                bindUseCases();
            } catch (Exception e) {
                binding.statusText.setText("相机初始化失败: " + e.getMessage());
            }
        }, ContextCompat.getMainExecutor(this));
    }

    private void bindUseCases() {
        // 启动时按 1920x1440 -> 1280x960 -> 640x480 顺序查询后置摄像头支持的分析尺寸，
        // 选中第一个支持的档位后整个生命周期固定使用。
        // 预览与分析共用同一个 selector 保证画面比例一致（fitCenter）。
        // 检测侧固定把输入缩到一半（见 Scanner_CV::detect），分辨率越高送进 ONNX 的图越大，
        // 实时检测耗时会上升；回退规则用 CLOSEST_LOWER_THEN_HIGHER，尽量避免跳到超大尺寸。
        final Size target = pickResolution();
        loggedFrameW = 0;
        loggedFrameH = 0;
        Log.i("ScanLab", "bind target=" + target.getWidth() + "x" + target.getHeight());
        final ResolutionSelector selector = new ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                .setResolutionStrategy(new ResolutionStrategy(
                        target, ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER))
                .build();

        final Preview preview = new Preview.Builder()
                .setResolutionSelector(selector)
                .build();
        preview.setSurfaceProvider(binding.previewView.getSurfaceProvider());

        final ImageAnalysis analysis = new ImageAnalysis.Builder()
                .setResolutionSelector(selector)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .setOutputImageRotationEnabled(true)
                .build();
        analysis.setAnalyzer(cameraExecutor, this::analyzeFrame);

        cameraProvider.unbindAll();
        try {
            cameraProvider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis);
            cameraReady = true;
            binding.captureButton.setEnabled(true);
            binding.statusText.setText(R.string.camera_ready);
        } catch (Exception e) {
            binding.statusText.setText("相机绑定失败: " + e.getMessage());
        }
    }

    /**
     * 按预设档位从高到低查询后置摄像头的 Camera2 分析输出尺寸（YUV_420_888），
     * 返回第一个支持的预设档位；查询失败或都不支持时返回最低档 640x480，
     * 由 CameraX 的 fallback 规则兜底。
     */
    private Size pickResolution() {
        final Size lowest = PRESET_RESOLUTIONS[PRESET_RESOLUTIONS.length - 1];
        try {
            final CameraManager cm = (CameraManager) getSystemService(Context.CAMERA_SERVICE);
            if (cm != null) {
                for (String id : cm.getCameraIdList()) {
                    final CameraCharacteristics cc = cm.getCameraCharacteristics(id);
                    final Integer facing = cc.get(CameraCharacteristics.LENS_FACING);
                    if (facing == null || facing != CameraCharacteristics.LENS_FACING_BACK) {
                        continue;
                    }
                    final StreamConfigurationMap scm = cc.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
                    final Size[] sizes = scm != null ? scm.getOutputSizes(ImageFormat.YUV_420_888) : null;
                    if (sizes == null) {
                        break;
                    }
                    for (Size preset : PRESET_RESOLUTIONS) {
                        for (Size s : sizes) {
                            final int longSide = Math.max(s.getWidth(), s.getHeight());
                            final int shortSide = Math.min(s.getWidth(), s.getHeight());
                            if (longSide == preset.getWidth() && shortSide == preset.getHeight()) {
                                Log.i("ScanLab", "resolution pick=" + preset.getWidth() + "x" + preset.getHeight());
                                return preset;
                            }
                        }
                    }
                    break;
                }
            }
        } catch (Throwable t) {
            Log.w("ScanLab", "query camera sizes failed", t);
        }
        Log.i("ScanLab", "resolution pick=" + lowest.getWidth() + "x" + lowest.getHeight() + " (fallback)");
        return lowest;
    }

    private void analyzeFrame(ImageProxy image) {
        final boolean isCapture;
        final Bitmap frame;
        try {
            if (paused.get()) {
                return;
            }
            isCapture = captureRequested.compareAndSet(true, false);
            if (!isCapture) {
                // 实时检测：没有 Scanner 或未到间隔就跳过，避免每帧转换 + 推理
                if (scanner == null) {
                    return;
                }
                final long now = SystemClock.uptimeMillis();
                if (now - lastLiveDetectMs < LIVE_DETECT_INTERVAL_MS) {
                    return;
                }
                lastLiveDetectMs = now;
            }
            frame = toBitmap(image);
        } finally {
            image.close();
        }
        if (frame == null) {
            if (isCapture) {
                runOnUiThread(() -> {
                    if (!isFinishing() && !isDestroyed()) {
                        binding.captureButton.setEnabled(true);
                        binding.statusText.setText(R.string.camera_ready);
                    }
                });
            }
            return;
        }

        final int fw = frame.getWidth();
        final int fh = frame.getHeight();
        if (fw != loggedFrameW || fh != loggedFrameH) {
            loggedFrameW = fw;
            loggedFrameH = fh;
            Log.i("ScanLab", "analysis frame=" + fw + "x" + fh);
        }

        if (isCapture) {
            handleCapture(frame);
        } else {
            handleLiveDetect(frame);
        }
    }

    /** 相机取景页的实时检测：只更新叠加层与状态文字，不修改 Scanner 之外的状态。 */
    private void handleLiveDetect(Bitmap frame) {
        final float[] quad = detectQuad(frame);
        final int fw = frame.getWidth();
        final int fh = frame.getHeight();
        final boolean detected = quad != null;
        runOnUiThread(() -> {
            if (isFinishing() || isDestroyed() || paused.get()) {
                return;
            }
            if (detected) {
                binding.detectOverlay.setResult(quad, fw, fh);
            } else {
                binding.detectOverlay.clear();
            }
            final int state = detected ? 1 : 0;
            if (state != lastLiveState) {
                lastLiveState = state;
                binding.statusText.setText(detected
                        ? R.string.camera_detected : R.string.camera_no_document);
            }
        });
    }

    /** 抓拍：暂停实时检测，对抓拍到的整帧重新检测并按结果进入预览编辑页。 */
    private void handleCapture(Bitmap captured) {
        paused.set(true);
        runOnUiThread(() -> {
            if (!isFinishing() && !isDestroyed()) {
                binding.detectOverlay.clear();
                binding.statusText.setText(R.string.status_detecting);
            }
        });

        // 自动检测文档四边形；检测不到时退回内缩矩形，用户仍可在预览页手动调整。
        float[] quad = detectQuad(captured);
        if (quad == null) {
            quad = defaultQuad(captured.getWidth(), captured.getHeight());
        }
        Log.i("ScanLab", "capture quad=" + Arrays.toString(quad)
                + " size=" + captured.getWidth() + "x" + captured.getHeight());
        CaptureStore.set(captured, quad);

        runOnUiThread(() -> {
            if (isFinishing() || isDestroyed()) {
                paused.set(false);
                return;
            }
            startActivity(new Intent(MainActivity.this, CaptureActivity.class));
        });
    }

    /** 在 cameraExecutor 线程初始化 NativeScanner 并加载模型（assets 首次复制到 filesDir）。 */
    private void initScanner() {
        try {
            final NativeScanner s = new NativeScanner();
            final File model = ensureModelFile();
            final boolean ok = s.init(model != null ? model.getAbsolutePath() : "", 0.25f);
            scanner = s;
            Log.i("ScanLab", "scanner ready=" + ok + " model=" + (model != null ? model.getAbsolutePath() : "<none>"));
        } catch (Throwable t) {
            Log.e("ScanLab", "scanner init failed", t);
        }
    }

    /** 将 assets/model/doc_unet.onnx 复制到 filesDir（只复制一次），失败返回 null。 */
    private File ensureModelFile() {
        final File target = new File(getFilesDir(), "doc_unet.onnx");
        if (target.exists() && target.length() > 0) {
            return target;
        }
        final File tmp = new File(getFilesDir(), "doc_unet.onnx.tmp");
        try (InputStream in = getAssets().open("model/doc_unet.onnx");
             OutputStream out = new FileOutputStream(tmp)) {
            final byte[] buf = new byte[64 * 1024];
            int n;
            while ((n = in.read(buf)) > 0) {
                out.write(buf, 0, n);
            }
        } catch (IOException e) {
            Log.e("ScanLab", "copy model asset failed", e);
            //noinspection ResultOfMethodCallIgnored
            tmp.delete();
            return null;
        }
        if (!tmp.renameTo(target)) {
            //noinspection ResultOfMethodCallIgnored
            tmp.delete();
            return target.exists() ? target : null;
        }
        return target;
    }

    /** 对抓拍图调用 native detect；返回 8 个坐标（TL/TR/BR/BL），失败返回 null。 */
    private float[] detectQuad(Bitmap bmp) {
        final NativeScanner s = scanner;
        if (s == null) {
            return null;
        }
        final int w = bmp.getWidth();
        final int h = bmp.getHeight();
        final int[] px = new int[w * h];
        bmp.getPixels(px, 0, w, 0, 0, w, h);
        final float[] q = s.detect(px, w, h);
        if (q == null || q.length < 8) {
            return null;
        }
        return Arrays.copyOf(q, 8);
    }

    private static Bitmap toBitmap(ImageProxy image) {
        final int w = image.getWidth();
        final int h = image.getHeight();
        if (w <= 0 || h <= 0 || image.getPlanes().length == 0) {
            return null;
        }
        final ImageProxy.PlaneProxy plane = image.getPlanes()[0];
        if (plane.getPixelStride() != 4) {
            return null;
        }
        final ByteBuffer buffer = plane.getBuffer();
        // 注意：不要用 ByteBuffer.get(int index, byte[] dst, int offset, int len)，
        // 它是 Java 13 / 较高 Android API 才有的方法，在低版本真机上会 NoSuchMethodError。
        // 这里用 duplicate + position + get(byte[], int, int)，所有 API 级别都支持。
        final ByteBuffer rowBuffer = buffer.duplicate();
        final int rowStride = plane.getRowStride();
        final int rowLen = w * 4;
        final byte[] row = new byte[rowLen];
        final int[] pixels = new int[w * h];
        for (int y = 0; y < h; y++) {
            final int start = y * rowStride;
            if (start < 0 || start >= buffer.limit()) {
                break;
            }
            final int available = Math.min(rowLen, buffer.limit() - start);
            rowBuffer.position(start);
            rowBuffer.get(row, 0, available);
            final int base = y * w;
            for (int x = 0, o = 0; x < w; x++, o += 4) {
                final int r = row[o] & 0xFF;
                final int g = row[o + 1] & 0xFF;
                final int b = row[o + 2] & 0xFF;
                final int a = row[o + 3] & 0xFF;
                pixels[base + x] = (a << 24) | (r << 16) | (g << 8) | b;
            }
        }
        Bitmap bitmap = Bitmap.createBitmap(pixels, w, h, Bitmap.Config.ARGB_8888);
        final int rotation = image.getImageInfo().getRotationDegrees();
        if (rotation != 0) {
            final Matrix matrix = new Matrix();
            matrix.postRotate(rotation);
            final Bitmap rotated = Bitmap.createBitmap(bitmap, 0, 0, w, h, matrix, true);
            if (rotated != bitmap) {
                bitmap.recycle();
            }
            bitmap = rotated;
        }
        return bitmap;
    }

    private static float[] defaultQuad(int w, int h) {
        final float mx = w * 0.1f;
        final float my = h * 0.1f;
        return new float[]{mx, my, w - mx, my, w - mx, h - my, mx, h - my};
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (cameraProvider != null) {
            cameraProvider.unbindAll();
        }
        if (cameraExecutor != null) {
            cameraExecutor.execute(() -> {
                final NativeScanner s = scanner;
                scanner = null;
                if (s != null) {
                    s.close();
                }
            });
            cameraExecutor.shutdown();
        }
    }
}
