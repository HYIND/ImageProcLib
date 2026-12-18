package com.hyind.imageproclib;

/**
 * ImageCore（C++）的 Java 入口。
 * 加载 libscanlab_jni.so（内部静态链接了 ImageCore + OpenCV core/imgproc）。
 *
 * 生命周期：
 *   NativeScanner scanner = new NativeScanner(); // nativeCreate
 *   scanner.init(modelPath, 0.25f);              // nativeInit
 *   float[] quad = scanner.detect(argb, w, h);   // nativeDetect
 *   int[] out = scanner.correct(argb, w, h, quad, outSize); // nativeCorrect
 *   scanner.close();                             // nativeRelease
 *
 * 图片约定：输入/输出像素都是 Android ARGB_8888 的 int[]（Bitmap.getPixels / setPixels 格式），
 * 四角坐标顺序固定为 TL, TR, BR, BL（左上、右上、右下、左下），单位为图片像素。
 * detect / correct 可能耗时较长，请在后台线程调用；同一 NativeScanner 不要并发调用。
 */
final class NativeScanner implements AutoCloseable {

    static {
        System.loadLibrary("scanlab_jni");
    }

    /** nativeCreate 返回的句柄（C++ imgcore::IScanner*）；0 表示尚未创建/已释放。 */
    private long handle;

    /** 创建 OpenCV 后端的 Scanner；失败抛 IllegalStateException。 */
    NativeScanner() {
        handle = nativeCreate();
        if (handle == 0) {
            throw new IllegalStateException("NativeScanner: nativeCreate failed");
        }
    }

    boolean isCreated() {
        return handle != 0;
    }

    /**
     * 初始化 Scanner（加载 ONNX 模型、设置降采样比例）。
     *
     * @param modelPath       ONNX 模型文件绝对路径；模型不可用时 core 会退回 Canny 检测路径
     * @param downsampleRatio 检测降采样比例，通常 0.25；非法值由 native 侧回退为 0.25
     * @return 是否初始化成功
     */
    boolean init(String modelPath, float downsampleRatio) {
        if (handle == 0) {
            return false;
        }
        return nativeInit(handle, modelPath == null ? "" : modelPath, downsampleRatio);
    }

    /** 使用默认降采样比例 0.25 初始化。 */
    boolean init(String modelPath) {
        return init(modelPath, 0.25f);
    }

    /**
     * 对一张 ARGB_8888 图做四角检测。
     *
     * @param argb   width*height 个 ARGB 像素（Bitmap.getPixels 得到的数组）
     * @param width  图宽
     * @param height 图高
     * @return 长度 9 的 float[]：TL/TR/BR/BL 的 x,y（0..7）+ confidence（8）；
     *         未检测到有效四边形或输入无效时返回 null
     */
    float[] detect(int[] argb, int width, int height) {
        if (handle == 0) {
            return null;
        }
        return nativeDetect(handle, argb, width, height);
    }

    /**
     * 按四角做透视矫正。
     *
     * @param argb   源图 ARGB_8888 像素
     * @param width  源图宽
     * @param height 源图高
     * @param quad   四角 TL/TR/BR/BL 的 x,y（长度至少 8；可直接传 detect() 的返回值）
     * @param outSize 输出参数，长度至少 2；成功后写入 outSize[0]=矫正图宽, outSize[1]=高
     * @return 矫正后的 ARGB_8888 像素（长度 outW*outH）；失败返回 null
     */
    int[] correct(int[] argb, int width, int height, float[] quad, int[] outSize) {
        if (handle == 0) {
            return null;
        }
        return nativeCorrect(handle, argb, width, height, quad, outSize);
    }

    /** postprocess() 的输出模式：原图 / 灰度 / 二值化，与 core 的 OutputMode 对应。 */
    static final int MODE_COLOR = 0;
    static final int MODE_GRAY = 1;
    static final int MODE_BINARIZE = 2;

    /**
     * 对矫正后的图做文档增强，固定顺序：去阴影（可选）→ 灰度 → 二值化。
     * 尺寸与输入相同。
     *
     * @param argb          矫正后的 ARGB_8888 像素
     * @param width         图宽
     * @param height        图高
     * @param shadowRemoval 是否先去阴影
     * @param mode          MODE_COLOR / MODE_GRAY / MODE_BINARIZE
     * @return 处理后的 ARGB_8888 像素（长度 width*height）；失败返回 null
     */
    int[] postprocess(int[] argb, int width, int height, boolean shadowRemoval, int mode) {
        if (handle == 0) {
            return null;
        }
        return nativePostprocess(handle, argb, width, height, shadowRemoval, mode);
    }

    /** 释放 native Scanner；可重复调用。 */
    @Override
    public void close() {
        final long h = handle;
        handle = 0;
        if (h != 0) {
            nativeRelease(h);
        }
    }

    /** 返回形如 "ImageCore/OpenCV + OpenCV 4.14.0"，验证 C++ core 可用。 */
    static native String nativeCoreInfo();

    private static native long nativeCreate();

    private static native boolean nativeInit(long handle, String modelPath, float downsampleRatio);

    private static native float[] nativeDetect(long handle, int[] argb, int width, int height);

    private static native int[] nativeCorrect(long handle, int[] argb, int width, int height,
            float[] quad, int[] outSize);

    private static native int[] nativePostprocess(long handle, int[] argb, int width, int height,
            boolean shadowRemoval, int mode);

    private static native void nativeRelease(long handle);
}
