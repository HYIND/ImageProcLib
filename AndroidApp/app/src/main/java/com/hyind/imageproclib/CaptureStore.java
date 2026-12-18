package com.hyind.imageproclib;

import android.graphics.Bitmap;

/**
 * 进程内暂存抓拍帧与四边形，避免通过 Intent 传递大图触发 TransactionTooLargeException。
 */
final class CaptureStore {

    private static Bitmap bitmap;
    private static float[] quad;

    private CaptureStore() {
    }

    static synchronized void set(Bitmap captured, float[] quadPoints) {
        bitmap = captured;
        quad = (quadPoints == null) ? null : quadPoints.clone();
    }

    static synchronized Bitmap bitmap() {
        return bitmap;
    }

    static synchronized float[] quad() {
        return (quad == null) ? null : quad.clone();
    }

    static synchronized void clear() {
        bitmap = null;
        quad = null;
    }
}
