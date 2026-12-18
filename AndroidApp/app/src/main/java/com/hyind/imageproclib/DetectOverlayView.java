package com.hyind.imageproclib;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.util.AttributeSet;
import android.view.View;

import androidx.annotation.Nullable;

/**
 * 相机页的实时检测叠加层：只画四边形，不画图（图像由 PreviewView 显示）。
 * 坐标映射与 PreviewView 的 fitCenter 一致：按 min 比例缩放并居中，完整显示整帧。
 * 四角顺序固定 TL / TR / BR / BL，坐标是分析帧（已旋转）的像素坐标。
 */
public class DetectOverlayView extends View {

    private final float[] quad = new float[8];
    private int imageWidth = 0;
    private int imageHeight = 0;

    private final Paint linePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint fillPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint handlePaint = new Paint(Paint.ANTI_ALIAS_FLAG);

    public DetectOverlayView(Context context) {
        this(context, null);
    }

    public DetectOverlayView(Context context, @Nullable AttributeSet attrs) {
        super(context, attrs);
        linePaint.setStyle(Paint.Style.STROKE);
        linePaint.setStrokeWidth(dp(3f));
        linePaint.setColor(Color.rgb(255, 193, 7));
        fillPaint.setStyle(Paint.Style.FILL);
        fillPaint.setColor(Color.argb(48, 255, 193, 7));
        handlePaint.setStyle(Paint.Style.FILL);
        handlePaint.setColor(Color.WHITE);
    }

    private float dp(float value) {
        return value * getResources().getDisplayMetrics().density;
    }

    /** 更新检测结果：quad 为 TL/TR/BR/BL 的 x,y（长度至少 8），imageW/imageH 为分析帧尺寸。 */
    public void setResult(float[] quadPoints, int imageW, int imageH) {
        if (quadPoints == null || quadPoints.length < 8 || imageW <= 0 || imageH <= 0) {
            clear();
            return;
        }
        System.arraycopy(quadPoints, 0, quad, 0, 8);
        imageWidth = imageW;
        imageHeight = imageH;
        invalidate();
    }

    public void clear() {
        imageWidth = 0;
        imageHeight = 0;
        invalidate();
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        if (imageWidth <= 0 || imageHeight <= 0 || getWidth() == 0 || getHeight() == 0) {
            return;
        }

        // fitCenter：取较小的缩放比完整显示整帧（与 PreviewView 的 fitCenter 对齐）
        final float scale = Math.min((float) getWidth() / imageWidth,
                (float) getHeight() / imageHeight);
        final float offsetX = (getWidth() - imageWidth * scale) * 0.5f;
        final float offsetY = (getHeight() - imageHeight * scale) * 0.5f;

        final float[] pts = new float[8];
        for (int i = 0; i < 4; i++) {
            pts[i * 2] = offsetX + quad[i * 2] * scale;
            pts[i * 2 + 1] = offsetY + quad[i * 2 + 1] * scale;
        }

        final Path path = new Path();
        path.moveTo(pts[0], pts[1]);
        for (int i = 1; i < 4; i++) {
            path.lineTo(pts[i * 2], pts[i * 2 + 1]);
        }
        path.close();

        canvas.drawPath(path, fillPaint);
        canvas.drawPath(path, linePaint);

        final float radius = dp(9f);
        for (int i = 0; i < 4; i++) {
            canvas.drawCircle(pts[i * 2], pts[i * 2 + 1], radius, handlePaint);
            canvas.drawCircle(pts[i * 2], pts[i * 2 + 1], radius, linePaint);
        }
    }
}
