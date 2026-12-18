package com.hyind.imageproclib;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.Rect;
import android.graphics.RectF;
import android.os.Build;
import android.util.AttributeSet;
import android.view.MotionEvent;
import android.view.View;

import androidx.annotation.Nullable;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * 显示抓拍画面和可拖动的四边形。
 * 四角顺序固定为 TL / TR / BR / BL，坐标是图像像素坐标。
 */
public class QuadView extends View {

    public interface OnQuadChangedListener {
        void onQuadChanged(float[] quad);
    }

    private Bitmap bitmap;
    private final float[] quad = new float[8];
    private boolean editable = true;
    private int activeCorner = -1;

    private float scale = 1f;
    private float offsetX = 0f;
    private float offsetY = 0f;

    private final Paint bitmapPaint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
    private final Paint linePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint fillPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint handlePaint = new Paint(Paint.ANTI_ALIAS_FLAG);

    /** 角点触摸命中半径（dp），同时用于系统返回手势的排除区。 */
    private static final float HANDLE_TOUCH_DP = 32f;

    private OnQuadChangedListener listener;

    public QuadView(Context context) {
        this(context, null);
    }

    public QuadView(Context context, @Nullable AttributeSet attrs) {
        super(context, attrs);
        linePaint.setStyle(Paint.Style.STROKE);
        linePaint.setStrokeWidth(dp(3f));
        linePaint.setColor(Color.rgb(255, 193, 7));
        fillPaint.setStyle(Paint.Style.FILL);
        fillPaint.setColor(Color.argb(56, 255, 193, 7));
        handlePaint.setStyle(Paint.Style.FILL);
        handlePaint.setColor(Color.WHITE);
    }

    private float dp(float value) {
        return value * getResources().getDisplayMetrics().density;
    }

    public void setOnQuadChangedListener(OnQuadChangedListener l) {
        listener = l;
    }

    public void setImage(Bitmap bmp, float[] quadPoints) {
        bitmap = bmp;
        if (quadPoints != null && quadPoints.length >= 8) {
            System.arraycopy(quadPoints, 0, quad, 0, 8);
        }
        activeCorner = -1;
        updateGestureExclusion();
        invalidate();
    }

    public void setEditable(boolean value) {
        editable = value;
        activeCorner = -1;
        updateGestureExclusion();
    }

    public float[] getQuad() {
        return quad.clone();
    }

    private void updateTransform() {
        if (bitmap == null || getWidth() == 0 || getHeight() == 0) {
            return;
        }
        scale = Math.min((float) getWidth() / bitmap.getWidth(),
                (float) getHeight() / bitmap.getHeight());
        offsetX = (getWidth() - bitmap.getWidth() * scale) * 0.5f;
        offsetY = (getHeight() - bitmap.getHeight() * scale) * 0.5f;
    }

    @Override
    protected void onSizeChanged(int w, int h, int oldw, int oldh) {
        super.onSizeChanged(w, h, oldw, oldh);
        updateTransform();
        updateGestureExclusion();
    }

    @Override
    protected void onLayout(boolean changed, int left, int top, int right, int bottom) {
        super.onLayout(changed, left, top, right, bottom);
        updateGestureExclusion();
    }

    /**
     * 把四个角点周围声明为系统手势排除区（API 29+）：
     * 全面屏手势下从屏幕左右边缘向内滑是系统"返回"，角点贴近屏幕边缘时拖动会被系统抢走；
     * 排除区内的触摸会正常交给 QuadView，不再触发返回手势。
     */
    private void updateGestureExclusion() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) {
            return;
        }
        if (!editable || bitmap == null || getWidth() <= 0 || getHeight() <= 0) {
            setSystemGestureExclusionRects(Collections.emptyList());
            return;
        }
        updateTransform();
        final float half = dp(HANDLE_TOUCH_DP);
        final List<Rect> rects = new ArrayList<>(4);
        for (int i = 0; i < 4; i++) {
            final float cx = offsetX + quad[i * 2] * scale;
            final float cy = offsetY + quad[i * 2 + 1] * scale;
            final int l = Math.max(0, Math.round(cx - half));
            final int t = Math.max(0, Math.round(cy - half));
            final int r = Math.min(getWidth(), Math.round(cx + half));
            final int b = Math.min(getHeight(), Math.round(cy + half));
            if (r > l && b > t) {
                rects.add(new Rect(l, t, r, b));
            }
        }
        setSystemGestureExclusionRects(rects);
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        if (bitmap == null) {
            return;
        }
        updateTransform();

        final RectF dst = new RectF(offsetX, offsetY,
                offsetX + bitmap.getWidth() * scale,
                offsetY + bitmap.getHeight() * scale);
        canvas.drawBitmap(bitmap, null, dst, bitmapPaint);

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

        final float radius = dp(12f);
        for (int i = 0; i < 4; i++) {
            canvas.drawCircle(pts[i * 2], pts[i * 2 + 1], radius, handlePaint);
            canvas.drawCircle(pts[i * 2], pts[i * 2 + 1], radius, linePaint);
        }
    }

    @Override
    public boolean onTouchEvent(MotionEvent event) {
        if (!editable || bitmap == null) {
            return super.onTouchEvent(event);
        }
        updateTransform();

        final int action = event.getActionMasked();
        if (action == MotionEvent.ACTION_DOWN) {
            activeCorner = findNearestCorner(event.getX(), event.getY());
            if (activeCorner >= 0) {
                if (getParent() != null) {
                    getParent().requestDisallowInterceptTouchEvent(true);
                }
                return true;
            }
            return false;
        }

        if (action == MotionEvent.ACTION_MOVE) {
            if (activeCorner >= 0) {
                final float ix = clamp((event.getX() - offsetX) / scale,
                        0f, bitmap.getWidth() - 1f);
                final float iy = clamp((event.getY() - offsetY) / scale,
                        0f, bitmap.getHeight() - 1f);
                quad[activeCorner * 2] = ix;
                quad[activeCorner * 2 + 1] = iy;
                updateGestureExclusion();
                invalidate();
                return true;
            }
            return false;
        }

        if (action == MotionEvent.ACTION_UP || action == MotionEvent.ACTION_CANCEL) {
            if (activeCorner >= 0) {
                activeCorner = -1;
                sortCorners();
                updateGestureExclusion();
                invalidate();
                if (action == MotionEvent.ACTION_UP) {
                    performClick();
                }
                if (listener != null) {
                    listener.onQuadChanged(getQuad());
                }
                return true;
            }
            return false;
        }

        return super.onTouchEvent(event);
    }

    @Override
    public boolean performClick() {
        return super.performClick();
    }

    private int findNearestCorner(float x, float y) {
        final float limit = dp(HANDLE_TOUCH_DP);
        final float limitSq = limit * limit;
        int best = -1;
        float bestDist = limitSq;
        for (int i = 0; i < 4; i++) {
            final float vx = offsetX + quad[i * 2] * scale;
            final float vy = offsetY + quad[i * 2 + 1] * scale;
            final float dx = x - vx;
            final float dy = y - vy;
            final float dist = dx * dx + dy * dy;
            if (dist < bestDist) {
                bestDist = dist;
                best = i;
            }
        }
        return best;
    }

    private void sortCorners() {
        double cx = 0.0;
        double cy = 0.0;
        for (int i = 0; i < 4; i++) {
            cx += quad[i * 2];
            cy += quad[i * 2 + 1];
        }
        cx *= 0.25;
        cy *= 0.25;

        final int[] order = {0, 1, 2, 3};
        final double[] angle = new double[4];
        for (int i = 0; i < 4; i++) {
            angle[i] = Math.atan2(quad[i * 2 + 1] - cy, quad[i * 2] - cx);
        }
        for (int i = 1; i < 4; i++) {
            final int k = order[i];
            final double a = angle[k];
            int j = i - 1;
            while (j >= 0 && angle[order[j]] > a) {
                order[j + 1] = order[j];
                j--;
            }
            order[j + 1] = k;
        }

        int start = 0;
        double bestSum = Double.MAX_VALUE;
        for (int i = 0; i < 4; i++) {
            final int k = order[i];
            final double sum = quad[k * 2] + quad[k * 2 + 1];
            if (sum < bestSum) {
                bestSum = sum;
                start = i;
            }
        }

        final float[] sorted = new float[8];
        for (int i = 0; i < 4; i++) {
            final int k = order[(start + i) % 4];
            sorted[i * 2] = quad[k * 2];
            sorted[i * 2 + 1] = quad[k * 2 + 1];
        }
        System.arraycopy(sorted, 0, quad, 0, 8);
    }

    private static float clamp(float value, float min, float max) {
        return Math.max(min, Math.min(max, value));
    }
}
