#pragma once

#include <QDialog>
#include <QImage>
#include <QString>

#include "imgcore/IScanner.h"

class QLabel;
class QPushButton;
class QResizeEvent;

// 抓拍预览对话框：显示矫正后的图像，提供“文档增强… / 重置 / 保存 / 取消”。
// 文档增强弹出三个复选框（阴影去除、灰度化、二值化），勾选后从原始矫正图
// 按固定顺序重新处理并刷新预览；一个都不勾则不处理。
class CaptureDialog : public QDialog {
    Q_OBJECT

public:
    CaptureDialog(const imgcore::ImageBuffer& corrected, imgcore::IScanner& scanner, QWidget* parent = nullptr);

    // 最近一次 Save 成功写出的文件路径（未保存过则为空）
    QString lastSavedPath() const { return lastSavedPath_; }

protected:
    void resizeEvent(QResizeEvent* event) override;

private:
    void openEnhanceDialog();
    void resetEnhance();
    void updatePreview();
    void updatePixmap();
    void saveCurrent();

    imgcore::IScanner& scanner_;
    imgcore::ImageBuffer original_;   // 矫正后的原图，始终保留，重置和处理都从它开始
    imgcore::Options options_;        // 当前勾选的增强选项
    imgcore::ImageBuffer processed_;  // 当前处理结果
    QImage previewImage_;
    QString lastSavedPath_;

    QLabel* imageLabel_ = nullptr;
    QLabel* stateLabel_ = nullptr;
    QPushButton* enhanceButton_ = nullptr;
    QPushButton* resetButton_ = nullptr;
    QPushButton* saveButton_ = nullptr;
    QPushButton* cancelButton_ = nullptr;
};
