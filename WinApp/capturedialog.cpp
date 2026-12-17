#include "capturedialog.h"

#include <cstring>

#include <QCheckBox>
#include <QCoreApplication>
#include <QDateTime>
#include <QDialogButtonBox>
#include <QDir>
#include <QHBoxLayout>
#include <QLabel>
#include <QPixmap>
#include <QPushButton>
#include <QResizeEvent>
#include <QSizePolicy>
#include <QStringList>
#include <QTimer>
#include <QVBoxLayout>
#include <QWidget>

namespace {

    QImage bufferToQImage(const imgcore::ImageBuffer& buf) {
        if (buf.empty()) return {};

        const int w = buf.width();
        const int h = buf.height();

        if (buf.format() == imgcore::PixelFormat::Gray8) {
            QImage image(w, h, QImage::Format_Grayscale8);
            if (image.isNull()) return {};
            for (int y = 0; y < h; ++y)
                std::memcpy(image.scanLine(y), buf.row(y), static_cast<size_t>(w));
            return image;
        }
        if (buf.format() == imgcore::PixelFormat::RGB8) {
            QImage image(w, h, QImage::Format_RGB888);
            if (image.isNull()) return {};
            const size_t rowBytes = static_cast<size_t>(w) * 3;
            for (int y = 0; y < h; ++y)
                std::memcpy(image.scanLine(y), buf.row(y), rowBytes);
            return image;
        }
        if (buf.format() == imgcore::PixelFormat::RGBA8) {
            QImage image(w, h, QImage::Format_RGBA8888);
            if (image.isNull()) return {};
            const size_t rowBytes = static_cast<size_t>(w) * 4;
            for (int y = 0; y < h; ++y)
                std::memcpy(image.scanLine(y), buf.row(y), rowBytes);
            return image;
        }
        return {};
    }

}  // namespace

CaptureDialog::CaptureDialog(const imgcore::ImageBuffer& corrected, imgcore::IScanner& scanner, QWidget* parent)
    : QDialog(parent), scanner_(scanner), original_(corrected) {
    setWindowTitle(tr("Capture Preview"));
    setModal(true);
    resize(1000, 760);

    auto* layout = new QVBoxLayout(this);

    imageLabel_ = new QLabel(this);
    imageLabel_->setAlignment(Qt::AlignCenter);
    imageLabel_->setMinimumSize(480, 360);
    imageLabel_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Ignored);
    imageLabel_->setStyleSheet(QStringLiteral("background-color: #1e1e1e;"));
    layout->addWidget(imageLabel_, 1);

    stateLabel_ = new QLabel(this);
    layout->addWidget(stateLabel_);

    auto* buttonRow = new QHBoxLayout();

    enhanceButton_ = new QPushButton(tr("Enhance..."), this);
    enhanceButton_->setToolTip(tr("Choose document enhancements: shadow removal, grayscale, binarize"));
    connect(enhanceButton_, &QPushButton::clicked, this, [this]() { openEnhanceDialog(); });
    buttonRow->addWidget(enhanceButton_);

    resetButton_ = new QPushButton(tr("Reset"), this);
    resetButton_->setToolTip(tr("Clear all enhancements and show the original corrected image"));
    connect(resetButton_, &QPushButton::clicked, this, [this]() { resetEnhance(); });
    buttonRow->addWidget(resetButton_);

    buttonRow->addStretch(1);

    saveButton_ = new QPushButton(tr("Save"), this);
    saveButton_->setDefault(true);
    saveButton_->setToolTip(tr("Save the current preview to a PNG file without closing this window"));
    connect(saveButton_, &QPushButton::clicked, this, [this]() { saveCurrent(); });
    buttonRow->addWidget(saveButton_);

    cancelButton_ = new QPushButton(tr("Cancel"), this);
    connect(cancelButton_, &QPushButton::clicked, this, [this]() { reject(); });
    buttonRow->addWidget(cancelButton_);

    layout->addLayout(buttonRow);

    updatePreview();
}

void CaptureDialog::resizeEvent(QResizeEvent* event) {
    QDialog::resizeEvent(event);
    // 布局更新后再按新尺寸缩放预览图
    QTimer::singleShot(0, this, [this]() { updatePixmap(); });
}

void CaptureDialog::openEnhanceDialog() {
    QDialog dlg(this);
    dlg.setWindowTitle(tr("Document Enhancement"));
    dlg.setModal(true);

    auto* layout = new QVBoxLayout(&dlg);

    auto* shadowBox = new QCheckBox(tr("Shadow removal"), &dlg);
    auto* grayBox = new QCheckBox(tr("Grayscale"), &dlg);
    auto* binBox = new QCheckBox(tr("Binarize"), &dlg);

    auto* hint = new QLabel(tr("Order: shadow removal -> grayscale -> binarize.\nNothing checked means no processing."), &dlg);
    hint->setWordWrap(true);
    layout->addWidget(hint);
    layout->addWidget(shadowBox);
    layout->addWidget(grayBox);
    layout->addWidget(binBox);

    // 用当前 options_ 初始化勾选状态
    shadowBox->setChecked(options_.shadowRemoval);
    if (options_.mode == imgcore::OutputMode::Binarize) {
        binBox->setChecked(true);
        grayBox->setChecked(true);   // 二值化内部先转灰度
        grayBox->setEnabled(false);
    } else {
        grayBox->setChecked(options_.mode == imgcore::OutputMode::Gray);
    }

    // 勾选二值化时自动勾上灰度并禁用（二值化必须经过灰度）；
    // 取消二值化时恢复灰度可勾选、并取消自动勾选。
    connect(binBox, &QCheckBox::toggled, &dlg, [grayBox](bool checked) {
        grayBox->setEnabled(!checked);
        grayBox->setChecked(checked);
    });

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dlg);
    connect(buttons, &QDialogButtonBox::accepted, &dlg, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, &dlg, &QDialog::reject);
    layout->addWidget(buttons);

    if (dlg.exec() != QDialog::Accepted) return;

    options_.shadowRemoval = shadowBox->isChecked();
    if (binBox->isChecked()) options_.mode = imgcore::OutputMode::Binarize;
    else if (grayBox->isChecked()) options_.mode = imgcore::OutputMode::Gray;
    else options_.mode = imgcore::OutputMode::Color;

    updatePreview();
}

void CaptureDialog::resetEnhance() {
    options_ = imgcore::Options{};
    updatePreview();
}

void CaptureDialog::updatePreview() {
    processed_ = scanner_.postprocess(original_, options_);
    if (processed_.empty()) processed_ = original_;

    previewImage_ = bufferToQImage(processed_);
    updatePixmap();

    QStringList parts;
    if (options_.shadowRemoval) parts << tr("Shadow removal");
    if (options_.mode == imgcore::OutputMode::Binarize) parts << tr("Binarize");
    else if (options_.mode == imgcore::OutputMode::Gray) parts << tr("Grayscale");

    stateLabel_->setText(parts.isEmpty()
        ? tr("Preview: original corrected image")
        : tr("Preview: %1").arg(parts.join(QStringLiteral(" + "))));
    resetButton_->setEnabled(!parts.isEmpty());
}

void CaptureDialog::updatePixmap() {
    if (previewImage_.isNull()) {
        imageLabel_->clear();
        return;
    }
    const QSize target = imageLabel_->size();
    if (target.isEmpty()) return;
    const QPixmap pm = QPixmap::fromImage(previewImage_)
        .scaled(target, Qt::KeepAspectRatio, Qt::SmoothTransformation);
    imageLabel_->setPixmap(pm);
}

void CaptureDialog::saveCurrent() {
    if (previewImage_.isNull()) {
        stateLabel_->setText(tr("Save failed: no image to save"));
        return;
    }

    const QString dir = QDir(QCoreApplication::applicationDirPath()).filePath(QStringLiteral("captures"));
    if (!QDir().mkpath(dir)) {
        stateLabel_->setText(tr("Save failed: cannot create captures directory"));
        return;
    }

    const QString fileName = QStringLiteral("capture_%1.png").arg(
        QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd_HHmmss_zzz")));
    const QString path = QDir(dir).filePath(fileName);

    if (!previewImage_.save(path)) {
        stateLabel_->setText(tr("Save failed: cannot save %1").arg(QDir::toNativeSeparators(path)));
        return;
    }

    lastSavedPath_ = path;
    stateLabel_->setText(tr("Saved %1x%2 -> %3")
        .arg(previewImage_.width())
        .arg(previewImage_.height())
        .arg(QDir::toNativeSeparators(path)));
}
