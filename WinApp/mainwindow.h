#pragma once

#include <atomic>
#include <memory>

#include <QImage>
#include <QMainWindow>

#include "imgcore/IScanner.h"
#include "imgcore/Scanner.h"
#include "imgcore/ScannerFactory.h"

class VideoWidget;
class QAction;
class QActionGroup;
class QToolButton;
class QTableWidget;
class QCamera;
class QMediaCaptureSession;
class QVideoSink;
class QVideoFrame;
class QTimer;

class MainWindow : public QMainWindow {
	Q_OBJECT

public:
	explicit MainWindow(QWidget* parent = nullptr);
	~MainWindow() override;

private:
	void startCamera();
	void stopCamera();
	void pollCamera();
	void handleCameraLost(const QString& message);
	void requestCapture();
	void handleCapture(const imgcore::ImageBuffer& frame);
	void setFrozen(bool frozen);

	void onVideoFrame(const QVideoFrame& frame);
	void updateTimingPanel();
	void switchScannerBackend(imgcore::ScannerBackend backend);

	VideoWidget* video_ = nullptr;
	QTableWidget* timingTable_ = nullptr;
	QAction* captureAction_ = nullptr;
	QAction* freezeAction_ = nullptr;
	QAction* edgeViewAction_ = nullptr;
	QAction* componentsViewAction_ = nullptr;
	QAction* hullViewAction_ = nullptr;
	QAction* quadViewAction_ = nullptr;
	QAction* cameraViewAction_ = nullptr;
	QActionGroup* viewGroup_ = nullptr;
	QToolButton* debugButton_ = nullptr;
	QToolButton* scannerButton_ = nullptr;
	QAction* legacyScannerAction_ = nullptr;
	QAction* cvScannerAction_ = nullptr;

	QCamera* camera_ = nullptr;
	QMediaCaptureSession* session_ = nullptr;
	QVideoSink* sink_ = nullptr;
	QTimer* cameraTimer_ = nullptr;
	std::atomic<qint64> lastFrameMs_{ 0 };  // 最近一次收到有效帧的时间（steady_clock 毫秒）
	bool waitingForCamera_ = false;

	std::unique_ptr<imgcore::IScanner> scanner_;
	imgcore::ScannerBackend activeBackend_ = imgcore::ScannerBackend::OpenCV;
	imgcore::Quad quad_;
	bool manualQuad_ = false;

	bool frozen_ = false;
	QImage frozenImage_;               // 冻结时的画面
	imgcore::ImageBuffer frozenBuffer_;  // 冻结时的 RGB8 帧，供 Capture 使用
	QImage lastFrameImage_;            // 最近一帧实时画面
	QImage lastDisplayImage_;          // 最近一次实际显示的画面（可能是某个 Debug View）
	imgcore::ImageBuffer lastFrameBuffer_;  // 最近一帧实时 ImageBuffer

	std::atomic<bool> framePending_{ false };
	std::atomic<bool> captureRequested_{ false };
};
