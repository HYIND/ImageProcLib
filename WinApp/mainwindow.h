#pragma once

#include <atomic>
#include <memory>

#include <QImage>
#include <QMainWindow>

#include "detectworker.h"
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
class QThread;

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
	void onDetectResult(const scanapp::DetectResultPtr& result);
	void suspendDetection();
	void resumeDetection();
	bool anyDebugViewSelected() const;
	void refreshDisplay();
	void applyDisplayImage(const QImage& image);
	void updateTimingPanel(const imgcore::TimingReport& report);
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

	// 异步检测：detect 在独立线程的 DetectWorker 里跑，GUI 线程只投递最新帧并接收结果
	QThread* detectThread_ = nullptr;
	scanapp::DetectWorker* detectWorker_ = nullptr;
	quint64 detectEpoch_ = 0;               // 暂停/切后端时递增，丢弃旧 epoch 的在途结果
	int suspendCount_ = 0;                  // 嵌套暂停计数（冻结 / 抓拍弹窗 / 切后端）
	scanapp::DetectResultPtr latestResult_; // 最近一次有效检测结果（调试视图/候选四边形）

	bool frozen_ = false;
	QImage frozenImage_;               // 冻结时的画面
	imgcore::ImageBuffer frozenBuffer_;  // 冻结时的 RGB8 帧，供 Capture 使用
	QImage lastFrameImage_;            // 最近一帧实时画面
	QImage lastDisplayImage_;          // 最近一次实际显示的画面（可能是某个 Debug View）
	imgcore::ImageBuffer lastFrameBuffer_;  // 最近一帧实时 ImageBuffer
};
