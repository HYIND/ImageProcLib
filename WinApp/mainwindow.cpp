#include "mainwindow.h"
#include "capturedialog.h"
#include "videowidget.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#include <QAbstractItemView>
#include <QAction>
#include <QActionGroup>
#include <QCamera>
#include <QCameraDevice>
#include <QCameraFormat>
#include <QColor>
#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QDockWidget>
#include <QFont>
#include <QFontMetrics>
#include <QHeaderView>
#include <QMenu>
#include <QPainter>
#include <QPolygonF>
#include <QSize>
#include <QStatusBar>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QThread>
#include <QTimer>
#include <QToolBar>
#include <QToolButton>
#include <QVideoFrame>
#include <QVideoSink>

#include <QMediaCaptureSession>
#include <QMediaDevices>

namespace {

	qint64 steadyNowMs() {
		using namespace std::chrono;
		return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
	}

	imgcore::ImageBuffer toImageBuffer(const QImage& image) {
		const QImage rgb = image.convertToFormat(QImage::Format_RGB888);
		imgcore::ImageBuffer buf(rgb.width(), rgb.height(), imgcore::PixelFormat::RGB8);
		if (buf.empty()) return buf;

		const size_t rowBytes = static_cast<size_t>(rgb.width()) * 3;
		for (int y = 0; y < rgb.height(); ++y) {
			std::memcpy(buf.row(y), rgb.constScanLine(y), rowBytes);
		}
		return buf;
	}

	// Gray8 ImageBuffer → QImage（Format_Grayscale8），用于 Edge View 预览。
	QImage grayToQImage(const imgcore::ImageBuffer& buf) {
		if (buf.empty() || buf.format() != imgcore::PixelFormat::Gray8) return {};
		QImage image(buf.width(), buf.height(), QImage::Format_Grayscale8);
		if (image.isNull()) return {};
		for (int y = 0; y < buf.height(); ++y) {
			std::memcpy(image.scanLine(y), buf.row(y), static_cast<size_t>(buf.width()));
		}
		return image;
	}

	// RGB8 ImageBuffer → QImage（Format_RGB888），用于连通块 / 凸包 Debug View。
	QImage rgbToQImage(const imgcore::ImageBuffer& buf) {
		if (buf.empty() || buf.format() != imgcore::PixelFormat::RGB8) return {};
		QImage image(buf.width(), buf.height(), QImage::Format_RGB888);
		if (image.isNull()) return {};
		const size_t rowBytes = static_cast<size_t>(buf.width()) * 3;
		for (int y = 0; y < buf.height(); ++y) {
			std::memcpy(image.scanLine(y), buf.row(y), rowBytes);
		}
		return image;
	}

	// 把小尺寸调试图放大回全分辨率帧，便于和 VideoWidget 的坐标换算保持一致。
	QImage toFullSize(const QImage& small, const QSize& targetSize) {
		if (small.isNull() || targetSize.isEmpty()) return {};
		return small.scaled(targetSize, Qt::IgnoreAspectRatio, Qt::FastTransformation);
	}

	// Quad View：在原始帧上叠加所有通过校验的候选四边形，并标出序号和 confidence。
	// candidates 已按综合评分降序，0 号为当前最优；坐标为全分辨率像素坐标。
	void drawQuadCandidates(QImage& image, const std::vector<imgcore::Quad>& candidates) {
		if (image.isNull()) return;

		QPainter p(&image);
		p.setRenderHint(QPainter::Antialiasing, true);

		QFont font = p.font();
		font.setPixelSize(18);
		font.setBold(true);
		p.setFont(font);
		const QFontMetrics fm(font);

		const auto drawTag = [&](const QRect& box, const QColor& color, const QString& text) {
			p.fillRect(box, QColor(0, 0, 0, 180));
			p.setPen(color);
			p.drawText(box, Qt::AlignCenter, text);
			};

		// 左上角显示候选总数
		{
			const QString summary = QStringLiteral("Candidates: %1").arg(candidates.size());
			const QRect tr = fm.boundingRect(summary).adjusted(-6, -3, 6, 3);
			drawTag(QRect(12, 12, tr.width(), tr.height()), QColor(255, 255, 255), summary);
		}

		for (size_t i = 0; i < candidates.size(); ++i) {
			const imgcore::Quad& q = candidates[i];
			if (!q.valid) continue;

			QPolygonF poly;
			for (int k = 0; k < 4; ++k) {
				poly << QPointF(q.x[static_cast<size_t>(k)], q.y[static_cast<size_t>(k)]);
			}

			const QColor color = i == 0
				? QColor(0, 230, 0)
				: QColor::fromHsv(static_cast<int>((i * 67 + 30) % 360), 230, 255);

			p.setPen(QPen(color, i == 0 ? 3 : 2));
			p.setBrush(Qt::NoBrush);
			p.drawPolygon(poly);

			p.setBrush(color);
			for (int k = 0; k < 4; ++k) {
				p.drawEllipse(poly.at(k), i == 0 ? 4.0 : 3.0, i == 0 ? 4.0 : 3.0);
			}

			// 标签放在四边形质心附近：序号 + 综合评分 + 置信度 + 面积（两行，避免过宽）
			double cx = 0.0, cy = 0.0;
			for (int k = 0; k < 4; ++k) {
				cx += q.x[static_cast<size_t>(k)];
				cy += q.y[static_cast<size_t>(k)];
			}
			cx /= 4.0;
			cy /= 4.0;

			const QString line1 = QStringLiteral("#%1 score=%2 conf=%3")
				.arg(i)
				.arg(static_cast<double>(q.score), 0, 'f', 2)
				.arg(static_cast<double>(q.confidence), 0, 'f', 2);
			const QString line2 = QStringLiteral("quad=%1 hull=%2")
				.arg(static_cast<double>(q.quadArea), 0, 'f', 0)
				.arg(static_cast<double>(q.hullArea), 0, 'f', 0);
			const QRect r1 = fm.boundingRect(line1);
			const QRect r2 = fm.boundingRect(line2);
			const int bw = std::max(r1.width(), r2.width()) + 12;
			const int bh = r1.height() + r2.height() + 6;
			const QRect box(static_cast<int>(cx) - bw / 2,
				static_cast<int>(cy) - bh / 2,
				bw, bh);
			p.fillRect(box, QColor(0, 0, 0, 180));
			p.setPen(color);
			p.drawText(QRect(box.left() + 6, box.top() + 3, bw - 12, r1.height()),
				Qt::AlignCenter, line1);
			p.drawText(QRect(box.left() + 6, box.top() + 3 + r1.height(), bw - 12, r2.height()),
				Qt::AlignCenter, line2);
		}

		p.end();
	}

}  // namespace

MainWindow::MainWindow(QWidget* parent) : QMainWindow(parent) {
	setWindowTitle(tr("ScanLab"));
	resize(1280, 800);

	video_ = new VideoWidget(this);
	setCentralWidget(video_);

	video_->setQuadEditedCallback([this](const imgcore::Quad& q) {
		quad_ = q;
		manualQuad_ = true;
		});

	timingTable_ = new QTableWidget(0, 2, this);
	timingTable_->setHorizontalHeaderLabels({ tr("Node"), tr("ms") });
	timingTable_->horizontalHeader()->setStretchLastSection(true);
	timingTable_->verticalHeader()->hide();
	timingTable_->setEditTriggers(QAbstractItemView::NoEditTriggers);

	auto* dock = new QDockWidget(tr("Timings"), this);
	dock->setWidget(timingTable_);
	addDockWidget(Qt::RightDockWidgetArea, dock);

	auto* toolbar = addToolBar(tr("Main"));

	captureAction_ = new QAction(tr("Capture"), this);
	captureAction_->setToolTip(tr("Capture the next frame, correct perspective by the current quad and preview before saving"));
	connect(captureAction_, &QAction::triggered, this, &MainWindow::requestCapture);
	toolbar->addAction(captureAction_);

	auto* autoDetectAction = new QAction(tr("Auto Detect"), this);
	autoDetectAction->setToolTip(tr("Discard manual corner edits and resume automatic quad detection"));
	connect(autoDetectAction, &QAction::triggered, this, [this]() {
		if (freezeAction_ && freezeAction_->isChecked()) freezeAction_->setChecked(false);
		manualQuad_ = false;
		quad_ = imgcore::Quad{};
		video_->setQuad(quad_);
		statusBar()->showMessage(tr("Manual quad cleared, automatic detection resumed"));
		});
	toolbar->addAction(autoDetectAction);

	freezeAction_ = new QAction(tr("Freeze"), this);
	freezeAction_->setCheckable(true);
	freezeAction_->setToolTip(tr("Freeze the current frame and quad data so corners can be adjusted"));
	connect(freezeAction_, &QAction::toggled, this, &MainWindow::setFrozen);
	toolbar->addAction(freezeAction_);

	toolbar->addSeparator();

	// Debug View 下拉：Camera / Edge / Components / Hull 互斥，仅选一个显示
	debugButton_ = new QToolButton(this);
	debugButton_->setText(tr("Debug: Camera"));
	debugButton_->setPopupMode(QToolButton::InstantPopup);
	debugButton_->setToolButtonStyle(Qt::ToolButtonTextOnly);

	auto* debugMenu = new QMenu(debugButton_);

	viewGroup_ = new QActionGroup(this);
	viewGroup_->setExclusive(true);

	cameraViewAction_ = debugMenu->addAction(tr("Camera"));
	cameraViewAction_->setCheckable(true);
	cameraViewAction_->setChecked(true);
	cameraViewAction_->setToolTip(tr("Show the original camera image"));
	viewGroup_->addAction(cameraViewAction_);

	edgeViewAction_ = debugMenu->addAction(tr("Edge View"));
	edgeViewAction_->setCheckable(true);
	edgeViewAction_->setToolTip(tr("Show Canny edges instead of camera image"));
	viewGroup_->addAction(edgeViewAction_);

	componentsViewAction_ = debugMenu->addAction(tr("Components View"));
	componentsViewAction_->setCheckable(true);
	componentsViewAction_->setToolTip(tr("Show connected components (one color per component)"));
	viewGroup_->addAction(componentsViewAction_);

	hullViewAction_ = debugMenu->addAction(tr("Hull View"));
	hullViewAction_->setCheckable(true);
	hullViewAction_->setToolTip(tr("Show filtered candidate convex hulls over the edge map"));
	viewGroup_->addAction(hullViewAction_);

	quadViewAction_ = debugMenu->addAction(tr("Quad View"));
	quadViewAction_->setCheckable(true);
	quadViewAction_->setToolTip(tr("Show all validated candidate quads with their confidence"));
	viewGroup_->addAction(quadViewAction_);

	debugButton_->setMenu(debugMenu);
	toolbar->addWidget(debugButton_);

	// Scanner 后端切换下拉：Legacy（原手写实现）/ OpenCV（Scanner_CV）
	scannerButton_ = new QToolButton(this);
	scannerButton_->setPopupMode(QToolButton::InstantPopup);
	scannerButton_->setToolButtonStyle(Qt::ToolButtonTextOnly);

	auto* scannerMenu = new QMenu(scannerButton_);
	auto* backendGroup = new QActionGroup(this);
	backendGroup->setExclusive(true);

	legacyScannerAction_ = scannerMenu->addAction(tr("Legacy"));
	legacyScannerAction_->setCheckable(true);
	legacyScannerAction_->setToolTip(tr("Use the original hand-written Scanner (ImageGraph + Eigen)"));
	backendGroup->addAction(legacyScannerAction_);

	cvScannerAction_ = scannerMenu->addAction(tr("OpenCV"));
	cvScannerAction_->setCheckable(true);
	cvScannerAction_->setToolTip(tr("Use Scanner_CV (OpenCV implementation, work in progress)"));
	backendGroup->addAction(cvScannerAction_);

	connect(legacyScannerAction_, &QAction::triggered, this,
		[this]() { switchScannerBackend(imgcore::ScannerBackend::Legacy); });
	connect(cvScannerAction_, &QAction::triggered, this,
		[this]() { switchScannerBackend(imgcore::ScannerBackend::OpenCV); });

	scannerButton_->setMenu(scannerMenu);
	toolbar->addWidget(scannerButton_);

	connect(viewGroup_, &QActionGroup::triggered, this, [this](QAction* action) {
		QString name = action->text();
		const QString suffix = tr(" View");
		if (name.endsWith(suffix)) name.chop(suffix.size());
		debugButton_->setText(tr("Debug: %1").arg(name));
		// 切换调试视图时自动退出冻结，恢复实时画面
		if (freezeAction_ && freezeAction_->isChecked()) freezeAction_->setChecked(false);
		refreshDisplay();
		});

	// 检测线程：GUI 线程只负责取帧 / 预览 / 交互，detect 在独立线程里按最小间隔异步执行
	detectThread_ = new QThread(this);
	detectWorker_ = new scanapp::DetectWorker();
	detectWorker_->moveToThread(detectThread_);
	connect(detectThread_, &QThread::started, detectWorker_, &scanapp::DetectWorker::start);
	connect(detectThread_, &QThread::finished, detectWorker_, &QObject::deleteLater);
	connect(detectWorker_, &scanapp::DetectWorker::resultReady, this, &MainWindow::onDetectResult);
	detectThread_->start();

	// 后端默认由环境变量 IMGCORE_SCANNER 决定（未设置时为 Legacy），运行中也可用工具栏切换
	switchScannerBackend(imgcore::scannerBackendFromEnv());

	// 摄像头状态看门狗：断开或启动失败时自动重连
	cameraTimer_ = new QTimer(this);
	cameraTimer_->setInterval(1000);
	connect(cameraTimer_, &QTimer::timeout, this, &MainWindow::pollCamera);
	cameraTimer_->start();

	// 设备插拔时立刻响应：拔掉时进入等待，重新插入后马上尝试打开
	auto* mediaDevices = new QMediaDevices(this);
	connect(mediaDevices, &QMediaDevices::videoInputsChanged, this, [this]() {
		const QList<QCameraDevice> cameras = QMediaDevices::videoInputs();
		if (camera_ && cameras.isEmpty()) {
			handleCameraLost(tr("Camera disconnected, waiting for camera..."));
		}
		else if (!camera_ && !cameras.isEmpty()) {
			startCamera();
		}
		});

	startCamera();
}

MainWindow::~MainWindow() {
	if (camera_) camera_->stop();
	if (detectWorker_) {
		// 等工作线程退出在途 detect 并停住后再销毁 scanner / 线程
		detectWorker_->suspendAndWait();
		detectWorker_->discardPending();
	}
	if (detectThread_) {
		detectThread_->quit();
		detectThread_->wait(3000);
	}
}

void MainWindow::startCamera() {
	stopCamera();

	const QList<QCameraDevice> cameras = QMediaDevices::videoInputs();
	if (cameras.isEmpty()) {
		if (!waitingForCamera_)
			statusBar()->showMessage(tr("No camera device found, waiting for camera..."));
		waitingForCamera_ = true;
		return;
	}

	const QCameraDevice device = cameras.first();

	camera_ = new QCamera(device, this);
	session_ = new QMediaCaptureSession(this);
	sink_ = new QVideoSink(this);
	session_->setCamera(camera_);
	session_->setVideoSink(sink_);

	// 显式请求 1920x1080、1280x720；设备不支持就沿用默认格式

	auto sizes = { QSize(1920, 1080) ,QSize(1280, 720) };
	bool findsize = false;
	for (auto& size : sizes) {
		for (const QCameraFormat& format : device.videoFormats()) {
			if (format.resolution() == size) {
				camera_->setCameraFormat(format);
				findsize = true;
				break;
			}
		}
		if (findsize) break;
	}

	connect(sink_, &QVideoSink::videoFrameChanged,
		this, &MainWindow::onVideoFrame, Qt::DirectConnection);

	// 断线 / 设备被占用等错误：清理当前会话并等待重连
	QCamera* cam = camera_;
	connect(camera_, &QCamera::errorOccurred, this,
		[this, cam](QCamera::Error error, const QString& message) {
			if (cam != camera_ || error == QCamera::NoError) return;
			handleCameraLost(tr("Camera error: %1. Waiting for camera...").arg(message));
		});

	lastFrameMs_.store(steadyNowMs());
	waitingForCamera_ = false;
	camera_->start();
	statusBar()->showMessage(tr("Camera: %1").arg(device.description()));
}

void MainWindow::stopCamera() {
	// 先清空 camera_ 再关闭旧对象，避免 stop() 期间触发的 errorOccurred 被当作新的断线
	QCamera* cam = camera_;
	camera_ = nullptr;

	if (session_) {
		session_->setCamera(nullptr);
		session_->setVideoSink(nullptr);
	}
	if (cam) {
		cam->stop();
		cam->deleteLater();
	}
	if (sink_) {
		sink_->deleteLater();
		sink_ = nullptr;
	}
	if (session_) {
		session_->deleteLater();
		session_ = nullptr;
	}
	if (freezeAction_ && freezeAction_->isChecked()) freezeAction_->setChecked(false);
	frozen_ = false;
	frozenImage_ = QImage();
	frozenBuffer_ = imgcore::ImageBuffer{};
	lastFrameImage_ = QImage();
	lastDisplayImage_ = QImage();
	lastFrameBuffer_ = imgcore::ImageBuffer{};

	// 清掉旧四边形与画面：下一次检测或重连后重新生成，避免残留旧坐标
	quad_ = imgcore::Quad{};
	manualQuad_ = false;
	++detectEpoch_;  // 让断开前在途的检测结果失效
	if (detectWorker_) detectWorker_->discardPending();
	latestResult_.reset();
	if (video_) {
		video_->setImage(QImage());  // 显示 "Waiting for camera..."
		video_->setQuad(quad_);
	}
}

void MainWindow::pollCamera() {
	if (!camera_) {
		// 等待期间每秒检查一次，设备出现就重连（正常路径也会由 videoInputsChanged 触发）
		if (!QMediaDevices::videoInputs().isEmpty()) {
			startCamera();
		}
		return;
	}

	// 已打开设备但长时间收不到新帧：设备已断开或启动失败，清理后等待重连
	const qint64 now = steadyNowMs();
	if (now - lastFrameMs_.load() > 5000) {
		handleCameraLost(tr("Camera disconnected, waiting for camera..."));
	}
}

void MainWindow::handleCameraLost(const QString& message) {
	stopCamera();
	waitingForCamera_ = true;
	statusBar()->showMessage(message);
}

void MainWindow::requestCapture() {
	if (frozen_) {
		if (frozenBuffer_.empty()) {
			statusBar()->showMessage(tr("No frozen frame to capture"));
			return;
		}
		handleCapture(frozenBuffer_);
		return;
	}

	if (lastFrameBuffer_.empty()) {
		statusBar()->showMessage(tr("No live frame to capture yet"));
		return;
	}

	// 抓拍预览期间暂停后台检测并等在途 detect 结束，保证 correct()/postprocess()
	// 不会和检测线程同时访问 scanner_；弹窗关闭后恢复检测。
	suspendDetection();
	const imgcore::ImageBuffer frame = lastFrameBuffer_;

	if (!manualQuad_) {
		// 后台检测结果可能来自更早的一帧，这里对抓拍帧补一次同步 detect 让四边形对齐
		if (scanner_) {
			scanner_->setDebugViews(false);
			const imgcore::Quad detected = scanner_->detect(frame);
			if (detected.valid) {
				quad_ = detected;
				if (video_) video_->setQuad(quad_);
			}
		}
	}

	handleCapture(frame);
	resumeDetection();
}

void MainWindow::setFrozen(bool frozen) {
	if (frozen == frozen_) return;

	if (frozen) {
		if (lastFrameImage_.isNull() || lastFrameBuffer_.empty()) {
			freezeAction_->setChecked(false);  // 触发 toggled(false)，frozen_ 仍为 false，安全
			statusBar()->showMessage(tr("No live frame to freeze yet"));
			return;
		}
		// 冻结期间暂停检测：画面与四边形都保持冻结瞬间的状态
		suspendDetection();
		frozen_ = true;
		// 冻结当前实际显示的画面（可能是 Debug View），避免先闪回原始 camera 画面
		frozenImage_ = lastDisplayImage_.isNull() ? lastFrameImage_ : lastDisplayImage_;
		frozenBuffer_ = lastFrameBuffer_;
		video_->setImage(frozenImage_);
		video_->setQuad(quad_);
		statusBar()->showMessage(tr("Frozen: adjust the quad corners, then Capture"));
	}
	else {
		frozen_ = false;
		frozenImage_ = QImage();
		frozenBuffer_ = imgcore::ImageBuffer{};
		video_->setQuad(quad_);
		resumeDetection();
		refreshDisplay();
		statusBar()->showMessage(tr("Live"));
	}
}

void MainWindow::handleCapture(const imgcore::ImageBuffer& frame) {
	if (frame.empty()) return;

	imgcore::ImageBuffer out;
	bool corrected = false;

	if (!quad_.valid)
	{
		out = frame.clone();
	}
	else
	{
		out = scanner_->correct(frame, quad_, imgcore::Options{});
		if (out.empty()) {
			statusBar()->showMessage(tr("Capture failed: perspective correction failed"));
			return;
		}
		corrected = true;
	}
	if (out.empty()) {
		statusBar()->showMessage(tr("Capture failed: out of memory"));
		return;
	}

	// 弹出预览窗口：显示矫正图，用户可选择文档增强、保存（不关闭窗口）或取消
	CaptureDialog dlg(out, *scanner_, this);
	dlg.exec();

	const QString savedPath = dlg.lastSavedPath();
	if (savedPath.isEmpty()) {
		statusBar()->showMessage(tr("Capture cancelled"));
	} else {
		statusBar()->showMessage(corrected
			? tr("Captured corrected -> %1").arg(QDir::toNativeSeparators(savedPath))
			: tr("Captured full frame -> %1").arg(QDir::toNativeSeparators(savedPath)));
	}
}

void MainWindow::onVideoFrame(const QVideoFrame& frame) {
	if (!frame.isValid()) return;
	lastFrameMs_.store(steadyNowMs());         // 收到有效帧即认为相机在线（冻结期间也算）
	if (frozen_) return;                       // 冻结期间忽略实时帧

	QImage image = frame.toImage();
	if (image.isNull()) return;

	lastFrameImage_ = image;
	lastFrameBuffer_ = toImageBuffer(image);

	// 预览与检测解耦：每帧立刻刷新预览，同时把最新帧投递给检测线程
	// （检测线程只保留最新一帧，按最小间隔取走，中间帧自然被覆盖丢弃）。
	if (detectWorker_) {
		detectWorker_->submitFrame(lastFrameBuffer_, anyDebugViewSelected(), detectEpoch_);
	}

	if (cameraViewAction_->isChecked()) {
		// Camera 视图：实时显示当前帧 + 最近一次检测到的四边形
		applyDisplayImage(lastFrameImage_);
	}
	else if (lastDisplayImage_.isNull()) {
		refreshDisplay();  // 还没有任何画面时的首帧占位
	}
	else {
		video_->setQuad(quad_);  // Debug 视图画面由检测结果驱动，这里只更新角点叠加
	}
}

void MainWindow::onDetectResult(const scanapp::DetectResultPtr& result) {
	if (!result || result->epoch != detectEpoch_ || frozen_) return;

	latestResult_ = result;
	if (!manualQuad_ && result->quad.valid) {
		quad_ = result->quad;
	}

	if (cameraViewAction_->isChecked()) {
		video_->setQuad(quad_);  // 当前帧已在显示，只更新叠加的四边形
	}
	else {
		refreshDisplay();        // Edge / Components / Hull / Quad 视图由检测结果刷新
	}
	updateTimingPanel(result->timings);
}

void MainWindow::suspendDetection() {
	++suspendCount_;
	++detectEpoch_;  // 让在途 / 已排队的结果失效，避免恢复后套用旧帧四边形
	if (detectWorker_) {
		detectWorker_->discardPending();
		detectWorker_->suspendAndWait();
	}
}

void MainWindow::resumeDetection() {
	if (suspendCount_ <= 0) return;
	if (detectWorker_) detectWorker_->resume();  // worker 内部同样按计数恢复
	--suspendCount_;
}

bool MainWindow::anyDebugViewSelected() const {
	return cameraViewAction_ && !cameraViewAction_->isChecked();
}

void MainWindow::refreshDisplay() {
	if (frozen_ || lastFrameImage_.isNull()) return;

	if (cameraViewAction_->isChecked() || !latestResult_ || !latestResult_->debugViews) {
		applyDisplayImage(lastFrameImage_);
		return;
	}

	QImage display;
	if (quadViewAction_->isChecked()) {
		// Quad View：当前画面 + 所有候选四边形及评分
		display = lastFrameImage_.convertToFormat(QImage::Format_RGB888);
		drawQuadCandidates(display, latestResult_->candidates);
	}
	else {
		// 显示优先级：Hull View > Components View > Edge View
		const imgcore::ImageBuffer* view = nullptr;
		if (hullViewAction_->isChecked()) view = &latestResult_->hulls;
		else if (componentsViewAction_->isChecked()) view = &latestResult_->components;
		else view = &latestResult_->edges;

		if (view && !view->empty()) {
			const QImage viewImage = view->format() == imgcore::PixelFormat::RGB8
				? rgbToQImage(*view)
				: grayToQImage(*view);
			if (!viewImage.isNull()) {
				display = toFullSize(viewImage, lastFrameImage_.size());
			}
		}
	}
	applyDisplayImage(display.isNull() ? lastFrameImage_ : display);
}

void MainWindow::applyDisplayImage(const QImage& image) {
	if (image.isNull() || !video_) return;
	lastDisplayImage_ = image;
	video_->setImage(image);
	video_->setQuad(quad_);
}

void MainWindow::switchScannerBackend(imgcore::ScannerBackend backend) {
	// 等后台 detect 退出后再替换 / 初始化 scanner，避免两个线程同时访问 scanner_
	suspendDetection();

	scanner_ = imgcore::createScanner(backend);
	activeBackend_ = backend;

	const bool debugViews = anyDebugViewSelected();
	scanner_->setDebugViews(debugViews);
	const QString modelPath = QCoreApplication::applicationDirPath() + QStringLiteral("/model/doc_unet.onnx");
	scanner_->init(0.25f, modelPath.toStdString());
	if (detectWorker_) detectWorker_->setScanner(scanner_.get());

	if (legacyScannerAction_) legacyScannerAction_->setChecked(backend == imgcore::ScannerBackend::Legacy);
	if (cvScannerAction_) cvScannerAction_->setChecked(backend == imgcore::ScannerBackend::OpenCV);
	if (scannerButton_) {
		scannerButton_->setText(tr("Scanner: %1").arg(QString::fromLatin1(imgcore::scannerBackendName(backend))));
	}
	if (timingTable_) timingTable_->setRowCount(0);
	latestResult_.reset();

	// 非手动编辑模式下清掉旧实现留下的四边形，等下一帧重新检测
	if (!manualQuad_) {
		quad_ = imgcore::Quad{};
		if (video_) video_->setQuad(quad_);
	}
	resumeDetection();
	if (statusBar()) {
		statusBar()->showMessage(tr("Scanner backend: %1").arg(QString::fromLatin1(imgcore::scannerBackendName(backend))), 3000);
	}
}

void MainWindow::updateTimingPanel(const imgcore::TimingReport& report) {
	const int rows = static_cast<int>(report.nodes.size());
	timingTable_->setRowCount(rows + 1);

	for (int i = 0; i < rows; ++i) {
		timingTable_->setItem(i, 0,
			new QTableWidgetItem(QString::fromStdString(report.nodes[static_cast<size_t>(i)].name)));
		timingTable_->setItem(i, 1,
			new QTableWidgetItem(QString::number(report.nodes[static_cast<size_t>(i)].ms, 'f', 2)));
	}

	timingTable_->setItem(rows, 0, new QTableWidgetItem(tr("Total")));
	timingTable_->setItem(rows, 1, new QTableWidgetItem(QString::number(report.totalMs, 'f', 2)));
}
