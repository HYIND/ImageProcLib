#include "detectworker.h"

#include <chrono>
#include <utility>

#include <QTimer>

#include "imgcore/Scanner.h"

namespace scanapp {
	namespace {
		qint64 steadyNowMs() {
			using namespace std::chrono;
			return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
		}
	}

	DetectWorker::DetectWorker(QObject* parent) : QObject(parent) {
		// 跨线程排队信号需要注册参数类型（构造函数在 GUI 线程执行，早于 connect）
		qRegisterMetaType<scanapp::DetectResultPtr>("scanapp::DetectResultPtr");
	}

	DetectWorker::~DetectWorker() = default;

	void DetectWorker::start() {
		if (timer_) return;
		timer_ = new QTimer(this);
		timer_->setInterval(kPollIntervalMs);
		connect(timer_, &QTimer::timeout, this, &DetectWorker::tick);
		timer_->start();
	}

	void DetectWorker::stop() {
		if (timer_) timer_->stop();
	}

	void DetectWorker::setScanner(imgcore::IScanner* scanner) {
		std::lock_guard<std::mutex> gate(gateMutex_);
		scanner_ = scanner;
	}

	void DetectWorker::submitFrame(const imgcore::ImageBuffer& frame, bool debugViews, quint64 epoch) {
		if (frame.empty()) return;
		std::lock_guard<std::mutex> lock(pendingMutex_);
		pending_.buffer = frame;  // 浅拷贝：共享像素，覆盖旧帧时旧像素由引用计数保活
		pending_.debugViews = debugViews;
		pending_.epoch = epoch;
		pending_.seq = ++nextSeq_;
		hasPending_ = true;
	}

	void DetectWorker::discardPending() {
		std::lock_guard<std::mutex> lock(pendingMutex_);
		hasPending_ = false;
		pending_ = DetectRequest{};
	}

	void DetectWorker::suspendAndWait() {
		std::unique_lock<std::mutex> gate(gateMutex_);
		++suspendCount_;
		gateCv_.wait(gate, [this] { return !detecting_; });
	}

	void DetectWorker::resume() {
		{
			std::lock_guard<std::mutex> gate(gateMutex_);
			if (suspendCount_ > 0) --suspendCount_;
		}
		gateCv_.notify_all();
	}

	void DetectWorker::tick() {
		DetectRequest job;
		imgcore::IScanner* scanner = nullptr;

		// 同一时刻只跑一次 detect：按最小间隔从待检测槽里取最新一帧
		{
			std::lock_guard<std::mutex> lock(pendingMutex_);
			if (!hasPending_) 
				return;

			const qint64 now = steadyNowMs();
			if (lastDetectStartMs_ >= 0 && now - lastDetectStartMs_ < kMinIntervalMs) 
				return;

			std::unique_lock<std::mutex> gate(gateMutex_);
			if (suspendCount_ > 0 || detecting_ || !scanner_)
				return;  // 暂停或未设置 scanner：保留待检测帧

			detecting_ = true;
			lastDetectStartMs_ = now;
			scanner = scanner_;
			job = std::move(pending_);
			pending_ = DetectRequest{};
			hasPending_ = false;
		}

		auto result = std::make_shared<DetectResult>();
		result->epoch = job.epoch;
		result->seq = job.seq;
		result->debugViews = job.debugViews;

		scanner->setDebugViews(job.debugViews);
		result->quad = scanner->detect(job.buffer);
		if (job.debugViews) {
			if (const auto* edges = scanner->lastEdges()) result->edges = edges->clone();
			if (const auto* components = scanner->lastComponentsView()) result->components = components->clone();
			if (const auto* hulls = scanner->lastHullsView()) result->hulls = hulls->clone();
			result->candidates = scanner->lastQuadCandidates();
		}
		result->timings = scanner->lastTimings();

		{
			std::lock_guard<std::mutex> gate(gateMutex_);
			detecting_ = false;
		}
		gateCv_.notify_all();

		emit resultReady(DetectResultPtr(std::move(result)));
	}

}  // namespace scanapp
