#pragma once

#include <condition_variable>
#include <memory>
#include <mutex>
#include <vector>

#include <QMetaType>
#include <QObject>
#include <QtGlobal>

#include "imgcore/IScanner.h"

class QTimer;

namespace scanapp {

	// 投递给检测线程的一帧
	struct DetectRequest {
		imgcore::ImageBuffer buffer;
		bool debugViews = false;
		quint64 epoch = 0;
		quint64 seq = 0;
	};

	// 一次 detect 的结果快照
	struct DetectResult {
		quint64 epoch = 0;
		quint64 seq = 0;
		bool debugViews = false;
		imgcore::Quad quad;                     // 当前帧检测出的最优四边形（全分辨率坐标）
		std::vector<imgcore::Quad> candidates;  // 调试用：所有通过校验的候选四边形
		imgcore::ImageBuffer edges;             // 以下三项仅在 debugViews=true 时填充
		imgcore::ImageBuffer components;
		imgcore::ImageBuffer hulls;
		imgcore::TimingReport timings;
	};

	using DetectResultPtr = std::shared_ptr<const DetectResult>;

	// 检测线程 worker：活在工作线程里，只保留最新待检测帧，按最小间隔启动 detect。
	class DetectWorker : public QObject {
		Q_OBJECT

	public:
		explicit DetectWorker(QObject* parent = nullptr);
		~DetectWorker() override;

		void setScanner(imgcore::IScanner* scanner);
		void submitFrame(const imgcore::ImageBuffer& frame, bool debugViews, quint64 epoch);
		void discardPending();
		void suspendAndWait();
		void resume();

	public slots:
		void start();
		void stop();

	signals:
		void resultReady(const scanapp::DetectResultPtr& result);

	private slots:
		void tick();

	private:
		static constexpr qint64 kMinIntervalMs = 100;  // 两次 detect 启动的最小间隔
		static constexpr int kPollIntervalMs = 10;     // 工作线程检查待检测帧的频率

		imgcore::IScanner* scanner_ = nullptr;

		std::mutex pendingMutex_;
		DetectRequest pending_;
		bool hasPending_ = false;
		quint64 nextSeq_ = 0;

		// 暂停门：suspend_ 计数 > 0 或 detecting_ 为 true 时，tick 不启动 detect；
		// suspendAndWait() 通过 gateCv_ 等在途 detect 跑完再返回。
		std::mutex gateMutex_;
		std::condition_variable gateCv_;
		int suspendCount_ = 0;
		bool detecting_ = false;

		qint64 lastDetectStartMs_ = -1;  // 仅工作线程读写
		QTimer* timer_ = nullptr;
	};

}  // namespace scanapp

Q_DECLARE_METATYPE(scanapp::DetectResultPtr)
