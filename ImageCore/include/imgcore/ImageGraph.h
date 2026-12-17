#pragma once

#include <functional>
#include <string>
#include <vector>

#include "imgcore/ImageBuffer.h"

namespace imgcore {

	using Handle = int;
	inline constexpr Handle kInvalidHandle = -1;
	inline constexpr Handle kGraphInput = 0;  // 外部输入，固定句柄

	struct NodeTiming {
		std::string name;
		double ms = 0.0;
	};

	// 图像处理算子图（M1 骨架：顺序执行，每个节点结果各自持有一块缓冲）。
	// 后续里程碑会把 execute() 换成 BufferPool 生命周期复用 + 多线程行切分。
	class ImageGraph {
	public:
		using Op = std::function<ImageBuffer(const std::vector<const ImageBuffer*>&)>;

		// 返回该节点的 Handle（从 1 开始）。inputs 里可用 kGraphInput 或先前节点的 Handle。
		Handle addNode(std::string name, std::vector<Handle> inputs, Op op);

		// 拓扑排序 + 校验。可重复调用，结果幂等。
		void compile();

		// 执行一次。externalInput 由调用方持有，图只读不释放。
		void execute(const ImageBuffer& externalInput);

		const ImageBuffer* result(Handle h) const;

		const std::vector<NodeTiming>& timings() const noexcept { return timings_; }
		double totalMs() const noexcept;

	private:
		struct Node {
			std::string name;
			std::vector<Handle> inputs;
			Op op;
		};

		std::vector<Node> nodes_;
		std::vector<int> topo_;             // 拓扑序（节点下标）
		std::vector<ImageBuffer> results_;  // 按 Handle 索引，results_[0] 不使用
		std::vector<NodeTiming> timings_;
		const ImageBuffer* externalInput_ = nullptr;
		bool compiled_ = false;
	};

}  // namespace imgcore
