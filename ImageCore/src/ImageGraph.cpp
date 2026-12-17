#include "imgcore/ImageGraph.h"

#include <chrono>
#include <queue>
#include <stdexcept>

namespace imgcore {

	Handle ImageGraph::addNode(std::string name, std::vector<Handle> inputs, Op op) {
		Node node;
		node.name = std::move(name);
		node.inputs = std::move(inputs);
		node.op = std::move(op);
		nodes_.push_back(std::move(node));
		compiled_ = false;
		return static_cast<Handle>(nodes_.size());
	}

	void ImageGraph::compile() {
		const int n = static_cast<int>(nodes_.size());
		std::vector<int> indegree(static_cast<size_t>(n), 0);
		std::vector<std::vector<int>> dependents(static_cast<size_t>(n));

		for (int i = 0; i < n; ++i) {
			for (Handle h : nodes_[static_cast<size_t>(i)].inputs) {
				if (h == kGraphInput) continue;
				if (h < 1 || h > n) {
					throw std::runtime_error("ImageGraph::compile: invalid input handle");
				}
				const int src = h - 1;
				dependents[static_cast<size_t>(src)].push_back(i);
				++indegree[static_cast<size_t>(i)];
			}
		}

		std::queue<int> ready;
		for (int i = 0; i < n; ++i) {
			if (indegree[static_cast<size_t>(i)] == 0) ready.push(i);
		}

		topo_.clear();
		topo_.reserve(static_cast<size_t>(n));
		while (!ready.empty()) {
			const int cur = ready.front();
			ready.pop();
			topo_.push_back(cur);
			for (int next : dependents[static_cast<size_t>(cur)]) {
				if (--indegree[static_cast<size_t>(next)] == 0) ready.push(next);
			}
		}

		if (static_cast<int>(topo_.size()) != n) {
			throw std::runtime_error("ImageGraph::compile: cycle detected");
		}
		compiled_ = true;
	}

	void ImageGraph::execute(const ImageBuffer& externalInput) {
		if (!compiled_) compile();

		externalInput_ = &externalInput;
		results_.assign(nodes_.size() + 1, ImageBuffer{});
		timings_.clear();
		timings_.reserve(nodes_.size());

		for (int idx : topo_) {
			Node& node = nodes_[static_cast<size_t>(idx)];

			std::vector<const ImageBuffer*> ins;
			ins.reserve(node.inputs.size());
			for (Handle h : node.inputs) {
				ins.push_back(h == kGraphInput ? &externalInput : &results_[static_cast<size_t>(h)]);
			}

			const auto t0 = std::chrono::steady_clock::now();
			ImageBuffer out = node.op(ins);
			const auto t1 = std::chrono::steady_clock::now();
			const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

			results_[static_cast<size_t>(idx + 1)] = std::move(out);
			timings_.push_back(NodeTiming{ node.name, ms });
		}
	}

	const ImageBuffer* ImageGraph::result(Handle h) const {
		if (h == kGraphInput) return externalInput_;
		if (h < 1 || h > static_cast<Handle>(nodes_.size())) return nullptr;
		return &results_[static_cast<size_t>(h)];
	}

	double ImageGraph::totalMs() const noexcept {
		double sum = 0.0;
		for (const NodeTiming& t : timings_) sum += t.ms;
		return sum;
	}

}  // namespace imgcore
