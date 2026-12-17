#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace imgcore {

	enum class PixelFormat {
		Gray8,  // 1 channel
		RGB8,   // 3 channels
		RGBA8,  // 4 channels
	};

	inline int channelsOf(PixelFormat format) {
		switch (format) {
		case PixelFormat::Gray8: return 1;
		case PixelFormat::RGB8:  return 3;
		case PixelFormat::RGBA8: return 4;
		}
		return 0;
	}

	// 图像缓冲：连续内存、按行对齐（stride），数据由 shared_ptr 托管。
	// 拷贝是浅拷贝（共享像素，引用计数 +1），要独立数据请用 clone() 或重新 allocate；
	// 移动是浅转移（接管数据，源变为空）。
	class ImageBuffer {
	public:
		static constexpr size_t kAlign = 64;

		ImageBuffer() = default;
		ImageBuffer(int width, int height, PixelFormat format);

		// 浅拷贝：共享同一份像素（引用计数 +1），与原来的隐式拷贝语义一致
		ImageBuffer(const ImageBuffer& other);
		ImageBuffer& operator=(const ImageBuffer& other);

		// 移动：接管数据，源被重置为空（empty() == true）
		ImageBuffer(ImageBuffer&& other) noexcept;
		ImageBuffer& operator=(ImageBuffer&& other) noexcept;

		void allocate(int width, int height, PixelFormat format);
		void clear();

		bool empty() const noexcept { return w_ <= 0 || h_ <= 0 || !data_; }

		int width() const noexcept { return w_; }
		int height() const noexcept { return h_; }
		PixelFormat format() const noexcept { return format_; }
		int channels() const noexcept { return channelsOf(format_); }

		size_t stride() const noexcept { return stride_; }  // bytes per row
		size_t byteSize() const noexcept { return stride_ * static_cast<size_t>(h_); }

		uint8_t* data() noexcept { return data_.get(); }
		const uint8_t* data() const noexcept { return data_.get(); }

		uint8_t* row(int y) noexcept { return data_.get() + stride_ * static_cast<size_t>(y); }
		const uint8_t* row(int y) const noexcept { return data_.get() + stride_ * static_cast<size_t>(y); }

		ImageBuffer clone() const;

	private:
		int w_ = 0;
		int h_ = 0;
		PixelFormat format_ = PixelFormat::Gray8;
		size_t stride_ = 0;
		std::shared_ptr<uint8_t> data_;
	};

}  // namespace imgcore
