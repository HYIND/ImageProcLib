#include "imgcore/ImageBuffer.h"

#include <cstring>
#include <new>
#include <utility>

namespace imgcore {

	namespace {

		struct AlignedDeleter {
			void operator()(uint8_t* p) const noexcept {
				::operator delete(p, std::align_val_t{ ImageBuffer::kAlign });
			}
		};

		uint8_t* allocAligned(size_t bytes) {
			if (bytes == 0) return nullptr;
			return static_cast<uint8_t*>(::operator new(bytes, std::align_val_t{ ImageBuffer::kAlign }));
		}

	}  // namespace

	ImageBuffer::ImageBuffer(int width, int height, PixelFormat format) {
		allocate(width, height, format);
	}

	ImageBuffer::ImageBuffer(const ImageBuffer& other)
		: w_(other.w_), h_(other.h_), format_(other.format_), stride_(other.stride_), data_(other.data_) {}

	ImageBuffer& ImageBuffer::operator=(const ImageBuffer& other) {
		if (this != &other) {
			w_ = other.w_;
			h_ = other.h_;
			format_ = other.format_;
			stride_ = other.stride_;
			data_ = other.data_;
		}
		return *this;
	}

	ImageBuffer::ImageBuffer(ImageBuffer&& other) noexcept
		: w_(other.w_), h_(other.h_), format_(other.format_), stride_(other.stride_), data_(std::move(other.data_)) {
		other.w_ = 0;
		other.h_ = 0;
		other.format_ = PixelFormat::Gray8;
		other.stride_ = 0;
	}

	ImageBuffer& ImageBuffer::operator=(ImageBuffer&& other) noexcept {
		if (this != &other) {
			w_ = other.w_;
			h_ = other.h_;
			format_ = other.format_;
			stride_ = other.stride_;
			data_ = std::move(other.data_);
			other.w_ = 0;
			other.h_ = 0;
			other.format_ = PixelFormat::Gray8;
			other.stride_ = 0;
		}
		return *this;
	}

	void ImageBuffer::allocate(int width, int height, PixelFormat format) {
		if (width <= 0 || height <= 0) {
			clear();
			return;
		}

		const size_t rowBytes = static_cast<size_t>(width) * static_cast<size_t>(channelsOf(format));
		const size_t alignedStride = (rowBytes + kAlign - 1) / kAlign * kAlign;

		w_ = width;
		h_ = height;
		format_ = format;
		stride_ = alignedStride;
		data_.reset(allocAligned(stride_ * static_cast<size_t>(height)), AlignedDeleter{});
	}

	void ImageBuffer::clear() {
		w_ = 0;
		h_ = 0;
		format_ = PixelFormat::Gray8;
		stride_ = 0;
		data_.reset();
	}

	ImageBuffer ImageBuffer::clone() const {
		ImageBuffer out;
		if (empty()) return out;
		out.allocate(w_, h_, format_);
		for (int y = 0; y < h_; ++y) {
			std::memcpy(out.row(y), row(y), static_cast<size_t>(w_) * static_cast<size_t>(channels()));
		}
		return out;
	}

}  // namespace imgcore
