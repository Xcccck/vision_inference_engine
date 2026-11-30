#include "vie/runtime/cuda_input_staging.hpp"

#include "vie/core/error.hpp"
#include "vie/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace vie {
namespace {

std::size_t mul_checked(std::size_t lhs, std::size_t rhs, const char* what) {
  if (lhs != 0 && rhs > std::numeric_limits<std::size_t>::max() / lhs) {
    throw VieError(ErrorCode::InvalidArgument,
                   std::string("cuda input staging overflow computing ") + what);
  }
  return lhs * rhs;
}

}  // namespace

std::size_t cuda_stage_row_bytes(const ImageInput& image) {
  if (image.data == nullptr) {
    throw VieError(ErrorCode::InvalidArgument, "cuda input staging requires a non-null image buffer");
  }
  if (image.width <= 0 || image.height <= 0 || image.channels <= 0) {
    throw VieError(ErrorCode::InvalidArgument,
                   "cuda input staging requires positive width, height and channels");
  }
  const std::size_t elem = dtype_size(image.dtype);
  if (elem == 0) {
    throw VieError(ErrorCode::InvalidArgument, "cuda input staging image dtype has no size");
  }
  // A row is either an explicit stride or tightly packed. For HWC one row holds
  // every channel; for CHW one row is a single channel plane row.
  const std::size_t row_pixels =
      image.layout == ImageLayout::Chw
          ? static_cast<std::size_t>(image.width)
          : mul_checked(static_cast<std::size_t>(image.width),
                        static_cast<std::size_t>(image.channels), "width*channels");
  const std::size_t tight_row = mul_checked(row_pixels, elem, "row_pixels*dtype_size");
  const std::size_t row_bytes = image.row_stride_bytes != 0 ? image.row_stride_bytes : tight_row;
  if (row_bytes < tight_row) {
    throw VieError(ErrorCode::InvalidArgument,
                   "cuda input staging row stride is smaller than one packed row");
  }
  return row_bytes;
}

std::size_t cuda_stage_byte_count(const ImageInput& image) {
  const std::size_t row_bytes = cuda_stage_row_bytes(image);
  // CHW stores one contiguous plane per channel; HWC packs all channels into
  // each row and has exactly one plane.
  const std::size_t planes = image.layout == ImageLayout::Chw
                                 ? static_cast<std::size_t>(image.channels)
                                 : 1;
  return mul_checked(mul_checked(row_bytes, static_cast<std::size_t>(image.height),
                                 "row_bytes*height"),
                     planes, "row_bytes*height*planes");
}

CudaInputBuffer CudaInputBuffer::stage(const ImageInput& cpu_image, const DeviceContext& device) {
  // CudaAsyncInput validates the source/target, resolves the CHW/HWC span,
  // allocates the stream-ordered device buffer, copies through a pinned (or
  // pageable fallback) host staging buffer, records completion, and waits.
  return CudaInputBuffer(CudaAsyncInput::stage(cpu_image, device));
}

}  // namespace vie
