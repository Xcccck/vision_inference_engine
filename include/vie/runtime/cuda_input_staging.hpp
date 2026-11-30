#pragma once

#include "vie/runtime/cuda_async_input.hpp"

#include <cstddef>
#include <utility>

namespace vie {

// Resolves and validates the effective row stride in bytes, validating the
// descriptor first. For HWC a packed row spans width*channels*dtype_size; for
// CHW it spans width*dtype_size and the channels are contiguous planes, so the
// total span is row_bytes*height*channels. Throws VieError(InvalidArgument) on
// a malformed image (null data, non-positive dimensions, unsupported dtype, or
// a row stride smaller than one packed row).
std::size_t cuda_stage_row_bytes(const ImageInput& image);

// Computes how many bytes a CPU ImageInput occupies on a tightly-packed,
// per-row-strided layout, validating the descriptor first. CUDA-free and
// allocation-free so the size/overflow rules are unit-testable in CPU-only
// builds (Build A/B). For HWC the span is row_bytes*height; for CHW it is
// row_bytes*height*channels because the planes are contiguous. Throws
// VieError(InvalidArgument) on a malformed image (null data, non-positive
// dimensions, unsupported dtype, or an integer overflow while computing the
// byte span). This is the single source of truth for the H2D transfer size
// used by CudaInputBuffer::stage() and CudaAsyncInput.
std::size_t cuda_stage_byte_count(const ImageInput& image);

// Phase 9.3.2 / 14A: synchronous staging facade over CudaAsyncInput for the
// Runtime's async execution path. It never wraps a caller-supplied device
// pointer; it only ever takes a Runtime-OWNED CPU image (deep-copied at submit
// time) and uploads it to the engine's committed CUDA device. stage() is
// CudaAsyncInput::stage(): the H2D has completed and the pinned host buffer is
// already released when it returns. The device memory is a stream-ordered
// cudaMallocAsync allocation whose cudaFreeAsync is ordered behind every queued
// operation, so the buffer lives at least as long as the staging -> preprocess
// -> backend -> decoder -> D2H call it feeds and is freed on every path,
// including exceptions. Move-only; the raw address is never handed to callers
// as an owning handle.
//
// The public header deliberately pulls in no CUDA headers: it is built on
// CudaAsyncInput / DeviceContext / ImageInput only. In a CPU-only build the
// engine can never report a CUDA device, so stage() is unreachable and nothing
// here needs the CUDA runtime to compile or link.
class CudaInputBuffer {
 public:
  CudaInputBuffer() = default;

  CudaInputBuffer(const CudaInputBuffer&) = delete;
  CudaInputBuffer& operator=(const CudaInputBuffer&) = delete;
  CudaInputBuffer(CudaInputBuffer&&) noexcept = default;
  CudaInputBuffer& operator=(CudaInputBuffer&&) noexcept = default;

  // Uploads a Runtime-owned CPU image to `device` (which must be a CUDA device)
  // and returns after the copy completed. The returned buffer's image() has
  // device == Cuda and a valid on-device data pointer with the same
  // width/height/channels/pixel-format/row-stride as the source. Throws
  // InvalidArgument if `cpu_image` is not a CPU image, or Unsupported if the
  // build/device cannot allocate CUDA memory. Any partial allocation is freed
  // before the exception propagates.
  static CudaInputBuffer stage(const ImageInput& cpu_image, const DeviceContext& device);

  // The staged CUDA image view. Only valid while this buffer is alive and
  // valid(); do not copy the raw pointer past this object's lifetime.
  const ImageInput& image() const noexcept { return async_.image(); }
  bool valid() const noexcept { return async_.valid(); }
  // Bytes of device memory held for this input (0 when empty).
  std::size_t device_bytes() const noexcept { return async_.device_bytes(); }

 private:
  explicit CudaInputBuffer(CudaAsyncInput async) : async_(std::move(async)) {}

  CudaAsyncInput async_;  // owns host staging, device buffer, and completion event
};

}  // namespace vie
