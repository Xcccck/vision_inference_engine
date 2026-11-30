#pragma once

#include "vie/core/cuda_resources.hpp"
#include "vie/core/device_context.hpp"
#include "vie/core/tensor.hpp"
#include "vie/preprocess/image_input.hpp"

#include <atomic>
#include <cstddef>
#include <memory>

namespace vie {

// Phase 14A: lifecycle of one asynchronous host-to-device input upload.
//   Created -> Validated -> CopyInProgress -> Ready -> Released
// Any stage can fail (Failed) and every stage can be released on destruction.
// Only Released is terminal; Ready still owns a device buffer that must be
// released.
enum class CudaAsyncInputState {
  Created,
  Validated,
  CopyInProgress,
  Ready,
  Failed,
  Released,
};

const char* to_string(CudaAsyncInputState state);

// Thread-safe compare-and-swap state holder. transition() refuses an edge that
// is not part of the lifecycle table above, so a caller cannot skip from
// Created straight to Ready or resurrect a Released input. It returns false
// when the current state is not `expected` (another thread moved first) or the
// edge itself is illegal.
class CudaAsyncStateMachine {
 public:
  CudaAsyncStateMachine() = default;
  explicit CudaAsyncStateMachine(CudaAsyncInputState initial) noexcept;

  CudaAsyncInputState state() const noexcept;
  bool is_terminal() const noexcept;
  bool transition(CudaAsyncInputState expected, CudaAsyncInputState next) noexcept;

 private:
  std::atomic<CudaAsyncInputState> state_{CudaAsyncInputState::Created};
};

// Owned, asynchronous H2D upload of one CPU image. This is the only object in
// this phase that owns a pinned host staging buffer, the device pixel buffer,
// and the completion event of a transfer, so "who may free what and when" has
// exactly one answer:
//
//   stage()        returns only after the copy completed; host staging is
//                  already released and image() is safe to read.
//   stage_async()  returns while the copy is in flight; the caller must
//                  wait() (blocking) or ready() (polling) before reading the
//                  image or releasing the source pixels.
//
// The source image is deep-copied into this object's pinned buffer, so the
// caller's CPU memory may be mutated or freed as soon as stage()/stage_async()
// returns. The device buffer is a stream-ordered cudaMallocAsync allocation
// that keeps the DeviceContext's CUDA stream alive; its cudaFreeAsync is
// ordered after every operation queued on that stream, so a late destructor
// can never free memory that pending GPU work still reads.
//
// wait() is idempotent and thread-safe. Destruction waits for an in-flight
// H2D (bounded by that one transfer, never a device-wide synchronize) before
// releasing the pinned host buffer. Move-only; the device pointer is exposed
// only through image() and must not outlive this object.
class CudaAsyncInput {
 public:
  CudaAsyncInput();
  ~CudaAsyncInput();

  CudaAsyncInput(const CudaAsyncInput&) = delete;
  CudaAsyncInput& operator=(const CudaAsyncInput&) = delete;
  CudaAsyncInput(CudaAsyncInput&& other) noexcept;
  CudaAsyncInput& operator=(CudaAsyncInput&& other) noexcept;

  // Copies the CPU image into pinned host memory, enqueues one H2D on the
  // context stream, and waits for it. `device` must be a CUDA context and
  // `cpu_image` must be a CPU image; otherwise InvalidArgument. A build
  // without CUDA throws Unsupported.
  static CudaAsyncInput stage(const ImageInput& cpu_image, const DeviceContext& device);

  // Same, but returns with state() == CopyInProgress. The device pointer in
  // image() is allocated but its contents are not visible to the host or to
  // other streams until wait()/ready() reports completion.
  static CudaAsyncInput stage_async(const ImageInput& cpu_image, const DeviceContext& device);

  bool valid() const noexcept;
  // The staged image descriptor (device == Cuda, same geometry and row stride
  // as the source). Its data pointer is valid for this object's lifetime; its
  // contents are only safe to read after wait()/ready(). Empty input objects
  // return a default descriptor.
  const ImageInput& image() const noexcept;
  // Bytes of device memory held for this input (0 when empty).
  std::size_t device_bytes() const noexcept;
  // True when the staging buffer came from cudaHostAlloc. A pageable fallback
  // still copies correctly but does not guarantee the same transfer overlap.
  bool pinned_host() const noexcept;
  CudaAsyncInputState state() const noexcept;

  // Non-blocking completion check. False means the copy is still in flight
  // (NotReady is a normal state, never an error). Completion releases the
  // pinned host buffer and moves the state to Ready. Throws Internal when a
  // previous CUDA failure was recorded, InvalidArgument on an empty input or
  // one that was never staged.
  bool ready();

  // Blocks until the H2D completes, then releases the pinned host buffer.
  // Idempotent after Ready. Throws Internal if the copy failed; the state
  // stays Failed so every later wait() reports the same failure instead of
  // retrying a transfer whose bytes are unknown.
  void wait();

 private:
  struct Impl;
  explicit CudaAsyncInput(std::unique_ptr<Impl> impl) noexcept;

  static CudaAsyncInput stage_impl(const ImageInput& cpu_image, const DeviceContext& device,
                                   bool wait_for_copy);

  std::unique_ptr<Impl> impl_;
};

}  // namespace vie
