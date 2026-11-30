#pragma once

#include <cstddef>
#include <memory>

namespace vie {

// Phase 14A: CUDA resource lifetime primitives. The public header pulls in no
// CUDA headers; the handles live behind a pimpl so a CPU-only build compiles
// and links the same declarations. Every create()/allocate() throws
// VieError(Unsupported) in a build without CUDA.

// Owning, move-only CUDA stream. The owner is the object; copies are not
// allowed and the raw handle is exposed only as a non-owning native_handle()
// for integrations that must hand it to a CUDA API. Destruction first waits
// for the stream to drain and then destroys it, so a stream never outlives
// work queued on it. An empty object (default constructed or moved-from) is
// invalid and its methods throw InvalidArgument.
class CudaStream {
 public:
  CudaStream();
  ~CudaStream();

  CudaStream(const CudaStream&) = delete;
  CudaStream& operator=(const CudaStream&) = delete;
  CudaStream(CudaStream&& other) noexcept;
  CudaStream& operator=(CudaStream&& other) noexcept;

  // Creates a normal blocking stream, matching the execution stream created
  // by DeviceContext today.
  static CudaStream create();

  bool valid() const noexcept;
  // Waits until all previously queued work on this stream has finished.
  // Throws Internal on a CUDA error.
  void synchronize() const;
  // True when all queued work has finished, false when work is still pending.
  // Pending is a state, not an error. Other CUDA errors throw Internal.
  bool query() const;

  // Non-owning native cudaStream_t as void*. nullptr when invalid. Callers
  // that need the typed handle cast it in a CUDA translation unit. The handle
  // must not be used after this object is destroyed.
  void* native_handle() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

enum class CudaEventQuery {
  Complete,
  NotReady,
};

// Owning, move-only CUDA event. Creation is explicit (unlike a lazily created
// handle) so a creation failure is reported at the call site, not in a
// destructor. Destruction destroys the event handle; it does not implicitly
// wait. A caller that is about to release memory read by pending work must
// synchronize() first (CudaAsyncInput does this).
class CudaEvent {
 public:
  CudaEvent();
  ~CudaEvent();

  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;
  CudaEvent(CudaEvent&& other) noexcept;
  CudaEvent& operator=(CudaEvent&& other) noexcept;

  // timing enables elapsed_ms(); a non-timing event is cheaper when only
  // completion is needed.
  static CudaEvent create(bool timing = false);

  bool valid() const noexcept;
  // Records the event on a stream owned by the caller.
  void record(const CudaStream& stream);
  // Records on the legacy default stream, which is where the project's
  // preprocess and decoder kernels currently launch.
  void record_default_stream();
  // Complete / NotReady. NotReady is not an error (requirement E); any other
  // CUDA status throws Internal.
  CudaEventQuery query() const;
  // Waits for the recorded event. Throws Internal on a CUDA error.
  void synchronize() const;
  // Milliseconds between an earlier timing event and this one. Both events
  // must be timing events and already recorded; otherwise InvalidArgument.
  double elapsed_ms(const CudaEvent& start) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Owning, move-only pinned host buffer. allocate() prefers cudaHostAlloc so a
// cudaMemcpyAsync from it can be genuinely asynchronous; if the driver refuses
// (for example a pinned-memory limit), it falls back to pageable memory and
// reports pinned() == false. A pageable source still transfers correctly but
// the driver may stage it, so callers must not assume the same overlap
// guarantee. There is no global pool in this phase: every buffer is allocated
// and freed individually.
class PinnedHostBuffer {
 public:
  PinnedHostBuffer() = default;
  ~PinnedHostBuffer();

  PinnedHostBuffer(const PinnedHostBuffer&) = delete;
  PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
  PinnedHostBuffer(PinnedHostBuffer&& other) noexcept;
  PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept;

  static PinnedHostBuffer allocate(std::size_t bytes);

  void* data() noexcept { return data_; }
  const void* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }
  bool valid() const noexcept { return data_ != nullptr; }
  // True only when the allocation came from cudaHostAlloc.
  bool pinned() const noexcept { return pinned_; }

 private:
  void release() noexcept;

  void* data_ = nullptr;
  std::size_t size_ = 0;
  bool pinned_ = false;
};

}  // namespace vie
