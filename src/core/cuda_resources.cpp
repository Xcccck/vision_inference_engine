#include "vie/core/cuda_resources.hpp"

#include "vie/core/error.hpp"

#include <new>
#include <string>
#include <utility>

#if defined(VIE_HAS_CUDA)
#include <cuda_runtime.h>
#endif

namespace vie {
namespace {

#if defined(VIE_HAS_CUDA)

void check_cuda(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return;
  throw VieError(ErrorCode::Internal,
                 std::string(operation) + " failed: " + cudaGetErrorString(status));
}

#endif

}  // namespace

// ---------------------------------------------------------------------------
// CudaStream
// ---------------------------------------------------------------------------

struct CudaStream::Impl {
#if defined(VIE_HAS_CUDA)
  cudaStream_t stream = nullptr;
  // Captured at creation so destruction can restore the owning device. The
  // CUDA runtime associates a stream with one device; destroying it while a
  // different device is current fails, and a destructor cannot report that.
  int device_id = -1;

  ~Impl() {
    if (stream == nullptr) return;
    // Destruction is the last owner's responsibility: drain first so no work
    // can still reference resources released afterwards. Errors are ignored
    // here because a destructor cannot report them; callers that need the
    // failure synchronize() explicitly.
    if (device_id >= 0) cudaSetDevice(device_id);
    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);
    stream = nullptr;
  }
#endif
};

CudaStream::CudaStream() = default;

CudaStream::~CudaStream() = default;

CudaStream::CudaStream(CudaStream&& other) noexcept = default;

CudaStream& CudaStream::operator=(CudaStream&& other) noexcept = default;

CudaStream CudaStream::create() {
#if !defined(VIE_HAS_CUDA)
  throw VieError(ErrorCode::Unsupported, "CUDA streams are not available in this build");
#else
  auto impl = std::make_unique<Impl>();
  cudaStream_t handle = nullptr;
  check_cuda(cudaStreamCreate(&handle), "cudaStreamCreate");
  impl->stream = handle;
  check_cuda(cudaGetDevice(&impl->device_id), "cudaGetDevice");
  CudaStream stream;
  stream.impl_ = std::move(impl);
  return stream;
#endif
}

bool CudaStream::valid() const noexcept {
#if defined(VIE_HAS_CUDA)
  return impl_ != nullptr && impl_->stream != nullptr;
#else
  return false;
#endif
}

void CudaStream::synchronize() const {
#if !defined(VIE_HAS_CUDA)
  throw VieError(ErrorCode::Unsupported, "CUDA streams are not available in this build");
#else
  if (!valid()) {
    throw VieError(ErrorCode::InvalidArgument, "CUDA stream is not valid");
  }
  check_cuda(cudaStreamSynchronize(impl_->stream), "cudaStreamSynchronize");
#endif
}

bool CudaStream::query() const {
#if !defined(VIE_HAS_CUDA)
  throw VieError(ErrorCode::Unsupported, "CUDA streams are not available in this build");
#else
  if (!valid()) {
    throw VieError(ErrorCode::InvalidArgument, "CUDA stream is not valid");
  }
  const cudaError_t status = cudaStreamQuery(impl_->stream);
  if (status == cudaSuccess) return true;
  if (status == cudaErrorNotReady) return false;
  check_cuda(status, "cudaStreamQuery");
  return false;  // unreachable: check_cuda throws on every other status
#endif
}

void* CudaStream::native_handle() const noexcept {
#if defined(VIE_HAS_CUDA)
  return impl_ == nullptr ? nullptr : static_cast<void*>(impl_->stream);
#else
  return nullptr;
#endif
}

// ---------------------------------------------------------------------------
// CudaEvent
// ---------------------------------------------------------------------------

struct CudaEvent::Impl {
#if defined(VIE_HAS_CUDA)
  cudaEvent_t event = nullptr;
  int device_id = -1;
  bool timing = false;

  ~Impl() {
    if (event != nullptr) {
      // Destroying a pending event is legal; the driver releases the handle
      // when the recorded work completes. We deliberately do not wait here:
      // a caller that releases memory read by the event must synchronize.
      if (device_id >= 0) cudaSetDevice(device_id);
      cudaEventDestroy(event);
      event = nullptr;
    }
  }
#endif
};

CudaEvent::CudaEvent() = default;

CudaEvent::~CudaEvent() = default;

CudaEvent::CudaEvent(CudaEvent&& other) noexcept = default;

CudaEvent& CudaEvent::operator=(CudaEvent&& other) noexcept = default;

CudaEvent CudaEvent::create(bool timing) {
#if !defined(VIE_HAS_CUDA)
  (void)timing;
  throw VieError(ErrorCode::Unsupported, "CUDA events are not available in this build");
#else
  auto impl = std::make_unique<Impl>();
  check_cuda(cudaGetDevice(&impl->device_id), "cudaGetDevice");
  const unsigned int flags = timing ? cudaEventDefault : cudaEventDisableTiming;
  check_cuda(cudaEventCreateWithFlags(&impl->event, flags), "cudaEventCreateWithFlags");
  impl->timing = timing;
  CudaEvent event;
  event.impl_ = std::move(impl);
  return event;
#endif
}

bool CudaEvent::valid() const noexcept {
#if defined(VIE_HAS_CUDA)
  return impl_ != nullptr && impl_->event != nullptr;
#else
  return false;
#endif
}

void CudaEvent::record(const CudaStream& stream) {
#if !defined(VIE_HAS_CUDA)
  (void)stream;
  throw VieError(ErrorCode::Unsupported, "CUDA events are not available in this build");
#else
  if (!valid()) {
    throw VieError(ErrorCode::InvalidArgument, "CUDA event is not valid");
  }
  if (!stream.valid()) {
    throw VieError(ErrorCode::InvalidArgument, "cannot record a CUDA event on an invalid stream");
  }
  check_cuda(cudaEventRecord(impl_->event, static_cast<cudaStream_t>(stream.native_handle())),
             "cudaEventRecord");
#endif
}

void CudaEvent::record_default_stream() {
#if !defined(VIE_HAS_CUDA)
  throw VieError(ErrorCode::Unsupported, "CUDA events are not available in this build");
#else
  if (!valid()) {
    throw VieError(ErrorCode::InvalidArgument, "CUDA event is not valid");
  }
  check_cuda(cudaEventRecord(impl_->event, nullptr), "cudaEventRecord(default stream)");
#endif
}

CudaEventQuery CudaEvent::query() const {
#if !defined(VIE_HAS_CUDA)
  throw VieError(ErrorCode::Unsupported, "CUDA events are not available in this build");
#else
  if (!valid()) {
    throw VieError(ErrorCode::InvalidArgument, "CUDA event is not valid");
  }
  const cudaError_t status = cudaEventQuery(impl_->event);
  if (status == cudaSuccess) return CudaEventQuery::Complete;
  // NotReady is a normal in-flight state, never an execution failure.
  if (status == cudaErrorNotReady) return CudaEventQuery::NotReady;
  check_cuda(status, "cudaEventQuery");
  return CudaEventQuery::Complete;  // unreachable: check_cuda throws
#endif
}

void CudaEvent::synchronize() const {
#if !defined(VIE_HAS_CUDA)
  throw VieError(ErrorCode::Unsupported, "CUDA events are not available in this build");
#else
  if (!valid()) {
    throw VieError(ErrorCode::InvalidArgument, "CUDA event is not valid");
  }
  check_cuda(cudaEventSynchronize(impl_->event), "cudaEventSynchronize");
#endif
}

double CudaEvent::elapsed_ms(const CudaEvent& start) const {
#if !defined(VIE_HAS_CUDA)
  (void)start;
  throw VieError(ErrorCode::Unsupported, "CUDA events are not available in this build");
#else
  if (!valid() || !start.valid()) {
    throw VieError(ErrorCode::InvalidArgument, "CUDA timing events are not valid");
  }
  if (!impl_->timing || !start.impl_->timing) {
    throw VieError(ErrorCode::InvalidArgument,
                   "elapsed_ms requires two timing-enabled CUDA events");
  }
  float elapsed = 0.f;
  check_cuda(cudaEventElapsedTime(&elapsed, start.impl_->event, impl_->event),
             "cudaEventElapsedTime");
  return static_cast<double>(elapsed);
#endif
}

// ---------------------------------------------------------------------------
// PinnedHostBuffer
// ---------------------------------------------------------------------------

PinnedHostBuffer::~PinnedHostBuffer() { release(); }

PinnedHostBuffer::PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
    : data_(other.data_), size_(other.size_), pinned_(other.pinned_) {
  other.data_ = nullptr;
  other.size_ = 0;
  other.pinned_ = false;
}

PinnedHostBuffer& PinnedHostBuffer::operator=(PinnedHostBuffer&& other) noexcept {
  if (this != &other) {
    release();
    data_ = other.data_;
    size_ = other.size_;
    pinned_ = other.pinned_;
    other.data_ = nullptr;
    other.size_ = 0;
    other.pinned_ = false;
  }
  return *this;
}

PinnedHostBuffer PinnedHostBuffer::allocate(std::size_t bytes) {
  PinnedHostBuffer buffer;
  if (bytes == 0) return buffer;
#if !defined(VIE_HAS_CUDA)
  throw VieError(ErrorCode::Unsupported, "pinned host memory is not available in this build");
#else
  void* data = nullptr;
  if (cudaHostAlloc(&data, bytes, cudaHostAllocDefault) == cudaSuccess) {
    buffer.data_ = data;
    buffer.size_ = bytes;
    buffer.pinned_ = true;
    return buffer;
  }
  // The pinned allocation was refused (for example a pinned-memory limit).
  // Clear the sticky CUDA error and fall back to pageable memory so staging
  // still works; pinned() reports the weaker overlap guarantee.
  cudaGetLastError();
  try {
    buffer.data_ = ::operator new(bytes);
  } catch (const std::bad_alloc&) {
    throw VieError(ErrorCode::Internal,
                   "pinned host allocation was refused and the pageable fallback failed");
  }
  buffer.size_ = bytes;
  buffer.pinned_ = false;
  return buffer;
#endif
}

void PinnedHostBuffer::release() noexcept {
  if (data_ == nullptr) {
    size_ = 0;
    pinned_ = false;
    return;
  }
#if defined(VIE_HAS_CUDA)
  if (pinned_) {
    cudaFreeHost(data_);
    data_ = nullptr;
    size_ = 0;
    pinned_ = false;
    return;
  }
#endif
  ::operator delete(data_);
  data_ = nullptr;
  size_ = 0;
  pinned_ = false;
}

}  // namespace vie
