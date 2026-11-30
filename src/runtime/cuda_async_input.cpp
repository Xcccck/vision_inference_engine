#include "vie/runtime/cuda_async_input.hpp"

#include "vie/core/error.hpp"
#include "vie/runtime/cuda_input_staging.hpp"

#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>

#if defined(VIE_HAS_CUDA)
#include <cuda_runtime.h>
#endif

namespace vie {
namespace {

bool is_valid_transition(CudaAsyncInputState from, CudaAsyncInputState to) noexcept {
  if (from == to) return false;
  switch (from) {
    case CudaAsyncInputState::Created:
      return to == CudaAsyncInputState::Validated || to == CudaAsyncInputState::Failed ||
             to == CudaAsyncInputState::Released;
    case CudaAsyncInputState::Validated:
      return to == CudaAsyncInputState::CopyInProgress || to == CudaAsyncInputState::Failed ||
             to == CudaAsyncInputState::Released;
    case CudaAsyncInputState::CopyInProgress:
      return to == CudaAsyncInputState::Ready || to == CudaAsyncInputState::Failed ||
             to == CudaAsyncInputState::Released;
    case CudaAsyncInputState::Ready:
      return to == CudaAsyncInputState::Released;
    case CudaAsyncInputState::Failed:
      return to == CudaAsyncInputState::Released;
    case CudaAsyncInputState::Released:
      return false;
  }
  return false;
}

#if defined(VIE_HAS_CUDA)

void check_cuda(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return;
  throw VieError(ErrorCode::Internal,
                 std::string(operation) + " failed: " + cudaGetErrorString(status));
}

#endif

}  // namespace

CudaAsyncStateMachine::CudaAsyncStateMachine(CudaAsyncInputState initial) noexcept
    : state_(initial) {}

CudaAsyncInputState CudaAsyncStateMachine::state() const noexcept { return state_.load(); }

bool CudaAsyncStateMachine::is_terminal() const noexcept {
  return state() == CudaAsyncInputState::Released;
}

bool CudaAsyncStateMachine::transition(CudaAsyncInputState expected,
                                       CudaAsyncInputState next) noexcept {
  if (!is_valid_transition(expected, next)) return false;
  auto current = expected;
  return state_.compare_exchange_strong(current, next);
}

const char* to_string(CudaAsyncInputState state) {
  switch (state) {
    case CudaAsyncInputState::Created:
      return "Created";
    case CudaAsyncInputState::Validated:
      return "Validated";
    case CudaAsyncInputState::CopyInProgress:
      return "CopyInProgress";
    case CudaAsyncInputState::Ready:
      return "Ready";
    case CudaAsyncInputState::Failed:
      return "Failed";
    case CudaAsyncInputState::Released:
      return "Released";
  }
  return "Unknown";
}

struct CudaAsyncInput::Impl {
  // Declaration order is destruction order reversed: the CUDA state (the
  // stream owner) is declared first so it is destroyed last, after the device
  // tensor enqueued its stream-ordered free and after the event/host buffers
  // are gone.
  std::shared_ptr<CudaState> state;
  CudaAsyncStateMachine lifecycle;
  Tensor device;
  PinnedHostBuffer host;
  CudaEvent event;
  ImageInput image;
  std::size_t bytes = 0;
  bool pinned = false;
  std::mutex mutex;
};

CudaAsyncInput::CudaAsyncInput() = default;

CudaAsyncInput::CudaAsyncInput(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

CudaAsyncInput::CudaAsyncInput(CudaAsyncInput&& other) noexcept = default;

CudaAsyncInput& CudaAsyncInput::operator=(CudaAsyncInput&& other) noexcept = default;

CudaAsyncInput::~CudaAsyncInput() {
  if (!impl_) return;
  const CudaAsyncInputState current = impl_->lifecycle.state();
  if (current == CudaAsyncInputState::CopyInProgress) {
    // This destructor is the only remaining owner. Wait for the one transfer
    // we issued before freeing the pinned host buffer; the copy size is fixed,
    // so the wait is bounded by that transfer and never synchronizes the whole
    // device. A failure cannot be reported from a destructor.
    try {
      impl_->event.synchronize();
    } catch (...) {
      // The device allocation is stream-ordered, so its free is still ordered
      // behind the failed copy even when the wait reports an error.
    }
  }
  const CudaAsyncInputState after_wait = impl_->lifecycle.state();
  if (after_wait != CudaAsyncInputState::Released) {
    impl_->lifecycle.transition(after_wait, CudaAsyncInputState::Released);
  }
}

bool CudaAsyncInput::valid() const noexcept { return impl_ != nullptr && !impl_->device.empty(); }

const ImageInput& CudaAsyncInput::image() const noexcept {
  static const ImageInput kEmpty;
  return impl_ != nullptr ? impl_->image : kEmpty;
}

std::size_t CudaAsyncInput::device_bytes() const noexcept {
  return impl_ != nullptr ? impl_->bytes : 0;
}

bool CudaAsyncInput::pinned_host() const noexcept {
  return impl_ != nullptr && impl_->pinned;
}

CudaAsyncInputState CudaAsyncInput::state() const noexcept {
  return impl_ != nullptr ? impl_->lifecycle.state() : CudaAsyncInputState::Released;
}

bool CudaAsyncInput::ready() {
  if (impl_ == nullptr) {
    throw VieError(ErrorCode::InvalidArgument, "cuda async input is empty");
  }
  std::lock_guard<std::mutex> lock(impl_->mutex);
  const CudaAsyncInputState current = impl_->lifecycle.state();
  if (current == CudaAsyncInputState::Ready) return true;
  if (current == CudaAsyncInputState::Failed) {
    throw VieError(ErrorCode::Internal, "cuda async input copy previously failed");
  }
  if (current == CudaAsyncInputState::Released) {
    throw VieError(ErrorCode::InvalidArgument, "cuda async input has been released");
  }
  if (current != CudaAsyncInputState::CopyInProgress) {
    throw VieError(ErrorCode::InvalidArgument, "cuda async input has no transfer in progress");
  }

  CudaEventQuery query = CudaEventQuery::NotReady;
  try {
    query = impl_->event.query();
  } catch (const VieError& error) {
    impl_->lifecycle.transition(current, CudaAsyncInputState::Failed);
    throw VieError(error.code(),
                   std::string("cuda async input completion query failed: ") + error.what());
  }
  // NotReady is a normal in-flight state, never a failure.
  if (query == CudaEventQuery::NotReady) return false;

  // The device has finished reading the staging buffer; it can be released
  // now, before the object itself is destroyed.
  impl_->host = PinnedHostBuffer{};
  if (!impl_->lifecycle.transition(current, CudaAsyncInputState::Ready)) {
    throw VieError(ErrorCode::Internal, "cuda async input changed state concurrently");
  }
  return true;
}

void CudaAsyncInput::wait() {
  if (impl_ == nullptr) {
    throw VieError(ErrorCode::InvalidArgument, "cuda async input is empty");
  }
  std::lock_guard<std::mutex> lock(impl_->mutex);
  const CudaAsyncInputState current = impl_->lifecycle.state();
  if (current == CudaAsyncInputState::Ready) return;
  if (current == CudaAsyncInputState::Failed) {
    throw VieError(ErrorCode::Internal, "cuda async input copy previously failed");
  }
  if (current == CudaAsyncInputState::Released) {
    throw VieError(ErrorCode::InvalidArgument, "cuda async input has been released");
  }
  if (current != CudaAsyncInputState::CopyInProgress) {
    throw VieError(ErrorCode::InvalidArgument, "cuda async input has no transfer in progress");
  }

  try {
    impl_->event.synchronize();
  } catch (const VieError& error) {
    impl_->lifecycle.transition(current, CudaAsyncInputState::Failed);
    throw VieError(error.code(), std::string("cuda async input H2D failed: ") + error.what());
  }

  impl_->host = PinnedHostBuffer{};
  if (!impl_->lifecycle.transition(current, CudaAsyncInputState::Ready)) {
    throw VieError(ErrorCode::Internal, "cuda async input changed state concurrently");
  }
}

CudaAsyncInput CudaAsyncInput::stage(const ImageInput& cpu_image, const DeviceContext& device) {
  return stage_impl(cpu_image, device, true);
}

CudaAsyncInput CudaAsyncInput::stage_async(const ImageInput& cpu_image,
                                           const DeviceContext& device) {
  return stage_impl(cpu_image, device, false);
}

CudaAsyncInput CudaAsyncInput::stage_impl(const ImageInput& cpu_image, const DeviceContext& device,
                                          bool wait_for_copy) {
  if (cpu_image.device != DeviceType::Cpu) {
    throw VieError(ErrorCode::InvalidArgument, "cuda async input source must be a CPU image");
  }
  if (device.device() != DeviceType::Cuda) {
    throw VieError(ErrorCode::InvalidArgument, "cuda async input target device is not CUDA");
  }
#if !defined(VIE_HAS_CUDA)
  (void)wait_for_copy;
  throw VieError(ErrorCode::Unsupported, "cuda async input is not available in this build");
#else
  if (device.execution_state() == nullptr) {
    throw VieError(ErrorCode::Unsupported, "cuda async input has no execution context");
  }
  // Validates geometry, dtype and stride before any allocation or copy.
  const std::size_t row_bytes = cuda_stage_row_bytes(cpu_image);
  const std::size_t bytes = cuda_stage_byte_count(cpu_image);

  auto impl = std::make_unique<Impl>();
  impl->state = device.execution_state();
  impl->bytes = bytes;
  if (!impl->lifecycle.transition(CudaAsyncInputState::Created,
                                  CudaAsyncInputState::Validated)) {
    throw VieError(ErrorCode::Internal, "cuda async input could not leave Created");
  }

  // One stream-ordered device allocation, one pinned (or pageable fallback)
  // host copy of the exact transfer span, one event per transfer.
  impl->device =
      Tensor::allocate(device, DataType::Uint8, {static_cast<std::int64_t>(bytes)});
  impl->host = PinnedHostBuffer::allocate(bytes);
  impl->pinned = impl->host.pinned();
  std::memcpy(impl->host.data(), cpu_image.data, bytes);
  impl->event = CudaEvent::create(false);

  const cudaStream_t stream = static_cast<cudaStream_t>(device.stream().native_handle());
  if (!impl->lifecycle.transition(CudaAsyncInputState::Validated,
                                  CudaAsyncInputState::CopyInProgress)) {
    throw VieError(ErrorCode::Internal, "cuda async input could not start the copy");
  }
  try {
    check_cuda(cudaMemcpyAsync(impl->device.device_data(), impl->host.data(), bytes,
                               cudaMemcpyHostToDevice, stream),
               "cudaMemcpyAsync");
    impl->event.record(device.stream());
  } catch (const VieError& error) {
    impl->lifecycle.transition(CudaAsyncInputState::CopyInProgress,
                               CudaAsyncInputState::Failed);
    // The copy may already be queued even though recording its completion
    // event failed. Drain the context stream before this frame destroys the
    // host staging buffer. This is failure recovery, not error masking: the
    // original exception is rethrown with the phase that failed.
    try {
      device.stream().synchronize();
    } catch (...) {
    }
    throw VieError(error.code(), std::string("cuda async input H2D failed: ") + error.what());
  }

  impl->image = cpu_image;
  impl->image.data = impl->device.device_data();
  impl->image.device = DeviceType::Cuda;
  impl->image.device_id = device.device_id();
  impl->image.row_stride_bytes = row_bytes;

  CudaAsyncInput input(std::move(impl));
  if (wait_for_copy) input.wait();
  return input;
#endif
}

}  // namespace vie
