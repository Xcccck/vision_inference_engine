#include "cuda_memory.hpp"

#include "vie/core/cuda_resources.hpp"
#include "vie/core/tensor_storage.hpp"

#include <string>
#include <utility>

#if defined(VIE_HAS_CUDA)
#include <cuda_runtime.h>
#endif

namespace vie {
namespace {

std::string device_text(DeviceType device, int device_id) {
  return std::string(to_string(device)) + ":" + std::to_string(device_id);
}

#if defined(VIE_HAS_CUDA)

void check_cuda(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) return;
  throw VieError(ErrorCode::Internal, std::string(operation) + " failed: " + cudaGetErrorString(status));
}

#endif

}  // namespace

#if defined(VIE_HAS_CUDA)

struct CudaState {
  int device_id = 0;
  // Phase 14A: the stream is an owning RAII object. Its destructor drains and
  // destroys the stream, so a context cannot be torn down while work is still
  // queued on it.
  CudaStream stream;

  cudaStream_t handle() const { return static_cast<cudaStream_t>(stream.native_handle()); }
};

namespace {

void release_cuda(std::byte* data, int device_id, std::size_t, void*) noexcept {
  if (data == nullptr) return;
  cudaSetDevice(device_id);
  cudaFree(data);
}

// Stream-ordered release for allocate_cuda_async storage. The storage keeps
// the CudaState alive until this call returns, so the stream handle is valid.
void release_cuda_async(std::byte* data, int device_id, std::size_t, void* context) noexcept {
  if (data == nullptr) return;
  cudaSetDevice(device_id);
  auto* state = static_cast<CudaState*>(context);
  if (state != nullptr) {
    const cudaStream_t stream = state->handle();
    if (stream != nullptr && cudaFreeAsync(data, stream) == cudaSuccess) return;
    // A failed async free must not leak silently. Clear the error and fall
    // back to the synchronous free (cudaFree on pool memory is rejected, but
    // this path is only reachable after an invalid stream/pool state).
    cudaGetLastError();
  }
  cudaFree(data);
}

}  // namespace

std::shared_ptr<CudaState> make_cuda_state(int device_id) {
  int count = 0;
  check_cuda(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
  if (device_id < 0 || device_id >= count) {
    throw VieError(ErrorCode::InvalidArgument,
                   "CUDA device id " + std::to_string(device_id) + " is invalid; device count is " +
                       std::to_string(count));
  }
  check_cuda(cudaSetDevice(device_id), "cudaSetDevice");
  auto state = std::make_shared<CudaState>();
  state->device_id = device_id;
  state->stream = CudaStream::create();
  return state;
}

void synchronize_cuda_state(const CudaState& state) {
  check_cuda(cudaSetDevice(state.device_id), "cudaSetDevice");
  state.stream.synchronize();
  check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}

const CudaStream& cuda_state_stream(const CudaState& state) { return state.stream; }

std::shared_ptr<TensorStorage> TensorStorage::allocate_cuda(int device_id, std::size_t bytes,
                                                            CudaState* state) {
  if (device_id < 0) {
    throw VieError(ErrorCode::InvalidArgument, "device id must be >= 0");
  }
  check_cuda(cudaSetDevice(device_id), "cudaSetDevice");
  std::byte* data = nullptr;
  if (bytes == 0) {
    return std::shared_ptr<TensorStorage>(
        new TensorStorage(nullptr, 0, DeviceType::Cuda, device_id, release_cuda));
  }
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&data), bytes), "cudaMalloc");
  const cudaStream_t stream = state == nullptr ? nullptr : state->handle();
  const cudaError_t cleared =
      state == nullptr ? cudaMemset(data, 0, bytes) : cudaMemsetAsync(data, 0, bytes, stream);
  if (cleared != cudaSuccess) {
    cudaFree(data);
    check_cuda(cleared, "cudaMemset");
  }
  if (state != nullptr) {
    const cudaError_t synced = cudaStreamSynchronize(stream);
    if (synced != cudaSuccess) {
      cudaFree(data);
      check_cuda(synced, "cudaStreamSynchronize");
    }
  }
  try {
    return std::shared_ptr<TensorStorage>(
        new TensorStorage(data, bytes, DeviceType::Cuda, device_id, release_cuda));
  } catch (...) {
    cudaFree(data);
    throw;
  }
}

std::shared_ptr<TensorStorage> TensorStorage::allocate_cuda_async(
    int device_id, std::size_t bytes, std::shared_ptr<CudaState> state) {
  if (device_id < 0) {
    throw VieError(ErrorCode::InvalidArgument, "device id must be >= 0");
  }
  if (state == nullptr) {
    throw VieError(ErrorCode::Unsupported,
                   "stream-ordered CUDA allocation requires a CUDA execution context");
  }
  check_cuda(cudaSetDevice(device_id), "cudaSetDevice");
  // Read the raw pointer before moving the shared_ptr into the storage: the
  // argument evaluation order of a constructor call is unspecified, so
  // state.get() must not race with std::move(state).
  CudaState* raw_state = state.get();
  if (bytes == 0) {
    return std::shared_ptr<TensorStorage>(new TensorStorage(
        nullptr, 0, DeviceType::Cuda, device_id, release_cuda_async, raw_state,
        std::move(state)));
  }
  const cudaStream_t stream = raw_state->handle();
  if (stream == nullptr) {
    throw VieError(ErrorCode::Unsupported,
                   "stream-ordered CUDA allocation requires a valid stream");
  }
  void* data = nullptr;
  check_cuda(cudaMallocAsync(&data, bytes, stream), "cudaMallocAsync");
  try {
    return std::shared_ptr<TensorStorage>(new TensorStorage(
        static_cast<std::byte*>(data), bytes, DeviceType::Cuda, device_id, release_cuda_async,
        raw_state, std::move(state)));
  } catch (...) {
    cudaFreeAsync(data, stream);
    throw;
  }
}

void copy_device_memory(CudaState* state, DeviceType src_device, int src_id, const std::byte* src,
                        DeviceType dst_device, int dst_id, std::byte* dst, std::size_t bytes) {
  if (bytes == 0) return;
  if (src == nullptr || dst == nullptr) {
    throw VieError(ErrorCode::InvalidArgument, "copy from " + device_text(src_device, src_id) +
                                                   " to " + device_text(dst_device, dst_id) +
                                                   " failed: null buffer");
  }
  if (src_device == DeviceType::Cuda && dst_device == DeviceType::Cuda && src_id != dst_id) {
    throw VieError(ErrorCode::Unsupported, "copy from " + device_text(src_device, src_id) + " to " +
                                               device_text(dst_device, dst_id) +
                                               " is not supported");
  }
  const int device_id = src_device == DeviceType::Cuda ? src_id : dst_id;
  cudaMemcpyKind kind = cudaMemcpyHostToHost;
  if (src_device == DeviceType::Cpu && dst_device == DeviceType::Cuda) {
    kind = cudaMemcpyHostToDevice;
  } else if (src_device == DeviceType::Cuda && dst_device == DeviceType::Cpu) {
    kind = cudaMemcpyDeviceToHost;
  } else if (src_device == DeviceType::Cuda && dst_device == DeviceType::Cuda) {
    kind = cudaMemcpyDeviceToDevice;
  } else {
    throw VieError(ErrorCode::InvalidArgument, "copy from " + device_text(src_device, src_id) +
                                                   " to " + device_text(dst_device, dst_id) +
                                                   " failed: host copies do not use the CUDA runtime");
  }
  try {
    check_cuda(cudaSetDevice(device_id), "cudaSetDevice");
    if (state == nullptr) {
      check_cuda(cudaMemcpy(dst, src, bytes, kind), "cudaMemcpy");
      return;
    }
    check_cuda(cudaMemcpyAsync(dst, src, bytes, kind, state->handle()), "cudaMemcpyAsync");
    check_cuda(cudaStreamSynchronize(state->handle()), "cudaStreamSynchronize");
  } catch (const VieError& error) {
    throw VieError(error.code(), "copy from " + device_text(src_device, src_id) + " to " +
                                     device_text(dst_device, dst_id) + " failed: " + error.what());
  }
}

#else

struct CudaState {};

std::shared_ptr<CudaState> make_cuda_state(int) {
  throw VieError(ErrorCode::Unsupported, "CUDA device context is not available in this build");
}

void synchronize_cuda_state(const CudaState&) {
  throw VieError(ErrorCode::Unsupported, "CUDA synchronize is not available in this build");
}

const CudaStream& cuda_state_stream(const CudaState&) {
  throw VieError(ErrorCode::Unsupported, "CUDA streams are not available in this build");
}

std::shared_ptr<TensorStorage> TensorStorage::allocate_cuda(int, std::size_t, CudaState*) {
  throw VieError(ErrorCode::Unsupported, "CUDA tensor allocation is not available in this build");
}

std::shared_ptr<TensorStorage> TensorStorage::allocate_cuda_async(int, std::size_t,
                                                                  std::shared_ptr<CudaState>) {
  throw VieError(ErrorCode::Unsupported, "CUDA tensor allocation is not available in this build");
}

void copy_device_memory(CudaState*, DeviceType src_device, int src_id, const std::byte*,
                        DeviceType dst_device, int dst_id, std::byte*, std::size_t) {
  throw VieError(ErrorCode::Unsupported, "copy from " + device_text(src_device, src_id) + " to " +
                                             device_text(dst_device, dst_id) +
                                             " is not available in this build");
}

#endif

}  // namespace vie
