// Phase 14A test support: a bounded GPU delay used to prove that destroying a
// CudaAsyncInput with an in-flight H2D waits for that transfer instead of
// freeing its host staging buffer underneath the copy engine.
//
// The delay is a device-side busy wait on clock64(); the host passes an exact
// cycle budget derived from cudaDevAttrClockRate, so the test does not infer
// completion from a sleep. It runs on the caller's stream, which is also the
// stream the H2D is queued on.

#include <cuda_runtime.h>

namespace {

__global__ void vie_test_delay_kernel(unsigned long long cycles) {
  const unsigned long long start = clock64();
  while (clock64() - start < cycles) {
  }
}

}  // namespace

extern "C" cudaError_t vie_test_launch_delay(cudaStream_t stream, unsigned long long cycles) {
  vie_test_delay_kernel<<<1, 1, 0, stream>>>(cycles);
  return cudaGetLastError();
}
