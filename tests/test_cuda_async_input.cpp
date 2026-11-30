// Phase 14A: CUDA-only half of the async input ownership matrix.
//
// Every transfer here is verified against the exact source bytes (including
// CHW planes and row padding), completion is observed through events / an
// explicit polling loop, and destruction is measured against a device-side
// delay kernel rather than a host sleep.

#include "test_util.hpp"

#include "vie/core/cuda_resources.hpp"
#include "vie/core/device_context.hpp"
#include "vie/core/tensor.hpp"
#include "vie/runtime/cuda_async_input.hpp"
#include "vie/runtime/cuda_input_staging.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <thread>
#include <tuple>
#include <vector>

extern "C" cudaError_t vie_test_launch_delay(cudaStream_t stream, unsigned long long cycles);

namespace vie {
namespace {

void cuda_check(cudaError_t status) { EXPECT_EQ(status, cudaSuccess) << cudaGetErrorString(status); }

std::uint8_t pixel(int x, int y, int channel) {
  return static_cast<std::uint8_t>((x * 31 + y * 17 + channel * 7 + 3) & 0xFF);
}

// Builds an HWC or CHW source buffer with the exact span cuda_stage_byte_count()
// reports. Padding bytes stay 0xEE so a copy that skips planes or truncates rows
// is visible in the readback.
std::vector<std::uint8_t> make_pattern(int width, int height, int channels, ImageLayout layout,
                                       std::size_t row_stride) {
  const std::size_t plane =
      row_stride * static_cast<std::size_t>(height);
  const std::size_t total =
      layout == ImageLayout::Chw ? plane * static_cast<std::size_t>(channels) : plane;
  std::vector<std::uint8_t> bytes(total, 0xEEu);
  if (layout == ImageLayout::Hwc) {
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        for (int c = 0; c < channels; ++c) {
          bytes[static_cast<std::size_t>(y) * row_stride +
                static_cast<std::size_t>(x) * static_cast<std::size_t>(channels) +
                static_cast<std::size_t>(c)] = pixel(x, y, c);
        }
      }
    }
  } else {
    for (int p = 0; p < channels; ++p) {
      for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
          bytes[static_cast<std::size_t>(p) * plane + static_cast<std::size_t>(y) * row_stride +
                static_cast<std::size_t>(x)] = pixel(x, y, p);
        }
      }
    }
  }
  return bytes;
}

ImageInput image_from(const std::vector<std::uint8_t>& bytes, int width, int height, int channels,
                      ImageLayout layout, std::size_t row_stride) {
  ImageInput image;
  image.data = bytes.data();
  image.width = width;
  image.height = height;
  image.channels = channels;
  image.layout = layout;
  image.dtype = DataType::Uint8;
  image.row_stride_bytes = row_stride;
  image.device = DeviceType::Cpu;
  return image;
}

std::vector<std::uint8_t> readback(const ImageInput& image, std::size_t bytes) {
  std::vector<std::uint8_t> output(bytes);
  cuda_check(cudaMemcpy(output.data(), image.data, bytes, cudaMemcpyDeviceToHost));
  return output;
}

}  // namespace

TEST(CudaAsyncInput, StagesHwcSynchronously) {
  constexpr int kWidth = 7;
  constexpr int kHeight = 5;
  constexpr int kChannels = 3;
  const std::size_t stride = static_cast<std::size_t>(kWidth) * kChannels;
  const std::vector<std::uint8_t> source =
      make_pattern(kWidth, kHeight, kChannels, ImageLayout::Hwc, stride);
  const ImageInput image = image_from(source, kWidth, kHeight, kChannels, ImageLayout::Hwc, stride);

  const DeviceContext gpu(DeviceType::Cuda, 0);
  const CudaAsyncInput staged = CudaAsyncInput::stage(image, gpu);

  ASSERT_TRUE(staged.valid());
  EXPECT_EQ(staged.state(), CudaAsyncInputState::Ready);
  EXPECT_EQ(staged.device_bytes(), source.size());
  EXPECT_EQ(staged.image().device, DeviceType::Cuda);
  EXPECT_EQ(staged.image().device_id, 0);
  EXPECT_EQ(staged.image().width, kWidth);
  EXPECT_EQ(staged.image().height, kHeight);
  EXPECT_EQ(staged.image().channels, kChannels);
  EXPECT_EQ(staged.image().layout, ImageLayout::Hwc);
  EXPECT_EQ(staged.image().row_stride_bytes, stride);
  EXPECT_EQ(readback(staged.image(), source.size()), source);
}

TEST(CudaAsyncInput, StagesEveryChwPlaneIncludingPadding) {
  constexpr int kWidth = 5;
  constexpr int kHeight = 3;
  constexpr int kChannels = 3;
  constexpr std::size_t kStride = 8;  // > width, leaves per-row padding
  const std::vector<std::uint8_t> source =
      make_pattern(kWidth, kHeight, kChannels, ImageLayout::Chw, kStride);
  ASSERT_EQ(source.size(), kStride * kHeight * kChannels);
  const ImageInput image = image_from(source, kWidth, kHeight, kChannels, ImageLayout::Chw, kStride);

  const DeviceContext gpu(DeviceType::Cuda, 0);
  const CudaAsyncInput staged = CudaAsyncInput::stage(image, gpu);

  ASSERT_TRUE(staged.valid());
  EXPECT_EQ(staged.device_bytes(), source.size());
  EXPECT_EQ(staged.image().layout, ImageLayout::Chw);
  EXPECT_EQ(staged.image().row_stride_bytes, kStride);
  // The previous staging path sized exactly one plane, so channels 1 and 2
  // were never uploaded.
  EXPECT_EQ(readback(staged.image(), source.size()), source);
}

TEST(CudaAsyncInput, CudaInputBufferFacadeUploadsChw) {
  constexpr int kWidth = 5;
  constexpr int kHeight = 3;
  constexpr int kChannels = 3;
  constexpr std::size_t kStride = 8;
  const std::vector<std::uint8_t> source =
      make_pattern(kWidth, kHeight, kChannels, ImageLayout::Chw, kStride);
  const ImageInput image = image_from(source, kWidth, kHeight, kChannels, ImageLayout::Chw, kStride);
  const DeviceContext gpu(DeviceType::Cuda, 0);

  const CudaInputBuffer buffer = CudaInputBuffer::stage(image, gpu);
  ASSERT_TRUE(buffer.valid());
  EXPECT_EQ(buffer.device_bytes(), source.size());
  EXPECT_EQ(buffer.image().device, DeviceType::Cuda);
  EXPECT_EQ(readback(buffer.image(), source.size()), source);
}

TEST(CudaAsyncInput, AsyncStagePollsUntilReadyThenWaitsIdempotently) {
  constexpr int kWidth = 13;
  constexpr int kHeight = 9;
  constexpr int kChannels = 3;
  const std::size_t stride = static_cast<std::size_t>(kWidth) * kChannels;
  const std::vector<std::uint8_t> source =
      make_pattern(kWidth, kHeight, kChannels, ImageLayout::Hwc, stride);
  const ImageInput image = image_from(source, kWidth, kHeight, kChannels, ImageLayout::Hwc, stride);
  const DeviceContext gpu(DeviceType::Cuda, 0);

  const CudaAsyncInput staged = [&] {
    CudaAsyncInput input = CudaAsyncInput::stage_async(image, gpu);
    // The copy is queued, not completed, when stage_async returns.
    EXPECT_EQ(input.state(), CudaAsyncInputState::CopyInProgress);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!input.ready()) {
      if (std::chrono::steady_clock::now() >= deadline) {
        ADD_FAILURE() << "H2D never completed";
        return input;
      }
      std::this_thread::yield();
    }
    EXPECT_EQ(input.state(), CudaAsyncInputState::Ready);
    input.wait();  // idempotent after Ready
    EXPECT_EQ(input.state(), CudaAsyncInputState::Ready);
    return input;
  }();

  EXPECT_EQ(readback(staged.image(), source.size()), source);
}

TEST(CudaAsyncInput, AsyncStageOwnsSourceBytes) {
  constexpr int kWidth = 11;
  constexpr int kHeight = 6;
  constexpr int kChannels = 1;
  const std::size_t stride = static_cast<std::size_t>(kWidth);
  std::vector<std::uint8_t> source =
      make_pattern(kWidth, kHeight, kChannels, ImageLayout::Hwc, stride);
  const std::vector<std::uint8_t> expected = source;
  const DeviceContext gpu(DeviceType::Cuda, 0);

  CudaAsyncInput staged;
  {
    const ImageInput image =
        image_from(source, kWidth, kHeight, kChannels, ImageLayout::Hwc, stride);
    staged = CudaAsyncInput::stage_async(image, gpu);
  }
  // The caller's buffer is no longer needed: the source was deep-copied before
  // stage_async returned.
  std::memset(source.data(), 0, source.size());
  source.clear();
  source.shrink_to_fit();

  staged.wait();
  EXPECT_EQ(readback(staged.image(), expected.size()), expected);
}

TEST(CudaAsyncInput, MoveTransfersTheSoleOwner) {
  constexpr int kWidth = 9;
  constexpr int kHeight = 4;
  constexpr int kChannels = 3;
  const std::size_t stride = static_cast<std::size_t>(kWidth) * kChannels;
  const std::vector<std::uint8_t> source =
      make_pattern(kWidth, kHeight, kChannels, ImageLayout::Hwc, stride);
  const ImageInput image = image_from(source, kWidth, kHeight, kChannels, ImageLayout::Hwc, stride);
  const DeviceContext gpu(DeviceType::Cuda, 0);

  CudaAsyncInput original = CudaAsyncInput::stage(image, gpu);
  const void* device_data = original.image().data;
  CudaAsyncInput moved(std::move(original));
  EXPECT_FALSE(original.valid());
  EXPECT_EQ(original.device_bytes(), 0u);
  EXPECT_TRUE(moved.valid());
  EXPECT_EQ(moved.image().data, device_data);
  EXPECT_EQ(readback(moved.image(), source.size()), source);
}

TEST(CudaAsyncInput, DestructorWaitsForInFlightH2d) {
  constexpr int kWidth = 32;
  constexpr int kHeight = 24;
  constexpr int kChannels = 3;
  const std::size_t stride = static_cast<std::size_t>(kWidth) * kChannels;
  const std::vector<std::uint8_t> source =
      make_pattern(kWidth, kHeight, kChannels, ImageLayout::Hwc, stride);
  const ImageInput image = image_from(source, kWidth, kHeight, kChannels, ImageLayout::Hwc, stride);
  const DeviceContext gpu(DeviceType::Cuda, 0);

  int clock_khz = 0;
  cuda_check(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));
  ASSERT_GT(clock_khz, 0);
  const auto cycles = static_cast<unsigned long long>(clock_khz) * 120ull;  // ~120 ms
  const auto stream = static_cast<cudaStream_t>(gpu.stream().native_handle());
  cuda_check(vie_test_launch_delay(stream, cycles));

  const auto start = std::chrono::steady_clock::now();
  {
    const CudaAsyncInput staged = CudaAsyncInput::stage_async(image, gpu);
    EXPECT_EQ(staged.state(), CudaAsyncInputState::CopyInProgress);
    // Destruction runs here: it must wait for the delay + H2D, not free the
    // pinned host buffer while the copy engine still reads it.
  }
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  EXPECT_GE(elapsed_ms, 60.0) << "destructor returned before the queued delay/H2D completed";
}

TEST(CudaAsyncInput, ConcurrentWaitsAreSafe) {
  constexpr int kWidth = 17;
  constexpr int kHeight = 11;
  constexpr int kChannels = 3;
  const std::size_t stride = static_cast<std::size_t>(kWidth) * kChannels;
  const std::vector<std::uint8_t> source =
      make_pattern(kWidth, kHeight, kChannels, ImageLayout::Hwc, stride);
  const ImageInput image = image_from(source, kWidth, kHeight, kChannels, ImageLayout::Hwc, stride);
  const DeviceContext gpu(DeviceType::Cuda, 0);
  CudaAsyncInput staged = CudaAsyncInput::stage_async(image, gpu);

  std::vector<std::thread> threads;
  for (int i = 0; i < 4; ++i) threads.emplace_back([&staged] { staged.wait(); });
  for (std::thread& thread : threads) thread.join();

  EXPECT_EQ(staged.state(), CudaAsyncInputState::Ready);
  EXPECT_EQ(readback(staged.image(), source.size()), source);
}

TEST(CudaAsyncInput, PinnedStagingIsReported) {
  constexpr int kWidth = 8;
  constexpr int kHeight = 8;
  constexpr int kChannels = 3;
  const std::size_t stride = static_cast<std::size_t>(kWidth) * kChannels;
  const std::vector<std::uint8_t> source =
      make_pattern(kWidth, kHeight, kChannels, ImageLayout::Hwc, stride);
  const ImageInput image = image_from(source, kWidth, kHeight, kChannels, ImageLayout::Hwc, stride);
  const DeviceContext gpu(DeviceType::Cuda, 0);
  const CudaAsyncInput staged = CudaAsyncInput::stage(image, gpu);
  if (!staged.pinned_host()) {
    GTEST_SKIP() << "cudaHostAlloc was refused; stage used the pageable fallback";
  }
  EXPECT_TRUE(staged.pinned_host());
}

TEST(CudaAsyncInput, RejectsMalformedAndDeviceSources) {
  const DeviceContext gpu(DeviceType::Cuda, 0);
  std::vector<std::uint8_t> storage(64, 1);
  ImageInput bad = image_from(storage, 0, 4, 3, ImageLayout::Hwc, 0);
  VIE_EXPECT_ERROR(ErrorCode::InvalidArgument, CudaAsyncInput::stage(bad, gpu));

  bad = image_from(storage, 4, 4, 3, ImageLayout::Hwc, 0);
  bad.data = nullptr;
  VIE_EXPECT_ERROR(ErrorCode::InvalidArgument, CudaAsyncInput::stage(bad, gpu));

  bad = image_from(storage, 4, 4, 3, ImageLayout::Hwc, 0);
  bad.device = DeviceType::Cuda;
  VIE_EXPECT_ERROR(ErrorCode::InvalidArgument, CudaAsyncInput::stage(bad, gpu));
}

TEST(CudaAsyncInput, StreamAndEventAreOwningRaai) {
  CudaStream stream = CudaStream::create();
  ASSERT_TRUE(stream.valid());
  CudaEvent event = CudaEvent::create(true);
  ASSERT_TRUE(event.valid());
  event.record(stream);
  const CudaEventQuery first = event.query();
  EXPECT_TRUE(first == CudaEventQuery::Complete || first == CudaEventQuery::NotReady);
  event.synchronize();
  EXPECT_EQ(event.query(), CudaEventQuery::Complete);

  CudaEvent start = CudaEvent::create(true);
  CudaEvent stop = CudaEvent::create(true);
  start.record(stream);
  auto handle = static_cast<cudaStream_t>(stream.native_handle());
  cuda_check(vie_test_launch_delay(handle, 2000000ull));  // a few ms, exact time not asserted
  stop.record(stream);
  stop.synchronize();
  EXPECT_GE(stop.elapsed_ms(start), 0.0);
}

TEST(CudaAsyncInput, TensorAllocateIsStreamOrderedAndReadable) {
  constexpr std::size_t kBytes = 4096;
  const DeviceContext gpu(DeviceType::Cuda, 0);
  Tensor tensor = Tensor::allocate(gpu, DataType::Uint8, {static_cast<std::int64_t>(kBytes)});
  ASSERT_TRUE(tensor.is_cuda());
  EXPECT_EQ(tensor.nbytes(), kBytes);
  auto stream = static_cast<cudaStream_t>(gpu.stream().native_handle());
  cuda_check(cudaMemsetAsync(tensor.device_data(), 0x5A, kBytes, stream));
  cuda_check(cudaStreamSynchronize(stream));

  std::vector<std::uint8_t> output(kBytes, 0);
  cuda_check(cudaMemcpy(output.data(), tensor.device_data(), kBytes, cudaMemcpyDeviceToHost));
  EXPECT_EQ(output.front(), 0x5A);
  EXPECT_EQ(output.back(), 0x5A);

  tensor = Tensor{};
  // The cudaFreeAsync was enqueued on the same stream; draining it must not
  // report a double free or an invalid device pointer.
  cuda_check(cudaStreamSynchronize(stream));
}

// Phase 14A Step 7: report the staging stages separately. The numbers are
// observational, not thresholds; the test only requires that every stage runs.
// "submit" is the stage_async call (host staging + allocation + enqueue) and
// "GPU wait" is wait() on the same input. There is no compute overlap in this
// path: stage() waits before returning and the runtime's CUDA branch is still
// synchronously staged. A "full request" number for CUDA inference is not
// reported because Runtime::submit() rejects CUDA inputs (Unsupported).
namespace {

std::tuple<double, double, double> summarize(std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  double sum = 0.0;
  for (double sample : samples) sum += sample;
  const double mean = sum / static_cast<double>(samples.size());
  const double median = samples[samples.size() / 2];
  const double p95 = samples[static_cast<std::size_t>(static_cast<double>(samples.size()) * 0.95)];
  return {mean, median, p95};
}

void report(const char* name, const std::vector<double>& samples) {
  const auto [mean, median, p95] = summarize(samples);
  std::cout << "[cuda_async_perf] " << name << " mean=" << mean << " ms median=" << median
            << " ms p95=" << p95 << " ms\n";
}

}  // namespace

TEST(CudaAsyncPerf, ReportsHostCopyH2dSubmitAndWait) {
  constexpr int kWidth = 640;
  constexpr int kHeight = 480;
  constexpr int kChannels = 3;
  constexpr int kWarmup = 5;
  constexpr int kRuns = 20;
  const std::size_t stride = static_cast<std::size_t>(kWidth) * kChannels;
  const std::vector<std::uint8_t> source =
      make_pattern(kWidth, kHeight, kChannels, ImageLayout::Hwc, stride);
  const std::size_t bytes = source.size();
  const ImageInput image = image_from(source, kWidth, kHeight, kChannels, ImageLayout::Hwc, stride);
  const DeviceContext gpu(DeviceType::Cuda, 0);
  const auto stream = static_cast<cudaStream_t>(gpu.stream().native_handle());

  for (int i = 0; i < kWarmup; ++i) {
    const CudaAsyncInput warm = CudaAsyncInput::stage(image, gpu);
    (void)warm;
  }

  std::vector<double> host_copy;
  host_copy.reserve(kRuns);
  for (int i = 0; i < kRuns; ++i) {
    const auto start = std::chrono::steady_clock::now();
    PinnedHostBuffer host = PinnedHostBuffer::allocate(bytes);
    std::memcpy(host.data(), source.data(), bytes);
    host_copy.push_back(
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
            .count());
  }
  report("host_copy(pinned alloc+memcpy)", host_copy);

  std::vector<double> h2d;
  h2d.reserve(kRuns);
  for (int i = 0; i < kRuns; ++i) {
    PinnedHostBuffer host = PinnedHostBuffer::allocate(bytes);
    std::memcpy(host.data(), source.data(), bytes);
    Tensor device = Tensor::allocate(gpu, DataType::Uint8, {static_cast<std::int64_t>(bytes)});
    CudaEvent begin = CudaEvent::create(true);
    CudaEvent end = CudaEvent::create(true);
    begin.record(gpu.stream());
    cuda_check(cudaMemcpyAsync(device.device_data(), host.data(), bytes, cudaMemcpyHostToDevice,
                               stream));
    end.record(gpu.stream());
    end.synchronize();
    h2d.push_back(end.elapsed_ms(begin));
  }
  report("h2d(event-timed)", h2d);

  std::vector<double> submit;
  std::vector<double> wait;
  submit.reserve(kRuns);
  wait.reserve(kRuns);
  for (int i = 0; i < kRuns; ++i) {
    const auto submit_start = std::chrono::steady_clock::now();
    CudaAsyncInput input = CudaAsyncInput::stage_async(image, gpu);
    submit.push_back(
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - submit_start)
            .count());
    const auto wait_start = std::chrono::steady_clock::now();
    input.wait();
    wait.push_back(
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wait_start)
            .count());
  }
  report("submit(stage_async call)", submit);
  report("gpu_wait(wait after submit)", wait);

  std::vector<double> full;
  full.reserve(kRuns);
  for (int i = 0; i < kRuns; ++i) {
    const auto start = std::chrono::steady_clock::now();
    const CudaAsyncInput input = CudaAsyncInput::stage(image, gpu);
    (void)input;
    full.push_back(
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
            .count());
  }
  report("full_stage(host copy + H2D + wait)", full);
}

}  // namespace vie
