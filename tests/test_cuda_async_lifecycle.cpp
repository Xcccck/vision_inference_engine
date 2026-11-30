// Phase 14A: CUDA async input ownership and lifecycle, CPU-testable half.
//
// These tests run in every build (A/B/C/D): the lifecycle state machine,
// empty-object contracts, rejection paths, and the CUDA-free HWC/CHW staging
// size rules. The GPU transfer / event / destructor-wait half lives in
// tests/test_cuda_async_input.cpp and is compiled only with CUDA.

#include "test_util.hpp"

#include "vie/runtime/cuda_async_input.hpp"
#include "vie/runtime/cuda_input_staging.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <limits>
#include <thread>
#include <type_traits>
#include <vector>

namespace vie {
namespace {

ImageInput cpu_image(std::vector<std::uint8_t>& storage, int width, int height, int channels,
                     ImageLayout layout, std::size_t row_stride) {
  storage.assign(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) *
                     static_cast<std::size_t>(channels),
                 0x7Eu);
  ImageInput image;
  image.data = storage.data();
  image.width = width;
  image.height = height;
  image.channels = channels;
  image.layout = layout;
  image.dtype = DataType::Uint8;
  image.row_stride_bytes = row_stride;
  image.device = DeviceType::Cpu;
  return image;
}

// ------------------------------------------------------------------
// State machine: legal edges, illegal edges, failure, concurrency.
// ------------------------------------------------------------------

TEST(CudaAsyncLifecycle, StateMachineWalksLegalPath) {
  CudaAsyncStateMachine machine;
  EXPECT_EQ(machine.state(), CudaAsyncInputState::Created);
  EXPECT_FALSE(machine.is_terminal());

  EXPECT_TRUE(machine.transition(CudaAsyncInputState::Created, CudaAsyncInputState::Validated));
  EXPECT_TRUE(machine.transition(CudaAsyncInputState::Validated,
                                 CudaAsyncInputState::CopyInProgress));
  EXPECT_TRUE(machine.transition(CudaAsyncInputState::CopyInProgress,
                                 CudaAsyncInputState::Ready));
  EXPECT_TRUE(machine.transition(CudaAsyncInputState::Ready, CudaAsyncInputState::Released));
  EXPECT_EQ(machine.state(), CudaAsyncInputState::Released);
  EXPECT_TRUE(machine.is_terminal());
}

TEST(CudaAsyncLifecycle, StateMachineWalksFailurePath) {
  CudaAsyncStateMachine machine(CudaAsyncInputState::CopyInProgress);
  EXPECT_TRUE(machine.transition(CudaAsyncInputState::CopyInProgress,
                                 CudaAsyncInputState::Failed));
  EXPECT_FALSE(machine.is_terminal());
  EXPECT_TRUE(machine.transition(CudaAsyncInputState::Failed, CudaAsyncInputState::Released));
  EXPECT_TRUE(machine.is_terminal());
}

TEST(CudaAsyncLifecycle, StateMachineRejectsSkippedEdges) {
  CudaAsyncStateMachine machine;
  // Created -> Ready skips validation and the copy itself.
  EXPECT_FALSE(machine.transition(CudaAsyncInputState::Created, CudaAsyncInputState::Ready));
  EXPECT_EQ(machine.state(), CudaAsyncInputState::Created);
  // A Released machine never moves again.
  CudaAsyncStateMachine released(CudaAsyncInputState::Released);
  EXPECT_FALSE(released.transition(CudaAsyncInputState::Released, CudaAsyncInputState::Failed));
  EXPECT_FALSE(released.transition(CudaAsyncInputState::Released, CudaAsyncInputState::Created));
  // A self edge is not a transition.
  CudaAsyncStateMachine validated(CudaAsyncInputState::Validated);
  EXPECT_FALSE(validated.transition(CudaAsyncInputState::Validated,
                                    CudaAsyncInputState::Validated));
  // Ready cannot go back to CopyInProgress (no resurrection or retry).
  CudaAsyncStateMachine ready(CudaAsyncInputState::Ready);
  EXPECT_FALSE(ready.transition(CudaAsyncInputState::Ready, CudaAsyncInputState::CopyInProgress));
}

TEST(CudaAsyncLifecycle, StateMachineTransitionIsCompareAndSwap) {
  CudaAsyncStateMachine machine(CudaAsyncInputState::Validated);
  // Wrong expected state: nothing changes even though Validated -> CopyInProgress
  // is a legal edge.
  EXPECT_FALSE(machine.transition(CudaAsyncInputState::Created,
                                  CudaAsyncInputState::CopyInProgress));
  EXPECT_EQ(machine.state(), CudaAsyncInputState::Validated);
}

TEST(CudaAsyncLifecycle, StateMachineAllowsOnlyOneConcurrentWinner) {
  CudaAsyncStateMachine machine(CudaAsyncInputState::Validated);
  constexpr int kThreads = 8;
  std::atomic<int> winners{0};
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int i = 0; i < kThreads; ++i) {
    threads.emplace_back([&machine, &winners] {
      if (machine.transition(CudaAsyncInputState::Validated,
                             CudaAsyncInputState::CopyInProgress)) {
        winners.fetch_add(1);
      }
    });
  }
  for (std::thread& thread : threads) thread.join();
  EXPECT_EQ(winners.load(), 1);
  EXPECT_EQ(machine.state(), CudaAsyncInputState::CopyInProgress);
}

TEST(CudaAsyncLifecycle, StateNamesAreStable) {
  EXPECT_STREQ(to_string(CudaAsyncInputState::Created), "Created");
  EXPECT_STREQ(to_string(CudaAsyncInputState::Validated), "Validated");
  EXPECT_STREQ(to_string(CudaAsyncInputState::CopyInProgress), "CopyInProgress");
  EXPECT_STREQ(to_string(CudaAsyncInputState::Ready), "Ready");
  EXPECT_STREQ(to_string(CudaAsyncInputState::Failed), "Failed");
  EXPECT_STREQ(to_string(CudaAsyncInputState::Released), "Released");
}

// ------------------------------------------------------------------
// Empty object: no resource, no silent success.
// ------------------------------------------------------------------

TEST(CudaAsyncLifecycle, EmptyInputIsInvalidAndReportsNoResource) {
  static_assert(!std::is_copy_constructible<CudaAsyncInput>::value, "must not be copyable");
  static_assert(!std::is_copy_assignable<CudaAsyncInput>::value, "must not be copy-assignable");
  static_assert(std::is_move_constructible<CudaAsyncInput>::value, "must be move-constructible");
  static_assert(std::is_move_assignable<CudaAsyncInput>::value, "must be move-assignable");

  CudaAsyncInput input;
  EXPECT_FALSE(input.valid());
  EXPECT_EQ(input.device_bytes(), 0u);
  EXPECT_FALSE(input.pinned_host());
  EXPECT_EQ(input.state(), CudaAsyncInputState::Released);
  EXPECT_EQ(input.image().data, nullptr);
  VIE_EXPECT_ERROR(ErrorCode::InvalidArgument, input.wait());
  VIE_EXPECT_ERROR(ErrorCode::InvalidArgument, input.ready());
}

// ------------------------------------------------------------------
// Rejection happens before any allocation.
// ------------------------------------------------------------------

TEST(CudaAsyncLifecycle, StageRejectsCpuTarget) {
  std::vector<std::uint8_t> storage;
  ImageInput image = cpu_image(storage, 4, 4, 3, ImageLayout::Hwc, 0);
  const DeviceContext cpu;
  VIE_EXPECT_ERROR(ErrorCode::InvalidArgument, CudaAsyncInput::stage(image, cpu));
  VIE_EXPECT_ERROR(ErrorCode::InvalidArgument, CudaAsyncInput::stage_async(image, cpu));
  // CudaInputBuffer keeps the same contract.
  VIE_EXPECT_ERROR(ErrorCode::InvalidArgument, CudaInputBuffer::stage(image, cpu));
}

TEST(CudaAsyncLifecycle, StageRejectsDeviceSource) {
  std::vector<std::uint8_t> storage;
  ImageInput image = cpu_image(storage, 4, 4, 3, ImageLayout::Hwc, 0);
  image.device = DeviceType::Cuda;
  image.device_id = 0;
  const DeviceContext cpu;
  VIE_EXPECT_ERROR(ErrorCode::InvalidArgument, CudaAsyncInput::stage(image, cpu));
}

TEST(CudaAsyncLifecycle, CpuContextHasNoCudaStream) {
  const DeviceContext cpu;
  VIE_EXPECT_ERROR(ErrorCode::Unsupported, cpu.stream());
}

// ------------------------------------------------------------------
// HWC / CHW transfer span rules.
// ------------------------------------------------------------------

TEST(CudaAsyncLifecycle, HwcSpanIsRowTimesHeight) {
  std::vector<std::uint8_t> storage;
  ImageInput image = cpu_image(storage, 64, 32, 3, ImageLayout::Hwc, 0);
  EXPECT_EQ(cuda_stage_row_bytes(image), 64u * 3u);
  EXPECT_EQ(cuda_stage_byte_count(image), 64u * 3u * 32u);
}

TEST(CudaAsyncLifecycle, HwcExplicitStrideIsHonored) {
  std::vector<std::uint8_t> storage;
  ImageInput image = cpu_image(storage, 64, 32, 3, ImageLayout::Hwc, 256);
  EXPECT_EQ(cuda_stage_row_bytes(image), 256u);
  EXPECT_EQ(cuda_stage_byte_count(image), 256u * 32u);
}

TEST(CudaAsyncLifecycle, ChwSpanMultipliesContiguousPlanes) {
  std::vector<std::uint8_t> storage;
  ImageInput image = cpu_image(storage, 5, 3, 3, ImageLayout::Chw, 8);
  EXPECT_EQ(cuda_stage_row_bytes(image), 8u);
  // Three planes, each row_bytes*height: the previous implementation returned
  // only one plane here and truncated every channel after the first.
  EXPECT_EQ(cuda_stage_byte_count(image), 8u * 3u * 3u);
}

TEST(CudaAsyncLifecycle, ChwZeroStrideIsPackedPlaneRows) {
  std::vector<std::uint8_t> storage;
  ImageInput image = cpu_image(storage, 5, 3, 3, ImageLayout::Chw, 0);
  EXPECT_EQ(cuda_stage_row_bytes(image), 5u);
  EXPECT_EQ(cuda_stage_byte_count(image), 5u * 3u * 3u);
}

TEST(CudaAsyncLifecycle, ChwRejectsStrideSmallerThanPackedPlaneRow) {
  std::vector<std::uint8_t> storage;
  ImageInput image = cpu_image(storage, 5, 3, 3, ImageLayout::Chw, 4);
  VIE_EXPECT_ERROR(ErrorCode::InvalidArgument, cuda_stage_row_bytes(image));
  VIE_EXPECT_ERROR(ErrorCode::InvalidArgument, cuda_stage_byte_count(image));
}

TEST(CudaAsyncLifecycle, ChwByteCountOverflowIsReported) {
  std::vector<std::uint8_t> storage;
  ImageInput image = cpu_image(storage, 5, 3, 3, ImageLayout::Chw, 0);
  image.channels = 4096;
  image.row_stride_bytes = std::numeric_limits<std::size_t>::max() / 2;
  image.height = 2;
  VIE_EXPECT_ERROR(ErrorCode::InvalidArgument, cuda_stage_byte_count(image));
}

TEST(CudaAsyncLifecycle, MalformedGeometryIsRejected) {
  std::vector<std::uint8_t> storage;
  ImageInput image = cpu_image(storage, 0, 3, 3, ImageLayout::Hwc, 0);
  VIE_EXPECT_ERROR(ErrorCode::InvalidArgument, cuda_stage_byte_count(image));
  image = cpu_image(storage, 4, 3, 3, ImageLayout::Hwc, 0);
  image.dtype = DataType::Unknown;
  VIE_EXPECT_ERROR(ErrorCode::InvalidArgument, cuda_stage_byte_count(image));
  image = cpu_image(storage, 4, 3, 3, ImageLayout::Hwc, 0);
  image.data = nullptr;
  VIE_EXPECT_ERROR(ErrorCode::InvalidArgument, cuda_stage_byte_count(image));
}

}  // namespace
}  // namespace vie
