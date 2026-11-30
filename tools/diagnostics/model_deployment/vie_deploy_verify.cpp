// vie_deploy_verify (Phase 17): seven-task deployment verification.
//
// The tool runs a real image through the actual VIE pipeline and reports:
//   * session creation, inference and full-pipeline latency per mode,
//   * CPU, strict CUDA (no CPU EP fallback), and explicitly allowed
//     CUDA->CPU fallback as INDEPENDENT engine sessions,
//   * the decoded task payload (detections / instances / labels / oriented
//     boxes / poses / dense class map),
//   * ONNX Runtime provider placement from the session's own profile,
//   * a task-specific numerical comparison of each CUDA run against the CPU
//     reference (--mode all).
//
// The tool NEVER converts a model and NEVER mutates the input manifest. Exit
// codes name the failed stage; a report is still written on failure so tooling
// can classify it. A strict CUDA run with any CPU-placed compute node, or one
// whose placement cannot be confirmed, is never reported as PASS.

#include "vie/deploy/deployment_report.hpp"
#include "vie/engine/inference_engine.hpp"
#include "vie/model/manifest.hpp"
#include "vie/model/model_config.hpp"
#include "vie/preprocess/image_input.hpp"

#ifdef VIE_HAS_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#ifdef __linux__
#include <unistd.h>
#endif

namespace {

using vie::deploy::DeployExitCode;
using vie::deploy::DeployStatus;
using vie::deploy::DeploymentReport;
using vie::deploy::ExecutionInfo;
using vie::deploy::ExecutionMode;
using vie::deploy::TaskPayload;
using vie::deploy::ValidationInfo;

struct Args {
  std::string model;
  std::string manifest;
  std::string image;
  std::string task;
  std::string mode;
  std::string json_path;
  std::string profile_dir;
  vie::DeviceType legacy_device = vie::DeviceType::Cpu;
  bool legacy_device_set = false;
  bool legacy_strict = false;
  int warmup = 3;
  int repeat = 20;
};

void print_usage(const char* program) {
  std::cerr
      << "usage: " << program
      << " --model <onnx> --manifest <json> --image <ppm> [options]\n"
      << "\n"
      << "Runs one image through the real VIE engine and reports session creation,\n"
      << "task results, provider placement and full-pipeline latency. Does NOT\n"
      << "convert or modify any model.\n"
      << "\n"
      << "Options:\n"
      << "  --model PATH         ONNX model to load (required)\n"
      << "  --manifest PATH      ModelManifest JSON driving decode/preprocess (required)\n"
      << "  --image PATH         P6 PPM image (required)\n"
      << "  --task NAME          expected task: detection, instance_segmentation,\n"
      << "                       rtdetr_detection, classification, obb, pose,\n"
      << "                       semantic_segmentation (default: from the manifest)\n"
      << "  --mode MODE          cpu | strict-cuda | cuda-fallback | all\n"
      << "                       (default: cpu; all runs the three modes independently)\n"
      << "  --device cpu|cuda    legacy mapping when --mode is absent\n"
      << "  --strict             legacy mapping: with --device cuda selects strict-cuda\n"
      << "  --warmup N           untimed warmup calls per mode (default: 3)\n"
      << "  --repeat N           timed calls per mode (default: 20)\n"
      << "  --profile-dir DIR    ORT profile output directory for CUDA modes\n"
      << "  --json PATH          write the report to PATH (default: stdout);\n"
      << "  --report PATH        alias of --json\n";
}

bool parse_args(int argc, char** argv, Args& args, std::string& error) {
  for (int index = 1; index < argc; ++index) {
    const std::string option = argv[index];
    auto need = [&](const char* name) -> std::string {
      if (index + 1 >= argc) {
        error = std::string(name) + " requires a value";
        return {};
      }
      return argv[++index];
    };
    if (option == "--help" || option == "-h") {
      print_usage(argv[0]);
      std::exit(0);
    } else if (option == "--model") {
      args.model = need("--model");
    } else if (option == "--manifest") {
      args.manifest = need("--manifest");
    } else if (option == "--image") {
      args.image = need("--image");
    } else if (option == "--task") {
      args.task = need("--task");
    } else if (option == "--mode") {
      args.mode = need("--mode");
    } else if (option == "--json" || option == "--report") {
      args.json_path = need("--json");
    } else if (option == "--profile-dir") {
      args.profile_dir = need("--profile-dir");
    } else if (option == "--device") {
      const std::string device = need("--device");
      if (device == "cpu") args.legacy_device = vie::DeviceType::Cpu;
      else if (device == "cuda") args.legacy_device = vie::DeviceType::Cuda;
      else {
        error = "--device must be cpu or cuda";
        return false;
      }
      args.legacy_device_set = true;
    } else if (option == "--strict") {
      args.legacy_strict = true;
    } else if (option == "--warmup") {
      args.warmup = std::atoi(need("--warmup").c_str());
    } else if (option == "--repeat") {
      args.repeat = std::atoi(need("--repeat").c_str());
    } else {
      error = "unknown argument: " + option;
      return false;
    }
    if (!error.empty()) return false;
  }
  if (args.model.empty() || args.manifest.empty() || args.image.empty()) {
    error = "--model, --manifest and --image are required";
    return false;
  }
  if (!args.mode.empty() && (args.legacy_device_set || args.legacy_strict)) {
    error = "--mode cannot be combined with --device/--strict";
    return false;
  }
  if (args.mode.empty()) {
    if (args.legacy_device == vie::DeviceType::Cuda) {
      args.mode = args.legacy_strict ? "strict-cuda" : "cuda-fallback";
    } else {
      args.mode = "cpu";
    }
  }
  if (args.warmup < 0) args.warmup = 0;
  if (args.repeat < 1) args.repeat = 1;
  return true;
}

std::vector<ExecutionMode> requested_modes(const std::string& mode, std::string& error) {
  if (mode == "cpu") return {ExecutionMode::Cpu};
  if (mode == "strict-cuda" || mode == "strict_cuda") return {ExecutionMode::StrictCuda};
  if (mode == "cuda-fallback" || mode == "cuda_fallback" || mode == "cuda-cpu-fallback" ||
      mode == "cuda_cpu_fallback") {
    return {ExecutionMode::CudaCpuFallback};
  }
  if (mode == "all") {
    return {ExecutionMode::Cpu, ExecutionMode::StrictCuda, ExecutionMode::CudaCpuFallback};
  }
  error = "--mode must be cpu, strict-cuda, cuda-fallback or all";
  return {};
}

std::string utc_now() {
  const std::time_t now = std::time(nullptr);
  std::tm parts{};
#ifdef _WIN32
  gmtime_s(&parts, &now);
#else
  gmtime_r(&now, &parts);
#endif
  char buffer[32];
  std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &parts);
  return buffer;
}

struct LoadedImage {
  std::vector<std::uint8_t> pixels;
  vie::ImageInput image;
  bool ok = false;
};

LoadedImage load_ppm(const std::string& path) {
  LoadedImage loaded;
  std::ifstream file(path, std::ios::binary);
  if (!file) return loaded;
  std::string magic;
  int width = 0;
  int height = 0;
  int max_value = 0;
  file >> magic >> width >> height >> max_value;
  if (magic != "P6" || width <= 0 || height <= 0 || max_value <= 0) return loaded;
  file.get();
  loaded.pixels.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3);
  file.read(reinterpret_cast<char*>(loaded.pixels.data()),
            static_cast<std::streamsize>(loaded.pixels.size()));
  if (!file) return loaded;
  loaded.image.data = loaded.pixels.data();
  loaded.image.width = width;
  loaded.image.height = height;
  loaded.image.channels = 3;
  loaded.image.color = vie::ColorOrder::Rgb;
  loaded.image.layout = vie::ImageLayout::Hwc;
  loaded.image.dtype = vie::DataType::Uint8;
  loaded.image.device = vie::DeviceType::Cpu;
  loaded.ok = true;
  return loaded;
}

double percentile(const std::vector<double>& sorted, double quantile) {
  if (sorted.empty()) return 0.0;
  if (sorted.size() == 1) return sorted.front();
  const double rank = quantile * (static_cast<double>(sorted.size()) - 1.0);
  const std::size_t lower = static_cast<std::size_t>(std::floor(rank));
  const std::size_t upper = std::min(lower + 1, sorted.size() - 1);
  const double fraction = rank - static_cast<double>(lower);
  return sorted[lower] * (1.0 - fraction) + sorted[upper] * fraction;
}

vie::deploy::LatencyStats latency_stats(const std::vector<double>& samples) {
  vie::deploy::LatencyStats stats;
  if (samples.empty()) return stats;
  std::vector<double> sorted = samples;
  std::sort(sorted.begin(), sorted.end());
  stats.rounds = static_cast<int>(samples.size());
  stats.mean_ms = std::accumulate(samples.begin(), samples.end(), 0.0) /
                  static_cast<double>(samples.size());
  stats.p50_ms = percentile(sorted, 0.50);
  stats.p95_ms = percentile(sorted, 0.95);
  stats.max_ms = sorted.back();
  return stats;
}

std::string lower_copy(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(),
                 [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
  return text;
}

std::string classify_session_error(const std::string& error) {
  const std::string lower = lower_copy(error);
  if (lower.find("cpu ep") != std::string::npos && lower.find("disabled") != std::string::npos) {
    return "cuda_ep_unsupported_op_would_fallback_to_cpu";
  }
  if (lower.find("unsupported") != std::string::npos) return "cuda_ep_unsupported_op";
  return "session_create_failed";
}

bool parse_requested_task(const std::string& name, vie::TaskType& task, std::string& protocol,
                          std::string& error) {
  protocol.clear();
  if (name == "detection") {
    task = vie::TaskType::Detection;
    protocol = "yolov8_detect_raw";
  } else if (name == "rtdetr" || name == "rtdetr_detection") {
    task = vie::TaskType::Detection;
    protocol = "rtdetr_detection_raw";
  } else if (name == "segmentation" || name == "instance_segmentation") {
    task = vie::TaskType::Segmentation;
    protocol = "yolov8_seg_raw";
  } else if (name == "classification") {
    task = vie::TaskType::Classification;
    protocol = "classification_logits_raw";
  } else if (name == "obb") {
    task = vie::TaskType::Obb;
    protocol = "yolov8_obb_raw";
  } else if (name == "pose") {
    task = vie::TaskType::Pose;
    protocol = "yolov8_pose_raw";
  } else if (name == "semantic_segmentation" || name == "semantic") {
    task = vie::TaskType::SemanticSegmentation;
    protocol = "deeplabv3_semantic_seg_raw";
  } else {
    error = "unsupported --task: " + name;
    return false;
  }
  return true;
}

std::string execution_device_of(const TaskPayload& payload) {
  switch (payload.task) {
    case vie::TaskType::Detection:
      return payload.detection.results.empty() ? "" : to_string(payload.detection.results.front().execution_device);
    case vie::TaskType::Segmentation:
      return to_string(payload.segmentation.execution_device);
    case vie::TaskType::Classification:
      return payload.classification.results.empty()
                 ? ""
                 : to_string(payload.classification.results.front().execution_device);
    case vie::TaskType::Obb:
      return payload.obb.results.empty() ? "" : to_string(payload.obb.results.front().execution_device);
    case vie::TaskType::Pose:
      return payload.pose.results.empty() ? "" : to_string(payload.pose.results.front().execution_device);
    case vie::TaskType::SemanticSegmentation:
      return to_string(payload.semantic.execution_device);
    case vie::TaskType::Unknown:
      break;
  }
  return "";
}

void fill_runtime_config(vie::TaskType task, const vie::ModelManifest& manifest,
                         vie::deploy::RuntimeConfigInfo& config) {
  config.strings["source"] = "explicit_runtime_config";
  switch (task) {
    case vie::TaskType::Detection:
      config.strings["source"] = "manifest + framework defaults";
      config.numbers["confidence_threshold"] = manifest.nms.confidence_threshold.value_or(
          static_cast<float>(vie::kFrameworkConfidenceThreshold));
      config.numbers["iou_threshold"] = manifest.nms.iou_threshold.value_or(
          static_cast<float>(vie::kFrameworkIouThreshold));
      config.numbers["max_detections"] = manifest.nms.max_detections.value_or(vie::kFrameworkMaxDetections);
      config.numbers["pre_nms_top_k"] = manifest.nms.pre_nms_top_k.value_or(vie::kFrameworkPreNmsTopK);
      config.numbers["nms_enabled"] = manifest.nms.enabled.value_or(true) ? 1 : 0;
      config.numbers["class_agnostic_nms"] = (manifest.nms.class_aware.has_value() &&
                                              !*manifest.nms.class_aware)
                                                 ? 1
                                                 : 0;
      break;
    case vie::TaskType::Segmentation:
      config.numbers["confidence_threshold"] = 0.25;
      config.numbers["iou_threshold"] = 0.45;
      config.numbers["max_detections"] = 20;
      config.numbers["pre_nms_top_k"] = 300;
      config.numbers["nms_enabled"] = 1;
      config.numbers["class_aware_nms"] = 1;
      config.numbers["retina_masks"] = 1;
      config.numbers["binary_mask_gt_zero"] = 1;
      config.numbers["max_mask_bytes"] = static_cast<double>(128ull << 20);
      config.strings["class_selection"] = "best_class";
      break;
    case vie::TaskType::Obb:
      config.numbers["confidence_threshold"] = 0.25;
      config.numbers["iou_threshold"] = 0.45;
      config.numbers["max_detections"] = 300;
      config.numbers["pre_nms_top_k"] = 300;
      config.numbers["nms_enabled"] = 1;
      config.numbers["class_aware"] = 1;
      config.strings["class_selection"] = "best_class";
      break;
    case vie::TaskType::Pose:
      config.numbers["confidence_threshold"] = 0.25;
      config.numbers["iou_threshold"] = 0.45;
      config.numbers["max_detections"] = 300;
      config.numbers["pre_nms_top_k"] = 300;
      config.numbers["nms_enabled"] = 1;
      config.numbers["class_aware"] = 1;
      config.strings["class_selection"] = "best_class";
      break;
    case vie::TaskType::Classification:
      config.numbers["top_k"] = vie::kFrameworkClassificationTopK;
      break;
    case vie::TaskType::SemanticSegmentation:
      config.strings["source"] = "no_runtime_parameters";
      break;
    case vie::TaskType::Unknown:
      break;
  }
}

struct CudaEnvironment {
  bool compiled = false;
  bool available = false;
  std::string device;
  std::string runtime_version;
};

CudaEnvironment detect_cuda_environment() {
  CudaEnvironment environment;
#ifdef VIE_HAS_CUDA
  environment.compiled = true;
  int count = 0;
  if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, 0) == cudaSuccess) {
      environment.available = true;
      environment.device = properties.name;
    }
    int runtime = 0;
    if (cudaRuntimeGetVersion(&runtime) == cudaSuccess) {
      environment.runtime_version = std::to_string(runtime / 1000) + "." +
                                    std::to_string((runtime % 1000) / 10);
    }
  }
#endif
  return environment;
}

bool stage_image_on_device(const vie::ImageInput& host, void** device_pixels, std::string& error) {
#ifdef VIE_HAS_CUDA
  const std::size_t bytes = static_cast<std::size_t>(host.width) * static_cast<std::size_t>(host.height) * 3;
  if (cudaMalloc(device_pixels, bytes) != cudaSuccess) {
    error = "cudaMalloc for the input image failed";
    *device_pixels = nullptr;
    return false;
  }
  if (cudaMemcpy(*device_pixels, host.data, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
    cudaFree(*device_pixels);
    *device_pixels = nullptr;
    error = "host-to-device image staging failed";
    return false;
  }
  return true;
#else
  (void)host;
  (void)device_pixels;
  error = "built without CUDA";
  return false;
#endif
}

void release_device(void* pointer) {
#ifdef VIE_HAS_CUDA
  if (pointer != nullptr) cudaFree(pointer);
#else
  (void)pointer;
#endif
}

void run_mode(DeploymentReport& report, const Args& args, const vie::ModelManifest& manifest,
              vie::TaskType task, ExecutionMode mode, const LoadedImage& host_image,
              const CudaEnvironment& cuda) {
  ExecutionInfo execution;
  execution.mode = mode;
  execution.requested = true;
  execution.device = mode == ExecutionMode::Cpu ? "cpu" : "cuda";
  execution.strict_cuda = mode == ExecutionMode::StrictCuda;
  execution.cpu_fallback_allowed = mode == ExecutionMode::CudaCpuFallback;
  execution.payload.task = task;
  execution.payload.protocol = manifest.decoder.protocol;

#ifndef VIE_HAS_ONNXRUNTIME
  // A build without the ONNX Runtime backend cannot execute any mode; that is
  // an environment limit (exit 10), not a model or CPU execution failure.
  execution.supported = false;
  execution.unsupported_reason = "this build has no ONNX Runtime backend";
  execution.status = DeployStatus::Unsupported;
  report.executions[mode] = execution;
  return;
#endif

  if (mode != ExecutionMode::Cpu) {
#ifndef VIE_HAS_ONNXRUNTIME_CUDA
    execution.supported = false;
    execution.unsupported_reason = "this build has no ONNX Runtime CUDA backend";
    execution.status = DeployStatus::Unsupported;
    report.executions[mode] = execution;
    return;
#endif
    if (!cuda.compiled || !cuda.available) {
      execution.supported = false;
      execution.unsupported_reason = "no CUDA device is available";
      execution.status = DeployStatus::Unsupported;
      report.executions[mode] = execution;
      return;
    }
  }

  vie::ModelConfig config;
  config.model_path = args.model;
  config.task = manifest.task;
  config.backend = vie::BackendKind::Auto;
  config.device = mode == ExecutionMode::Cpu ? vie::DeviceType::Cpu : vie::DeviceType::Cuda;
  config.device_id = 0;
  config.manifest = manifest;
  config.cuda_cpu_ep_fallback = mode == ExecutionMode::CudaCpuFallback;
  const bool profiling = mode != ExecutionMode::Cpu;
  config.ort_enable_profiling = profiling;
  if (profiling) {
    config.ort_profile_prefix = args.profile_dir + "/" + to_string(mode) + "_";
  }

  vie::InferenceEngine engine;
  try {
    engine.load(config);
    execution.session_status = DeployStatus::Pass;
  } catch (const std::exception& error) {
    execution.session_status = DeployStatus::Fail;
    execution.session_error = error.what();
    execution.inference_status = DeployStatus::NotRun;
    execution.status = DeployStatus::Fail;
    execution.placement = vie::deploy::placement_unavailable(classify_session_error(execution.session_error));
    report.executions[mode] = execution;
    return;
  }
  execution.executed = true;

  vie::ImageInput image = host_image.image;
  void* device_pixels = nullptr;
  if (mode != ExecutionMode::Cpu) {
    std::string error;
    if (!stage_image_on_device(host_image.image, &device_pixels, error)) {
      execution.inference_status = DeployStatus::Fail;
      execution.inference_error = error;
      execution.status = DeployStatus::Fail;
      execution.placement = vie::deploy::placement_unavailable("image_staging_failed");
      report.executions[mode] = execution;
      return;
    }
    image.data = device_pixels;
    image.device = vie::DeviceType::Cuda;
    image.device_id = 0;
  }

  vie::SegmentationRuntimeConfig segmentation_runtime;
  segmentation_runtime.confidence_threshold = 0.25f;
  segmentation_runtime.iou_threshold = 0.45f;
  segmentation_runtime.class_selection = vie::ClassSelection::BestClass;
  segmentation_runtime.class_aware_nms = true;
  segmentation_runtime.pre_nms_top_k = 300;
  segmentation_runtime.max_detections = 20;
  segmentation_runtime.nms_enabled = true;
  segmentation_runtime.retina_masks = true;
  segmentation_runtime.binary_mask_gt_zero = true;
  segmentation_runtime.max_mask_bytes = 128ull << 20;

  vie::ObbRuntimeConfig obb_runtime;
  obb_runtime.confidence_threshold = 0.25f;
  obb_runtime.iou_threshold = 0.45f;
  obb_runtime.class_selection = vie::ClassSelection::BestClass;
  obb_runtime.class_aware = true;
  obb_runtime.pre_nms_top_k = 300;
  obb_runtime.max_detections = 300;
  obb_runtime.nms_enabled = true;

  vie::PoseRuntimeConfig pose_runtime;
  pose_runtime.confidence_threshold = 0.25f;
  pose_runtime.iou_threshold = 0.45f;
  pose_runtime.class_selection = vie::ClassSelection::BestClass;
  pose_runtime.class_aware = true;
  pose_runtime.pre_nms_top_k = 300;
  pose_runtime.max_detections = 300;
  pose_runtime.nms_enabled = true;

  vie::ClassificationRuntimeConfig classification_runtime;
  classification_runtime.top_k = 5;

  auto infer_once = [&](double* total_ms) {
    switch (task) {
      case vie::TaskType::Detection: {
        vie::DetectionInferTiming timing;
        execution.payload.detection = engine.infer(image, &timing);
        *total_ms = timing.total_ms;
        break;
      }
      case vie::TaskType::Segmentation: {
        vie::SegmentationInferTiming timing;
        execution.payload.segmentation = engine.infer_segmentation(image, segmentation_runtime, &timing);
        *total_ms = timing.total_ms;
        break;
      }
      case vie::TaskType::Classification: {
        vie::ClassificationInferTiming timing;
        execution.payload.classification =
            engine.infer_classification(image, classification_runtime, &timing);
        *total_ms = timing.total_ms;
        break;
      }
      case vie::TaskType::Obb: {
        vie::ObbInferTiming timing;
        execution.payload.obb = engine.infer_obb(image, obb_runtime, &timing);
        *total_ms = timing.total_ms;
        break;
      }
      case vie::TaskType::Pose: {
        vie::PoseInferTiming timing;
        execution.payload.pose = engine.infer_pose(image, pose_runtime, &timing);
        *total_ms = timing.total_ms;
        break;
      }
      case vie::TaskType::SemanticSegmentation: {
        vie::SemanticSegmentationInferTiming timing;
        execution.payload.semantic = engine.infer_semantic_segmentation(image, &timing);
        *total_ms = timing.total_ms;
        break;
      }
      case vie::TaskType::Unknown:
        throw vie::VieError(vie::ErrorCode::Unsupported, "unknown task");
    }
  };

  std::vector<double> samples;
  samples.reserve(static_cast<std::size_t>(args.repeat));
  try {
    for (int index = 0; index < args.warmup; ++index) {
      double ignored = 0.0;
      infer_once(&ignored);
    }
    for (int index = 0; index < args.repeat; ++index) {
      double total_ms = 0.0;
      infer_once(&total_ms);
      samples.push_back(total_ms);
    }
    execution.inference_status = DeployStatus::Pass;
    execution.result_captured = true;
  } catch (const std::exception& error) {
    execution.inference_status = DeployStatus::Fail;
    execution.inference_error = error.what();
  }

  std::string profile_path;
  if (profiling) {
    try {
      profile_path = engine.end_profiling();
    } catch (const std::exception&) {
      profile_path.clear();
    }
  }
  release_device(device_pixels);
  execution.profile_path = profile_path;
  execution.execution_device = execution_device_of(execution.payload);
  execution.latency = latency_stats(samples);

  if (profile_path.empty()) {
    // CPU execution has no provider placement to audit; that is not the same
    // as an unknown placement and must not read as one.
    const std::string classification =
        mode == ExecutionMode::Cpu
            ? "not_applicable"
            : (execution.session_status == DeployStatus::Pass ? "profile_missing"
                                                             : "session_create_failed");
    execution.placement = vie::deploy::placement_unavailable(classification);
  } else {
    try {
      execution.placement = vie::deploy::placement_from_profile(
          profile_path, vie::parse_ort_profile_file(profile_path),
          mode == ExecutionMode::StrictCuda);
    } catch (const std::exception&) {
      execution.placement = vie::deploy::placement_unavailable("profile_unreadable");
    }
  }

  if (execution.inference_status != DeployStatus::Pass) {
    execution.status = DeployStatus::Fail;
  } else if (mode == ExecutionMode::StrictCuda) {
    if (execution.placement.status == DeployStatus::Fail) {
      execution.status = DeployStatus::Fail;
    } else if (execution.placement.status == DeployStatus::Pass) {
      execution.status = DeployStatus::Pass;
    } else {
      // GPU-only placement could not be confirmed: never a PASS.
      execution.status = DeployStatus::Warn;
    }
  } else {
    execution.status = DeployStatus::Pass;
  }
  report.executions[mode] = execution;
}

void note_setup_failure(DeploymentReport& report, ExecutionMode mode, DeployExitCode code,
                        const std::string& message) {
  report.fatal_error = message;
  report.exit_code = code;
  report.requested_modes = {mode};
  report.primary_mode = mode;
  ExecutionInfo execution;
  execution.mode = mode;
  execution.requested = true;
  execution.device = mode == ExecutionMode::Cpu ? "cpu" : "cuda";
  execution.strict_cuda = mode == ExecutionMode::StrictCuda;
  execution.cpu_fallback_allowed = mode == ExecutionMode::CudaCpuFallback;
  execution.session_status = DeployStatus::Fail;
  execution.session_error = message;
  execution.inference_status = DeployStatus::NotRun;
  execution.status = DeployStatus::Fail;
  execution.placement = vie::deploy::placement_unavailable("session_create_failed");
  report.executions[mode] = execution;
}

int emit_report(const DeploymentReport& report, const std::string& path) {
  const std::string text = vie::deploy::deployment_report_to_json(report);
  if (path.empty()) {
    std::cout << text;
    return static_cast<int>(report.exit_code);
  }
  std::ofstream out(path);
  if (!out) {
    std::cerr << "error: cannot write " << path << "\n";
    return static_cast<int>(DeployExitCode::InternalError);
  }
  out << text;
  return static_cast<int>(report.exit_code);
}

std::string default_profile_dir() {
  try {
    std::filesystem::path base = std::filesystem::temp_directory_path();
#ifdef __linux__
    base /= "vie_deploy_verify_" + std::to_string(static_cast<long>(getpid()));
#else
    base /= "vie_deploy_verify";
#endif
    return base.string();
  } catch (const std::exception&) {
    return "vie_deploy_profiles";
  }
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  std::string error;
  if (!parse_args(argc, argv, args, error)) {
    std::cerr << "error: " << error << "\n";
    print_usage(argv[0]);
    return static_cast<int>(DeployExitCode::InvalidArguments);
  }

  std::vector<ExecutionMode> modes = requested_modes(args.mode, error);
  if (modes.empty()) {
    std::cerr << "error: " << error << "\n";
    return static_cast<int>(DeployExitCode::InvalidArguments);
  }

  DeploymentReport report;
  report.tool = "vie_deploy_verify";
  report.generated_at_utc = utc_now();
  report.model = args.model;
  report.manifest = args.manifest;
  report.image = args.image;
  report.requested_modes = modes;
  report.primary_mode = modes.front();
  report.environment.cuda_compiled =
#ifdef VIE_HAS_CUDA
      true;
#else
      false;
#endif
  report.environment.ort_cuda_compiled =
#ifdef VIE_HAS_ONNXRUNTIME_CUDA
      true;
#else
      false;
#endif
  const CudaEnvironment cuda = detect_cuda_environment();
  report.environment.cuda_available = cuda.available;
  report.environment.cuda_device = cuda.device;
  report.environment.cuda_runtime_version = cuda.runtime_version;

  vie::ModelManifest manifest;
  try {
    manifest = vie::ModelManifest::load_file(args.manifest);
  } catch (const std::exception& exception) {
    note_setup_failure(report, modes.front(), DeployExitCode::InvalidManifest,
                       std::string("manifest load failed: ") + exception.what());
    vie::deploy::finalize_report(report);
    return emit_report(report, args.json_path);
  }

  const std::string protocol = manifest.decoder.protocol;
  vie::TaskType task = manifest.task;
  if (!vie::deploy::is_supported_deploy_task(task, protocol)) {
    note_setup_failure(report, modes.front(), DeployExitCode::UnsupportedTask,
                       "unsupported task/protocol: " + std::string(vie::to_string(task)) + "/" + protocol);
    vie::deploy::finalize_report(report);
    return emit_report(report, args.json_path);
  }
  if (!args.task.empty()) {
    vie::TaskType expected = vie::TaskType::Unknown;
    std::string expected_protocol;
    if (!parse_requested_task(args.task, expected, expected_protocol, error)) {
      note_setup_failure(report, modes.front(), DeployExitCode::UnsupportedTask, error);
      vie::deploy::finalize_report(report);
      return emit_report(report, args.json_path);
    }
    const bool protocol_ok =
        expected_protocol == protocol ||
        (expected == vie::TaskType::Classification && protocol.rfind("classification_", 0) == 0);
    if (expected != task || !protocol_ok) {
      note_setup_failure(report, modes.front(), DeployExitCode::UnsupportedTask,
                         "--task " + args.task + " does not match manifest task " +
                             std::string(vie::to_string(task)) + "/" + protocol);
      vie::deploy::finalize_report(report);
      return emit_report(report, args.json_path);
    }
  }

  if (!std::filesystem::is_regular_file(args.model)) {
    note_setup_failure(report, modes.front(), DeployExitCode::ModelCheckFailed,
                       "model file not found: " + args.model);
    vie::deploy::finalize_report(report);
    return emit_report(report, args.json_path);
  }
  if (!std::filesystem::is_regular_file(args.image)) {
    note_setup_failure(report, modes.front(), DeployExitCode::InvalidArguments,
                       "image file not found: " + args.image);
    vie::deploy::finalize_report(report);
    return emit_report(report, args.json_path);
  }

  LoadedImage image = load_ppm(args.image);
  if (!image.ok) {
    note_setup_failure(report, modes.front(), DeployExitCode::InvalidArguments,
                       "cannot load a binary P6 PPM image: " + args.image);
    vie::deploy::finalize_report(report);
    return emit_report(report, args.json_path);
  }

  report.model_name = manifest.model_name;
  report.task = vie::deploy::deployment_task_name(task, protocol);
  report.protocol = protocol;
  report.input_signature = vie::deploy::manifest_input_signature(manifest);
  report.output_signature = vie::deploy::manifest_output_signature(manifest);
  report.preprocess.color = manifest.input.color;
  report.preprocess.normalization = manifest.input.normalization;
  report.preprocess.resize = manifest.input.resize;
  report.preprocess.interpolation = manifest.input.interpolation;
  report.preprocess.input_shape = manifest.input.shape;
  if (manifest.input.padding_value.has_value()) {
    report.preprocess.padding_value = static_cast<double>(*manifest.input.padding_value);
  }
  fill_runtime_config(task, manifest, report.runtime_config);
  report.manifest_status.source = "user";
  report.manifest_status.unresolved_fields = vie::deploy::manifest_unresolved_provenance_fields(manifest);
  for (const std::string& field : vie::deploy::manifest_critical_fields(task)) {
    if (!vie::field_is_set(manifest, field)) {
      report.manifest_status.critical_unresolved = true;
      report.limitations.push_back("critical manifest field is unset: " + field);
    }
  }
  if (manifest.outputs.empty()) {
    report.manifest_status.critical_unresolved = true;
    report.limitations.push_back("manifest has no outputs");
  }
  if (report.environment.cuda_compiled && !report.environment.ort_cuda_compiled) {
    report.limitations.push_back("built with CUDA but without the ONNX Runtime CUDA backend");
  }
  if (report.manifest_status.critical_unresolved) {
    report.limitations.push_back(
        "critical manifest fields are unresolved; the engine load determines whether this is fatal");
  }

  const bool needs_cuda = std::any_of(modes.begin(), modes.end(),
                                      [](ExecutionMode mode) { return mode != ExecutionMode::Cpu; });
  if (needs_cuda && args.profile_dir.empty()) args.profile_dir = default_profile_dir();
  if (!args.profile_dir.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(args.profile_dir, ec);
    if (ec) {
      std::cerr << "error: cannot create profile directory " << args.profile_dir << ": "
                << ec.message() << "\n";
      return static_cast<int>(DeployExitCode::InternalError);
    }
  }

  for (const ExecutionMode mode : modes) {
    run_mode(report, args, manifest, task, mode, image, cuda);
  }

  auto cpu_execution = report.executions.find(ExecutionMode::Cpu);
  if (cpu_execution != report.executions.end() && cpu_execution->second.result_captured) {
    for (const ExecutionMode candidate : {ExecutionMode::StrictCuda, ExecutionMode::CudaCpuFallback}) {
      auto found = report.executions.find(candidate);
      if (found == report.executions.end() || !found->second.result_captured) continue;
      ValidationInfo info = vie::deploy::compare_payloads(cpu_execution->second.payload,
                                                          found->second.payload);
      info.reference_mode = "cpu";
      info.candidate_mode = to_string(candidate);
      if (info.status == DeployStatus::NotRun) {
        info.status = DeployStatus::Fail;
        info.category = "not_comparable";
        info.summary = "the two runs produced results that cannot be compared: " + info.summary;
      }
      report.validation.push_back(std::move(info));
    }
  }

  if (report.manifest_status.critical_unresolved) {
    // Execution results are still reported; the limitation stays explicit.
    report.limitations.push_back("verification is not a full PASS while critical manifest fields are unset");
  }

  vie::deploy::finalize_report(report);
  return emit_report(report, args.json_path);
}
