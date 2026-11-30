#pragma once

// Phase 17: unified deployment-verification report.
//
// One report describes what the native verifier actually executed for one
// model/task: the requested execution modes (CPU, strict CUDA, explicitly
// allowed CUDA->CPU fallback), the per-mode result payload, the provider
// placement audit, and the task-specific numerical comparison. Statuses stay
// explicit: NOT_RUN and UNSUPPORTED are real states and never read as PASS.
//
// JSON serialization lives in the library so nlohmann_json never leaks into
// this public header. Callers only build the structs and ask for a string.

#include "vie/decoder/classification.hpp"
#include "vie/decoder/detection.hpp"
#include "vie/decoder/obb.hpp"
#include "vie/decoder/pose.hpp"
#include "vie/decoder/semantic_segmentation.hpp"
#include "vie/decoder/segmentation.hpp"
#include "vie/diagnostics/ort_profile_parser.hpp"
#include "vie/model/manifest.hpp"

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace vie::deploy {

enum class DeployStatus {
  Pass,
  Warn,
  Fail,
  NotRun,
  Unsupported,
};

const char* to_string(DeployStatus status);
DeployStatus deploy_status_from_string(std::string_view text);

enum class ExecutionMode {
  Cpu,
  StrictCuda,
  CudaCpuFallback,
};

const char* to_string(ExecutionMode mode);
ExecutionMode execution_mode_from_string(std::string_view text);

// Exit codes are part of the tool contract. 0 covers PASS and WARN (warnings
// are recorded, not hidden); every other code names one failed stage so a
// caller does not have to parse the report to know what to fix.
enum class DeployExitCode {
  Ok = 0,
  InternalError = 1,
  InvalidArguments = 2,
  InvalidManifest = 3,
  ModelCheckFailed = 4,
  UnsupportedTask = 5,
  CpuExecutionFailed = 6,
  StrictCudaFailed = 7,
  FallbackFailed = 8,
  NumericalValidationFailed = 9,
  EnvironmentUnsupported = 10,
  NotExecuted = 11,
};

const char* deployment_exit_code_name(DeployExitCode code);
DeployExitCode deployment_exit_code_from_int(int value);

// Provider placement of one executed session. classification uses the same
// vocabulary as vie_ort_profile_inspect: all_cuda / cpu_ep_fallback / mixed /
// inconclusive_unattributed / unattributable / profile_missing /
// profile_unreadable / not_applicable / session_create_failed.
struct PlacementInfo {
  DeployStatus status = DeployStatus::NotRun;
  std::string classification = "not_applicable";
  bool audited = false;
  bool profile_complete = false;
  std::size_t total_nodes = 0;
  std::size_t cuda_nodes = 0;
  std::size_t cpu_nodes = 0;
  std::size_t other_nodes = 0;
  std::size_t unknown_nodes = 0;
  std::size_t transfer_events = 0;
  std::size_t unique_node_names = 0;
  std::string profile_path;
  // Distinct CPU-placed node names, capped for diagnostics.
  std::vector<std::string> cpu_node_names;

  bool gpu_only() const {
    return audited && profile_complete && total_nodes > 0 && cuda_nodes == total_nodes &&
           cpu_nodes == 0 && other_nodes == 0 && unknown_nodes == 0;
  }
};

// One task's decoded result. Only the field matching task is populated.
struct TaskPayload {
  TaskType task = TaskType::Unknown;
  std::string protocol;
  DetectionBatch detection;            // detection and rtdetr_detection
  SegmentationBatch segmentation;      // instance segmentation
  ClassificationBatch classification;
  ObbBatch obb;
  PoseBatch pose;
  SemanticSegmentationResult semantic;
};

struct LatencyStats {
  int rounds = 0;
  double mean_ms = 0;
  double p50_ms = 0;
  double p95_ms = 0;
  double max_ms = 0;
};

struct ExecutionInfo {
  ExecutionMode mode = ExecutionMode::Cpu;
  DeployStatus status = DeployStatus::NotRun;
  bool requested = false;
  bool executed = false;
  bool supported = true;
  std::string unsupported_reason;
  std::string device;  // "cpu" or "cuda"
  bool strict_cuda = false;
  bool cpu_fallback_allowed = false;
  DeployStatus session_status = DeployStatus::NotRun;
  std::string session_error;
  DeployStatus inference_status = DeployStatus::NotRun;
  std::string inference_error;
  std::string execution_device;
  std::string profile_path;
  PlacementInfo placement;
  LatencyStats latency;
  bool result_captured = false;
  TaskPayload payload;
};

struct ValidationInfo {
  DeployStatus status = DeployStatus::NotRun;
  // completely_equal / within_tolerance / semantic_difference / mismatch /
  // not_comparable.
  std::string category = "not_comparable";
  std::string reference_mode;
  std::string candidate_mode;
  std::string comparator;
  bool comparable = false;
  std::map<std::string, double> metrics;
  std::map<std::string, std::string> details;
  std::string summary;
};

struct PreprocessInfo {
  std::string color;
  std::string normalization;
  std::string resize;
  std::string interpolation;
  std::vector<std::int64_t> input_shape;
  std::optional<double> padding_value;
};

struct RuntimeConfigInfo {
  std::map<std::string, double> numbers;
  std::map<std::string, std::string> strings;
};

struct ManifestStatusInfo {
  std::string source = "user";
  std::vector<std::string> unresolved_fields;
  bool critical_unresolved = false;
};

struct EnvironmentInfo {
  bool cuda_compiled = false;
  bool ort_cuda_compiled = false;
  bool cuda_available = false;
  std::string cuda_device;
  std::string cuda_runtime_version;
};

struct DeploymentReport {
  std::string schema_version = "2.0";
  std::string tool = "vie_deploy_verify";
  std::string generated_at_utc;
  std::string model;
  std::string manifest;
  std::string image;
  std::string model_name;
  std::string task;
  std::string protocol;
  std::string input_signature;
  std::string output_signature;
  PreprocessInfo preprocess;
  RuntimeConfigInfo runtime_config;
  ManifestStatusInfo manifest_status;
  EnvironmentInfo environment;
  std::vector<ExecutionMode> requested_modes;
  std::map<ExecutionMode, ExecutionInfo> executions;
  std::vector<ValidationInfo> validation;
  DeployStatus validation_status = DeployStatus::NotRun;
  DeployStatus overall_status = DeployStatus::NotRun;
  DeployExitCode exit_code = DeployExitCode::Ok;
  std::string overall_reason;
  // Set for setup-stage failures (argument-independent): invalid manifest,
  // unsupported task, missing model. finalize_report() honors it.
  std::string fatal_error;
  std::vector<std::string> limitations;
  // Mode whose result is mirrored into the schema-1.0 fields.
  ExecutionMode primary_mode = ExecutionMode::Cpu;
};

// Report task vocabulary. RT-DETR is a detection architecture with its own
// report task because its comparison aligns query indices.
std::string deployment_task_name(TaskType task, std::string_view protocol);
bool is_supported_deploy_task(TaskType task, std::string_view protocol);
bool is_rtdetr_protocol(std::string_view protocol);

std::string manifest_input_signature(const ModelManifest& manifest);
std::string manifest_output_signature(const ModelManifest& manifest);
std::vector<std::string> manifest_unresolved_provenance_fields(const ModelManifest& manifest);
// Required-for-execution fields this task cannot run without. An unset field
// here is what engine.load() would reject; it is not a soft preference.
std::vector<std::string> manifest_critical_fields(TaskType task);

// Profile -> placement policy. require_gpu_only is true for strict CUDA: any
// CPU/other/unknown executed node (or an incomplete profile) keeps the status
// below PASS. For the explicit fallback mode the audit is informational and
// CPU nodes are recorded without failing the run.
PlacementInfo placement_from_profile(const std::string& profile_path, const OrtProfileStats& stats,
                                     bool require_gpu_only);
// Used when no profile exists (session failure, profiling disabled).
PlacementInfo placement_unavailable(const std::string& classification);

// Task-specific comparisons. Each returns PASS (completely equal or within the
// documented tolerance), WARN (semantic difference such as a mask size
// mismatch or a rank swap), FAIL (mismatch), or NOT_RUN (not comparable).
ValidationInfo compare_detection_results(const DetectionBatch& reference, const DetectionBatch& candidate,
                                         bool align_query_index);
ValidationInfo compare_segmentation_results(const SegmentationBatch& reference,
                                            const SegmentationBatch& candidate);
ValidationInfo compare_classification_results(const ClassificationBatch& reference,
                                              const ClassificationBatch& candidate);
ValidationInfo compare_obb_results(const ObbBatch& reference, const ObbBatch& candidate);
ValidationInfo compare_pose_results(const PoseBatch& reference, const PoseBatch& candidate);
ValidationInfo compare_semantic_results(const SemanticSegmentationResult& reference,
                                        const SemanticSegmentationResult& candidate);
ValidationInfo compare_payloads(const TaskPayload& reference, const TaskPayload& candidate);

// Folds executions/validation into overall_status/exit_code/overall_reason.
// A WARN never becomes PASS; an UNSUPPORTED or NOT_RUN never becomes PASS.
void finalize_report(DeploymentReport& report);

std::string deployment_report_to_json(const DeploymentReport& report);

}  // namespace vie::deploy
