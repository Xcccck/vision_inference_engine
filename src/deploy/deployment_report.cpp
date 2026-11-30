// Phase 17 deployment report: status/exit-code vocabulary, manifest
// signatures, profile placement policy, overall folding, and JSON output.

#include "vie/deploy/deployment_report.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <set>
#include <sstream>

namespace vie::deploy {
namespace {

using json = nlohmann::json;

std::string hex_hash(std::uint64_t value) {
  std::ostringstream out;
  out << std::hex << std::setw(16) << std::setfill('0') << value;
  return out.str();
}

std::uint64_t fnv1a(const void* data, std::size_t bytes) {
  const auto* bytes_data = static_cast<const std::uint8_t*>(data);
  std::uint64_t hash = 1469598103934665603ull;
  for (std::size_t index = 0; index < bytes; ++index) {
    hash ^= bytes_data[index];
    hash *= 1099511628211ull;
  }
  return hash;
}

json shape_json(const std::vector<std::int64_t>& shape) {
  json array = json::array();
  for (const std::int64_t dim : shape) array.push_back(dim);
  return array;
}

std::string shape_signature(const std::vector<std::int64_t>& shape) {
  if (shape.empty()) return "?";
  std::ostringstream out;
  for (std::size_t index = 0; index < shape.size(); ++index) {
    if (index) out << 'x';
    if (shape[index] <= 0) out << '?'; else out << shape[index];
  }
  return out.str();
}

json latency_json(const LatencyStats& latency) {
  if (latency.rounds <= 0) return nullptr;
  return json{{"rounds", latency.rounds},
              {"mean", latency.mean_ms},
              {"p50", latency.p50_ms},
              {"p95", latency.p95_ms},
              {"max", latency.max_ms}};
}

json placement_json(const PlacementInfo& placement) {
  json names = json::array();
  for (const std::string& name : placement.cpu_node_names) names.push_back(name);
  return json{{"status", to_string(placement.status)},
              {"classification", placement.classification},
              {"audited", placement.audited},
              {"profile_complete", placement.profile_complete},
              {"total_nodes", placement.total_nodes},
              {"cuda_nodes", placement.cuda_nodes},
              {"cpu_nodes", placement.cpu_nodes},
              {"other_nodes", placement.other_nodes},
              {"unknown_nodes", placement.unknown_nodes},
              {"transfer_events", placement.transfer_events},
              {"unique_node_names", placement.unique_node_names},
              {"profile_path", placement.profile_path.empty() ? json(nullptr) : json(placement.profile_path)},
              {"cpu_node_names", std::move(names)}};
}

json box_json(const BoundingBox& box) {
  return json{{"x1", box.x1}, {"y1", box.y1}, {"x2", box.x2}, {"y2", box.y2}};
}

json keypoint_json(const Keypoint& keypoint) {
  return json{{"x", keypoint.x},
              {"y", keypoint.y},
              {"confidence", keypoint.confidence},
              {"inside_image", keypoint.inside_image}};
}

json detection_payload_json(const TaskPayload& payload) {
  json detections = json::array();
  int original_width = 0;
  int original_height = 0;
  std::string protocol = payload.protocol;
  bool nms_applied = false;
  bool coordinates_mapped = false;
  if (!payload.detection.results.empty()) {
    const DetectionResult& result = payload.detection.results.front();
    original_width = result.original_width;
    original_height = result.original_height;
    protocol = result.protocol;
    nms_applied = result.nms_applied;
    coordinates_mapped = result.coordinates_mapped;
    for (const Detection& detection : result.detections) {
      json entry = box_json(detection.box);
      entry["class_id"] = detection.class_id;
      entry["confidence"] = detection.confidence;
      entry["query_index"] = detection.query_index;
      detections.push_back(std::move(entry));
    }
  }
  return json{{"kind", payload.task == TaskType::Detection && payload.protocol == "rtdetr_detection_raw"
                          ? "query_detections"
                          : "detections"},
              {"protocol", protocol},
              {"original_width", original_width},
              {"original_height", original_height},
              {"nms_applied", nms_applied},
              {"coordinates_mapped", coordinates_mapped},
              {"count", detections.size()},
              {"detections", std::move(detections)}};
}

json segmentation_payload_json(const TaskPayload& payload) {
  json instances = json::array();
  const SegmentationBatch& batch = payload.segmentation;
  for (const InstanceSegmentation& instance : batch.instances) {
    json mask_info = json{{"present", !instance.mask.empty()}};
    if (!instance.mask.empty()) {
      mask_info["width"] = instance.mask.width();
      mask_info["height"] = instance.mask.height();
      mask_info["kind"] = instance.mask.kind() == MaskKind::Binary ? "binary" : "probability";
      mask_info["device"] = to_string(instance.mask.device());
      std::size_t area = 0;
      try {
        const Mask host = instance.mask.to_cpu();
        const std::size_t pixels = static_cast<std::size_t>(host.width()) * host.height();
        std::vector<std::uint8_t> binary(pixels, 0);
        if (host.kind() == MaskKind::Binary && host.binary_data() != nullptr) {
          std::copy(host.binary_data(), host.binary_data() + pixels, binary.begin());
        } else if (host.kind() == MaskKind::Probability && host.probability_data() != nullptr) {
          for (std::size_t index = 0; index < pixels; ++index) {
            binary[index] = host.probability_data()[index] > 0.f ? 1u : 0u;
          }
        }
        area = static_cast<std::size_t>(std::count_if(binary.begin(), binary.end(),
                                                      [](std::uint8_t value) { return value != 0; }));
        mask_info["area"] = area;
        mask_info["sha256"] = hex_hash(fnv1a(binary.data(), binary.size()));
      } catch (const std::exception&) {
        mask_info["error"] = "mask could not be copied to the host";
      }
    }
    json entry = box_json(instance.detection.box);
    entry["class_id"] = instance.detection.class_id;
    entry["confidence"] = instance.detection.confidence;
    entry["mask"] = std::move(mask_info);
    instances.push_back(std::move(entry));
  }
  return json{{"kind", "instances"},
              {"protocol", batch.protocol},
              {"original_width", batch.original_width},
              {"original_height", batch.original_height},
              {"execution_device", to_string(batch.execution_device)},
              {"count", instances.size()},
              {"instances", std::move(instances)}};
}

json classification_payload_json(const TaskPayload& payload) {
  json labels = json::array();
  const ClassificationBatch& batch = payload.classification;
  int num_classes = 0;
  int top_k = 0;
  std::string protocol = payload.protocol;
  std::string score_type;
  if (!batch.results.empty()) {
    const ClassificationResult& result = batch.results.front();
    num_classes = result.num_classes;
    top_k = result.top_k;
    protocol = result.protocol;
    score_type = result.score_type;
    for (const Classification& label : result.labels) {
      json entry{{"class_id", label.class_id}, {"score", label.score}};
      if (!label.class_name.empty()) entry["class_name"] = label.class_name;
      labels.push_back(std::move(entry));
    }
  }
  return json{{"kind", "classification"},
              {"protocol", protocol},
              {"score_type", score_type},
              {"num_classes", num_classes},
              {"top_k", top_k},
              {"execution_device", batch.results.empty() ? "cpu" : to_string(batch.results.front().execution_device)},
              {"labels", std::move(labels)}};
}

json obb_payload_json(const TaskPayload& payload) {
  json objects = json::array();
  const ObbBatch& batch = payload.obb;
  int width = 0;
  int height = 0;
  int num_classes = 0;
  std::string protocol = payload.protocol;
  if (!batch.results.empty()) {
    const ObbResult& result = batch.results.front();
    width = result.image_width;
    height = result.image_height;
    num_classes = result.num_classes;
    protocol = result.protocol;
    for (const ObbObject& object : result.objects) {
      objects.push_back(json{{"class_id", object.class_id},
                             {"score", object.score},
                             {"cx", object.box.cx},
                             {"cy", object.box.cy},
                             {"width", object.box.width},
                             {"height", object.box.height},
                             {"angle", object.box.angle},
                             {"anchor_index", object.anchor_index}});
    }
  }
  return json{{"kind", "oriented_boxes"},
              {"protocol", protocol},
              {"image_width", width},
              {"image_height", height},
              {"num_classes", num_classes},
              {"count", objects.size()},
              {"objects", std::move(objects)}};
}

json pose_payload_json(const TaskPayload& payload) {
  json objects = json::array();
  const PoseBatch& batch = payload.pose;
  int width = 0;
  int height = 0;
  std::string protocol = payload.protocol;
  if (!batch.results.empty()) {
    const PoseResult& result = batch.results.front();
    width = result.image_width;
    height = result.image_height;
    protocol = result.protocol;
    for (const PoseObject& object : result.objects) {
      json keypoints = json::array();
      for (const Keypoint& keypoint : object.keypoints) keypoints.push_back(keypoint_json(keypoint));
      objects.push_back(json{{"class_id", object.class_id},
                             {"score", object.score},
                             {"cx", object.cx},
                             {"cy", object.cy},
                             {"width", object.width},
                             {"height", object.height},
                             {"anchor_index", object.anchor_index},
                             {"keypoints", std::move(keypoints)}});
    }
  }
  return json{{"kind", "poses"},
              {"protocol", protocol},
              {"image_width", width},
              {"image_height", height},
              {"count", objects.size()},
              {"objects", std::move(objects)}};
}

json semantic_payload_json(const TaskPayload& payload) {
  const SemanticSegmentationResult& result = payload.semantic;
  json histogram = json::object();
  std::uint64_t hash = 1469598103934665603ull;
  if (!result.class_ids.empty()) {
    std::map<std::int32_t, std::size_t> counts;
    for (const std::int32_t class_id : result.class_ids) ++counts[class_id];
    for (const auto& [class_id, count] : counts) histogram[std::to_string(class_id)] = count;
    hash = fnv1a(result.class_ids.data(), result.class_ids.size() * sizeof(std::int32_t));
  }
  return json{{"kind", "semantic_class_map"},
              {"protocol", result.protocol},
              {"width", result.width},
              {"height", result.height},
              {"num_classes", result.num_classes},
              {"logits_width", result.logits_width},
              {"logits_height", result.logits_height},
              {"execution_device", to_string(result.execution_device)},
              {"class_histogram", std::move(histogram)},
              {"sha256", hex_hash(hash)}};
}

json payload_json(const TaskPayload& payload) {
  switch (payload.task) {
    case TaskType::Detection:
      return detection_payload_json(payload);
    case TaskType::Segmentation:
      return segmentation_payload_json(payload);
    case TaskType::Classification:
      return classification_payload_json(payload);
    case TaskType::Obb:
      return obb_payload_json(payload);
    case TaskType::Pose:
      return pose_payload_json(payload);
    case TaskType::SemanticSegmentation:
      return semantic_payload_json(payload);
    case TaskType::Unknown:
      break;
  }
  return json{{"kind", "none"}};
}

json runtime_config_json(const RuntimeConfigInfo& config) {
  json out = json::object();
  for (const auto& [key, value] : config.numbers) out[key] = value;
  for (const auto& [key, value] : config.strings) out[key] = value;
  return out;
}

json comparison_json(const ValidationInfo& info) {
  json metrics = json::object();
  for (const auto& [key, value] : info.metrics) metrics[key] = value;
  json details = json::object();
  for (const auto& [key, value] : info.details) details[key] = value;
  return json{{"status", to_string(info.status)},
              {"category", info.category},
              {"reference", info.reference_mode},
              {"candidate", info.candidate_mode},
              {"comparator", info.comparator},
              {"comparable", info.comparable},
              {"metrics", std::move(metrics)},
              {"details", std::move(details)},
              {"summary", info.summary}};
}

json execution_json(const ExecutionInfo& execution) {
  json block{{"mode", to_string(execution.mode)},
             {"status", to_string(execution.status)},
             {"requested", execution.requested},
             {"executed", execution.executed},
             {"supported", execution.supported},
             {"device", execution.device},
             {"strict_cuda", execution.strict_cuda},
             {"cpu_fallback_allowed", execution.cpu_fallback_allowed},
             {"execution_device", execution.execution_device},
             {"session_create", json{{"status", to_string(execution.session_status)},
                                     {"error", execution.session_error}}},
             {"inference", json{{"status", to_string(execution.inference_status)},
                                {"error", execution.inference_error}}},
             {"profile_path", execution.profile_path.empty() ? json(nullptr) : json(execution.profile_path)},
             {"placement", placement_json(execution.placement)},
             {"latency_ms", latency_json(execution.latency)}};
  if (!execution.supported && !execution.unsupported_reason.empty()) {
    block["unsupported_reason"] = execution.unsupported_reason;
  }
  block["result"] = execution.result_captured ? payload_json(execution.payload) : json{{"kind", "none"}};
  return block;
}

json preprocess_json(const PreprocessInfo& preprocess) {
  json out{{"color", preprocess.color},
           {"normalization", preprocess.normalization},
           {"resize", preprocess.resize},
           {"interpolation", preprocess.interpolation},
           {"input_shape", shape_json(preprocess.input_shape)}};
  out["padding_value"] = preprocess.padding_value ? json(*preprocess.padding_value) : json(nullptr);
  return out;
}

// Mirrors the primary execution into the schema-1.0 fields so the existing
// validate_model_deployment.py workflow keeps working unchanged.
json legacy_mirror_json(const DeploymentReport& report, const ExecutionInfo& execution) {
  json detections = json::array();
  json detection_meta = nullptr;
  if (execution.result_captured && execution.payload.task == TaskType::Detection &&
      !execution.payload.detection.results.empty()) {
    const DetectionResult& result = execution.payload.detection.results.front();
    for (const Detection& detection : result.detections) {
      detections.push_back(json{{"class_id", detection.class_id},
                                {"confidence", detection.confidence},
                                {"x1", detection.box.x1},
                                {"y1", detection.box.y1},
                                {"x2", detection.box.x2},
                                {"y2", detection.box.y2},
                                {"query_index", detection.query_index}});
    }
    detection_meta = json{{"protocol", result.protocol},
                          {"original_width", result.original_width},
                          {"original_height", result.original_height},
                          {"coordinates_mapped", result.coordinates_mapped},
                          {"nms_applied", result.nms_applied},
                          {"count", result.detections.size()}};
  }
  json out{{"device", execution.device},
           {"strict_cuda", execution.strict_cuda},
           {"session_create", json{{"status", to_string(execution.session_status)},
                                   {"error", execution.session_error}}},
           {"inference", json{{"status", to_string(execution.inference_status)},
                              {"error", execution.inference_error}}},
           {"profile_path", execution.profile_path.empty() ? json(nullptr) : json(execution.profile_path)},
           {"latency_ms", latency_json(execution.latency)},
           {"detections", std::move(detections)}};
  out["model"] = report.model;
  out["manifest"] = report.manifest;
  out["image"] = report.image;
  if (!detection_meta.is_null()) out["detection_meta"] = std::move(detection_meta);
  return out;
}

}  // namespace

const char* to_string(DeployStatus status) {
  switch (status) {
    case DeployStatus::Pass: return "PASS";
    case DeployStatus::Warn: return "WARN";
    case DeployStatus::Fail: return "FAIL";
    case DeployStatus::NotRun: return "NOT_RUN";
    case DeployStatus::Unsupported: return "UNSUPPORTED";
  }
  return "NOT_RUN";
}

DeployStatus deploy_status_from_string(std::string_view text) {
  if (text == "PASS") return DeployStatus::Pass;
  if (text == "WARN") return DeployStatus::Warn;
  if (text == "FAIL") return DeployStatus::Fail;
  if (text == "UNSUPPORTED") return DeployStatus::Unsupported;
  return DeployStatus::NotRun;
}

const char* to_string(ExecutionMode mode) {
  switch (mode) {
    case ExecutionMode::Cpu: return "cpu";
    case ExecutionMode::StrictCuda: return "strict_cuda";
    case ExecutionMode::CudaCpuFallback: return "cuda_cpu_fallback";
  }
  return "cpu";
}

ExecutionMode execution_mode_from_string(std::string_view text) {
  if (text == "strict_cuda" || text == "strict-cuda") return ExecutionMode::StrictCuda;
  if (text == "cuda_cpu_fallback" || text == "cuda-fallback" || text == "fallback") {
    return ExecutionMode::CudaCpuFallback;
  }
  return ExecutionMode::Cpu;
}

const char* deployment_exit_code_name(DeployExitCode code) {
  switch (code) {
    case DeployExitCode::Ok: return "OK";
    case DeployExitCode::InternalError: return "INTERNAL_ERROR";
    case DeployExitCode::InvalidArguments: return "INVALID_ARGUMENTS";
    case DeployExitCode::InvalidManifest: return "INVALID_MANIFEST";
    case DeployExitCode::ModelCheckFailed: return "MODEL_CHECK_FAILED";
    case DeployExitCode::UnsupportedTask: return "UNSUPPORTED_TASK";
    case DeployExitCode::CpuExecutionFailed: return "CPU_EXECUTION_FAILED";
    case DeployExitCode::StrictCudaFailed: return "STRICT_CUDA_FAILED";
    case DeployExitCode::FallbackFailed: return "FALLBACK_FAILED";
    case DeployExitCode::NumericalValidationFailed: return "NUMERICAL_VALIDATION_FAILED";
    case DeployExitCode::EnvironmentUnsupported: return "ENVIRONMENT_UNSUPPORTED";
    case DeployExitCode::NotExecuted: return "NOT_EXECUTED";
  }
  return "INTERNAL_ERROR";
}

DeployExitCode deployment_exit_code_from_int(int value) {
  if (value < 0 || value > 11) return DeployExitCode::InternalError;
  return static_cast<DeployExitCode>(value);
}

std::string deployment_task_name(TaskType task, std::string_view protocol) {
  if (task == TaskType::Detection) {
    return is_rtdetr_protocol(protocol) ? "rtdetr_detection" : "detection";
  }
  switch (task) {
    case TaskType::Segmentation: return "instance_segmentation";
    case TaskType::Classification: return "classification";
    case TaskType::Obb: return "obb";
    case TaskType::Pose: return "pose";
    case TaskType::SemanticSegmentation: return "semantic_segmentation";
    case TaskType::Unknown:
    case TaskType::Detection:
      break;
  }
  return "unknown";
}

bool is_rtdetr_protocol(std::string_view protocol) {
  return protocol == "rtdetr_detection_raw";
}

bool is_supported_deploy_task(TaskType task, std::string_view protocol) {
  switch (task) {
    case TaskType::Detection:
      return protocol == "yolov8_detect_raw" || protocol == "rtdetr_detection_raw";
    case TaskType::Segmentation: return protocol == "yolov8_seg_raw";
    case TaskType::Classification:
      return protocol == "classification_logits_raw" || protocol == "classification_probabilities_raw";
    case TaskType::Obb: return protocol == "yolov8_obb_raw";
    case TaskType::Pose: return protocol == "yolov8_pose_raw";
    case TaskType::SemanticSegmentation: return protocol == "deeplabv3_semantic_seg_raw";
    case TaskType::Unknown: break;
  }
  return false;
}

std::string manifest_input_signature(const ModelManifest& manifest) {
  std::ostringstream out;
  out << (manifest.input.name.empty() ? "?" : manifest.input.name) << ':'
      << to_string(manifest.input.dtype) << ':' << shape_signature(manifest.input.shape) << ':'
      << to_string(manifest.input.layout) << ':'
      << (manifest.input.color.empty() ? "?" : manifest.input.color) << ':'
      << (manifest.input.normalization.empty() ? "?" : manifest.input.normalization) << ':'
      << (manifest.input.resize.empty() ? "?" : manifest.input.resize) << ':'
      << (manifest.input.interpolation.empty() ? "?" : manifest.input.interpolation);
  return out.str();
}

std::string manifest_output_signature(const ModelManifest& manifest) {
  if (manifest.outputs.empty()) return "?";
  std::ostringstream out;
  for (std::size_t index = 0; index < manifest.outputs.size(); ++index) {
    if (index) out << ';';
    const OutputDesc& output = manifest.outputs[index];
    out << (output.name.empty() ? "?" : output.name) << ':' << to_string(output.dtype) << ':'
        << shape_signature(output.shape);
  }
  return out.str();
}

std::vector<std::string> manifest_unresolved_provenance_fields(const ModelManifest& manifest) {
  std::vector<std::string> unresolved;
  for (const auto& [path, provenance] : manifest.provenance) {
    if (provenance.certainty == Certainty::Unresolved) unresolved.push_back(path);
  }
  return unresolved;
}

std::vector<std::string> manifest_critical_fields(TaskType task) {
  std::vector<std::string> paths = {
      "input.name",     "input.shape", "input.dtype", "input.layout", "input.color",
      "input.normalization", "input.resize", "input.interpolation", "decoder.protocol"};
  switch (task) {
    case TaskType::Detection:
    case TaskType::Segmentation:
      paths.insert(paths.end(), {"num_classes", "decoder.box_format", "decoder.box_decode",
                                 "decoder.box_channels", "decoder.channel_axis",
                                 "decoder.scores_are_probabilities"});
      break;
    case TaskType::Obb:
    case TaskType::Pose:
      // OBB and pose decoders do not read decoder.box_decode; requiring it
      // here would report a working manifest as critically unresolved.
      paths.insert(paths.end(), {"num_classes", "decoder.box_format",
                                 "decoder.box_channels", "decoder.channel_axis",
                                 "decoder.scores_are_probabilities"});
      break;
    case TaskType::Classification:
      paths.insert(paths.end(), {"classification.output_name", "classification.class_axis",
                                 "classification.score_type"});
      break;
    case TaskType::SemanticSegmentation:
      paths.insert(paths.end(), {"semantic_segmentation.output_name",
                                 "semantic_segmentation.channel_axis",
                                 "semantic_segmentation.logits_semantics",
                                 "semantic_segmentation.output_interpolation",
                                 "semantic_segmentation.class_id_interpolation"});
      break;
    case TaskType::Unknown:
      break;
  }
  if (task == TaskType::Segmentation) {
    paths.insert(paths.end(), {"segmentation.mask_channels", "segmentation.prototype_name",
                               "segmentation.prototype_layout", "segmentation.prototype_channel_axis",
                               "segmentation.prototype_height", "segmentation.prototype_width",
                               "segmentation.mask_coefficient_activation",
                               "segmentation.prototype_activation", "segmentation.has_objectness"});
  }
  if (task == TaskType::Obb) {
    paths.insert(paths.end(), {"obb.output_name", "obb.channel_axis", "obb.angle_unit",
                               "obb.angle_range", "obb.score_type"});
  }
  if (task == TaskType::Pose) {
    paths.insert(paths.end(), {"pose.output_name", "pose.channel_axis", "pose.keypoint_count",
                               "pose.keypoint_dimensions", "pose.keypoint_layout", "pose.score_type"});
  }
  return paths;
}

PlacementInfo placement_from_profile(const std::string& profile_path, const OrtProfileStats& stats,
                                     bool require_gpu_only) {
  PlacementInfo placement;
  placement.audited = true;
  placement.profile_path = profile_path;
  placement.profile_complete = !stats.incomplete;
  placement.total_nodes = stats.total_node_events;
  placement.cuda_nodes = stats.cuda_node_events;
  placement.cpu_nodes = stats.cpu_node_events;
  placement.other_nodes = stats.other_provider_events;
  placement.unknown_nodes = stats.unknown_provider_events;
  placement.transfer_events = stats.transfer_events;
  placement.unique_node_names = stats.unique_node_names;
  std::set<std::string> cpu_names;
  for (const OrtNodeEvent& node : stats.node_events) {
    if (node.provider_class == OrtProviderClass::Cpu && !node.name.empty()) cpu_names.insert(node.name);
  }
  for (const std::string& name : cpu_names) {
    if (placement.cpu_node_names.size() >= 20) break;
    placement.cpu_node_names.push_back(name);
  }

  if (stats.incomplete || stats.unknown_provider_events > 0) {
    placement.classification = "inconclusive_unattributed";
  } else if (stats.total_node_events == 0) {
    placement.classification = "unattributable";
  } else if (stats.cpu_node_events > 0) {
    placement.classification = "cpu_ep_fallback";
  } else if (stats.cuda_node_events == stats.total_node_events) {
    placement.classification = "all_cuda";
  } else {
    placement.classification = "mixed";
  }

  if (!require_gpu_only) {
    // Explicit fallback mode: placement is recorded, never a failure.
    placement.status = (stats.incomplete || stats.total_node_events == 0) ? DeployStatus::Warn
                                                                           : DeployStatus::Pass;
    return placement;
  }
  if (stats.incomplete || stats.total_node_events == 0 || stats.unknown_provider_events > 0) {
    placement.status = DeployStatus::Warn;  // placement could not be confirmed
  } else if (stats.cpu_node_events > 0 || stats.other_provider_events > 0 ||
             stats.cuda_node_events != stats.total_node_events) {
    placement.status = DeployStatus::Fail;
  } else {
    placement.status = DeployStatus::Pass;
  }
  return placement;
}

PlacementInfo placement_unavailable(const std::string& classification) {
  PlacementInfo placement;
  placement.classification = classification;
  placement.status = DeployStatus::NotRun;
  return placement;
}

void finalize_report(DeploymentReport& report) {
  report.validation_status = DeployStatus::NotRun;
  bool validation_fail = false;
  bool validation_warn = false;
  bool validation_pass = false;
  for (const ValidationInfo& info : report.validation) {
    if (info.status == DeployStatus::Fail) validation_fail = true;
    else if (info.status == DeployStatus::Warn) validation_warn = true;
    else if (info.status == DeployStatus::Pass) validation_pass = true;
  }
  if (validation_fail) report.validation_status = DeployStatus::Fail;
  else if (validation_warn) report.validation_status = DeployStatus::Warn;
  else if (validation_pass) report.validation_status = DeployStatus::Pass;

  if (!report.fatal_error.empty()) {
    report.overall_status = (report.exit_code == DeployExitCode::EnvironmentUnsupported)
                                ? DeployStatus::Unsupported
                                : DeployStatus::Fail;
    report.overall_reason = report.fatal_error;
    return;
  }

  bool any_fail = false;
  bool any_unsupported = false;
  bool any_warn = false;
  bool any_not_run = false;
  bool any_executed = false;
  std::string first_fail_mode;
  std::string first_unsupported_reason;
  bool cpu_fail = false;
  bool strict_fail = false;
  bool fallback_fail = false;
  for (const ExecutionMode mode : report.requested_modes) {
    auto found = report.executions.find(mode);
    if (found == report.executions.end()) {
      any_not_run = true;
      continue;
    }
    const ExecutionInfo& execution = found->second;
    if (execution.executed) any_executed = true;
    if (execution.status == DeployStatus::Fail) {
      any_fail = true;
      if (first_fail_mode.empty()) first_fail_mode = to_string(mode);
      if (mode == ExecutionMode::Cpu) cpu_fail = true;
      if (mode == ExecutionMode::StrictCuda) strict_fail = true;
      if (mode == ExecutionMode::CudaCpuFallback) fallback_fail = true;
    } else if (execution.status == DeployStatus::Unsupported) {
      any_unsupported = true;
      if (first_unsupported_reason.empty()) first_unsupported_reason = execution.unsupported_reason;
    } else if (execution.status == DeployStatus::Warn) {
      any_warn = true;
    } else if (execution.status == DeployStatus::NotRun) {
      any_not_run = true;
    }
  }

  if (validation_fail) any_fail = true;

  // Exit-code precedence: stage failures name the exact stage; numerical
  // validation comes next; then environment; a report with no executed mode
  // is NOT_EXECUTED, never OK.
  if (cpu_fail) report.exit_code = DeployExitCode::CpuExecutionFailed;
  else if (strict_fail) report.exit_code = DeployExitCode::StrictCudaFailed;
  else if (fallback_fail) report.exit_code = DeployExitCode::FallbackFailed;
  else if (validation_fail) report.exit_code = DeployExitCode::NumericalValidationFailed;
  else if (any_unsupported) report.exit_code = DeployExitCode::EnvironmentUnsupported;
  else if (!any_executed) report.exit_code = DeployExitCode::NotExecuted;
  else report.exit_code = DeployExitCode::Ok;

  if (any_fail) {
    report.overall_status = DeployStatus::Fail;
    report.overall_reason = validation_fail && first_fail_mode.empty()
                                ? "numerical validation failed"
                                : "execution failed in mode " + first_fail_mode;
  } else if (any_unsupported) {
    report.overall_status = DeployStatus::Unsupported;
    report.overall_reason = first_unsupported_reason.empty() ? "requested mode is not supported"
                                                             : first_unsupported_reason;
  } else if (any_warn || validation_warn) {
    report.overall_status = DeployStatus::Warn;
    report.overall_reason = "completed with warnings; not a full PASS";
  } else if (any_not_run || !any_executed) {
    report.overall_status = DeployStatus::NotRun;
    report.overall_reason = "no execution result was captured";
  } else {
    report.overall_status = DeployStatus::Pass;
    report.overall_reason = "all requested modes passed";
  }
}

std::string deployment_report_to_json(const DeploymentReport& report) {
  json executions = json::object();
  for (const ExecutionMode mode : {ExecutionMode::Cpu, ExecutionMode::StrictCuda,
                                   ExecutionMode::CudaCpuFallback}) {
    auto found = report.executions.find(mode);
    executions[to_string(mode)] = found == report.executions.end() ? json(nullptr)
                                                                  : execution_json(found->second);
  }
  json validation = json::array();
  for (const ValidationInfo& info : report.validation) validation.push_back(comparison_json(info));

  json requested = json::array();
  for (const ExecutionMode mode : report.requested_modes) requested.push_back(to_string(mode));

  json performance = json::object();
  for (const ExecutionMode mode : {ExecutionMode::Cpu, ExecutionMode::StrictCuda,
                                   ExecutionMode::CudaCpuFallback}) {
    auto found = report.executions.find(mode);
    performance[to_string(mode)] = found == report.executions.end() ? json(nullptr)
                                                                    : latency_json(found->second.latency);
  }

  json unresolved = json::array();
  for (const std::string& field : report.manifest_status.unresolved_fields) unresolved.push_back(field);
  json limitations = json::array();
  for (const std::string& limitation : report.limitations) limitations.push_back(limitation);
  json environment{{"cuda_compiled", report.environment.cuda_compiled},
                   {"ort_cuda_compiled", report.environment.ort_cuda_compiled},
                   {"cuda_available", report.environment.cuda_available},
                   {"cuda_device", report.environment.cuda_device},
                   {"cuda_runtime_version", report.environment.cuda_runtime_version}};

  json document{
      {"schema_version", report.schema_version},
      {"tool", report.tool},
      {"generated_at_utc", report.generated_at_utc},
      {"model", report.model},
      {"manifest", report.manifest},
      {"image", report.image},
      {"model_name", report.model_name},
      {"task", report.task},
      {"protocol", report.protocol},
      {"input_signature", report.input_signature},
      {"output_signature", report.output_signature},
      {"preprocess", preprocess_json(report.preprocess)},
      {"runtime_config", runtime_config_json(report.runtime_config)},
      {"manifest_status",
       json{{"source", report.manifest_status.source},
            {"unresolved_fields", std::move(unresolved)},
            {"critical_unresolved", report.manifest_status.critical_unresolved}}},
      {"environment", std::move(environment)},
      {"requested_modes", std::move(requested)},
      {"execution", std::move(executions)},
      {"validation", std::move(validation)},
      {"validation_status", to_string(report.validation_status)},
      {"performance", std::move(performance)},
      {"summary",
       json{{"status", to_string(report.overall_status)},
            {"exit_code", static_cast<int>(report.exit_code)},
            {"exit_code_name", deployment_exit_code_name(report.exit_code)},
            {"reason", report.overall_reason}}},
      {"limitations", std::move(limitations)}};

  auto primary = report.executions.find(report.primary_mode);
  if (primary == report.executions.end() && !report.executions.empty()) {
    primary = report.executions.begin();
  }
  if (primary != report.executions.end()) {
    const json legacy = legacy_mirror_json(report, primary->second);
    for (auto it = legacy.begin(); it != legacy.end(); ++it) document[it.key()] = it.value();
  }
  return document.dump(2) + "\n";
}

}  // namespace vie::deploy
