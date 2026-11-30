// Phase 17: deployment report vocabulary, task comparisons, placement policy,
// overall folding and JSON contract. These tests do not need ONNX Runtime; they
// exercise the pure report layer that the native verifier fills in.

#include "vie/deploy/deployment_report.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

using nlohmann::json;
using vie::BoundingBox;
using vie::Classification;
using vie::ClassificationBatch;
using vie::ClassificationResult;
using vie::Detection;
using vie::DetectionBatch;
using vie::DetectionResult;
using vie::DeviceContext;
using vie::DeviceType;
using vie::InstanceSegmentation;
using vie::Keypoint;
using vie::Mask;
using vie::ModelManifest;
using vie::ObbBatch;
using vie::ObbObject;
using vie::ObbResult;
using vie::OrientedBox;
using vie::OrtNodeEvent;
using vie::OrtProfileStats;
using vie::OrtProviderClass;
using vie::PoseBatch;
using vie::PoseObject;
using vie::PoseResult;
using vie::SegmentationBatch;
using vie::SemanticSegmentationResult;
using vie::TaskType;
using vie::deploy::DeployExitCode;
using vie::deploy::DeployStatus;
using vie::deploy::DeploymentReport;
using vie::deploy::ExecutionInfo;
using vie::deploy::ExecutionMode;
using vie::deploy::PlacementInfo;
using vie::deploy::TaskPayload;
using vie::deploy::ValidationInfo;

BoundingBox box(float x1, float y1, float x2, float y2) {
  BoundingBox value;
  value.x1 = x1;
  value.y1 = y1;
  value.x2 = x2;
  value.y2 = y2;
  return value;
}

Detection detection(int class_id, float confidence, BoundingBox area, int query_index = -1) {
  Detection value;
  value.class_id = class_id;
  value.confidence = confidence;
  value.box = area;
  value.query_index = query_index;
  return value;
}

DetectionBatch detection_batch(std::vector<Detection> detections) {
  DetectionResult result;
  result.protocol = "yolov8_detect_raw";
  result.original_width = 640;
  result.original_height = 480;
  result.detections = std::move(detections);
  DetectionBatch batch;
  batch.results.push_back(std::move(result));
  return batch;
}

DetectionBatch rtdetr_batch(std::vector<Detection> detections) {
  DetectionBatch batch = detection_batch(std::move(detections));
  batch.results[0].protocol = "rtdetr_detection_raw";
  return batch;
}

Mask binary_mask(int width, int height, std::vector<std::uint8_t> pixels) {
  const DeviceContext cpu;
  return Mask::binary(cpu, width, height, pixels.data(), pixels.size());
}

SegmentationBatch segmentation_batch(std::vector<InstanceSegmentation> instances) {
  SegmentationBatch batch;
  batch.instances = std::move(instances);
  batch.original_width = 640;
  batch.original_height = 480;
  batch.protocol = "yolov8_seg_raw";
  return batch;
}

InstanceSegmentation instance(int class_id, float confidence, BoundingBox area, Mask mask) {
  InstanceSegmentation value;
  value.detection = detection(class_id, confidence, area);
  value.mask = std::move(mask);
  return value;
}

ClassificationBatch classification_batch(std::vector<Classification> labels, int num_classes = 1000) {
  ClassificationResult result;
  result.protocol = "classification_logits_raw";
  result.score_type = "logits";
  result.num_classes = num_classes;
  result.top_k = static_cast<int>(labels.size());
  result.labels = std::move(labels);
  ClassificationBatch batch;
  batch.results.push_back(std::move(result));
  return batch;
}

Classification label(int class_id, float score) {
  Classification value;
  value.class_id = class_id;
  value.score = score;
  return value;
}

ObbBatch obb_batch(std::vector<ObbObject> objects) {
  ObbResult result;
  result.protocol = "yolov8_obb_raw";
  result.image_width = 1024;
  result.image_height = 1024;
  result.num_classes = 15;
  result.objects = std::move(objects);
  ObbBatch batch;
  batch.results.push_back(std::move(result));
  return batch;
}

ObbObject obb_object(int class_id, float score, OrientedBox area) {
  ObbObject object;
  object.class_id = class_id;
  object.score = score;
  object.box = area;
  return object;
}

PoseBatch pose_batch(std::vector<PoseObject> objects) {
  PoseResult result;
  result.protocol = "yolov8_pose_raw";
  result.image_width = 640;
  result.image_height = 480;
  result.num_classes = 1;
  result.objects = std::move(objects);
  PoseBatch batch;
  batch.results.push_back(std::move(result));
  return batch;
}

PoseObject pose_object(float score, float cx, float cy, std::vector<Keypoint> keypoints) {
  PoseObject object;
  object.class_id = 0;
  object.score = score;
  object.cx = cx;
  object.cy = cy;
  object.width = 100.f;
  object.height = 200.f;
  object.keypoints = std::move(keypoints);
  return object;
}

Keypoint keypoint(float x, float y, float confidence) {
  Keypoint value;
  value.x = x;
  value.y = y;
  value.confidence = confidence;
  value.inside_image = true;
  return value;
}

SemanticSegmentationResult semantic(int width, int height, int num_classes,
                                    std::vector<std::int32_t> class_ids) {
  SemanticSegmentationResult result;
  result.protocol = "deeplabv3_semantic_seg_raw";
  result.output_name = "out";
  result.width = width;
  result.height = height;
  result.original_width = width;
  result.original_height = height;
  result.num_classes = num_classes;
  result.logits_width = width;
  result.logits_height = height;
  result.class_ids = std::move(class_ids);
  return result;
}

ExecutionInfo execution(ExecutionMode mode, DeployStatus status, bool executed = true) {
  ExecutionInfo info;
  info.mode = mode;
  info.status = status;
  info.requested = true;
  info.executed = executed;
  info.device = mode == ExecutionMode::Cpu ? "cpu" : "cuda";
  return info;
}

}  // namespace

TEST(DeployStatusVocabulary, RoundTripsEveryState) {
  for (const DeployStatus status :
       {DeployStatus::Pass, DeployStatus::Warn, DeployStatus::Fail, DeployStatus::NotRun,
        DeployStatus::Unsupported}) {
    EXPECT_EQ(vie::deploy::deploy_status_from_string(vie::deploy::to_string(status)), status);
  }
  EXPECT_EQ(std::string(vie::deploy::to_string(DeployStatus::NotRun)), "NOT_RUN");
  EXPECT_EQ(std::string(vie::deploy::to_string(DeployStatus::Unsupported)), "UNSUPPORTED");
  EXPECT_EQ(std::string(vie::deploy::to_string(ExecutionMode::StrictCuda)), "strict_cuda");
  EXPECT_EQ(std::string(vie::deploy::to_string(ExecutionMode::CudaCpuFallback)),
            "cuda_cpu_fallback");
  EXPECT_STREQ(vie::deploy::deployment_exit_code_name(DeployExitCode::StrictCudaFailed),
               "STRICT_CUDA_FAILED");
  EXPECT_EQ(vie::deploy::deployment_exit_code_from_int(9),
            DeployExitCode::NumericalValidationFailed);
  EXPECT_EQ(vie::deploy::deployment_exit_code_from_int(11), DeployExitCode::NotExecuted);
}

TEST(DeployTaskVocabulary, NamesAndSupportFollowTheProtocol) {
  EXPECT_EQ(vie::deploy::deployment_task_name(TaskType::Detection, "yolov8_detect_raw"),
            "detection");
  EXPECT_EQ(vie::deploy::deployment_task_name(TaskType::Detection, "rtdetr_detection_raw"),
            "rtdetr_detection");
  EXPECT_EQ(vie::deploy::deployment_task_name(TaskType::Segmentation, "yolov8_seg_raw"),
            "instance_segmentation");
  EXPECT_EQ(vie::deploy::deployment_task_name(TaskType::Classification,
                                              "classification_logits_raw"),
            "classification");
  EXPECT_EQ(vie::deploy::deployment_task_name(TaskType::Obb, "yolov8_obb_raw"), "obb");
  EXPECT_EQ(vie::deploy::deployment_task_name(TaskType::Pose, "yolov8_pose_raw"), "pose");
  EXPECT_EQ(vie::deploy::deployment_task_name(TaskType::SemanticSegmentation,
                                              "deeplabv3_semantic_seg_raw"),
            "semantic_segmentation");
  EXPECT_TRUE(vie::deploy::is_rtdetr_protocol("rtdetr_detection_raw"));
  EXPECT_FALSE(vie::deploy::is_rtdetr_protocol("yolov8_detect_raw"));
  EXPECT_TRUE(vie::deploy::is_supported_deploy_task(TaskType::Pose, "yolov8_pose_raw"));
  EXPECT_FALSE(vie::deploy::is_supported_deploy_task(TaskType::Unknown, ""));
}

TEST(DeployManifestSignatures, RecordInputOutputAndDynamicAxes) {
  ModelManifest manifest;
  manifest.input.name = "images";
  manifest.input.dtype = vie::DataType::Fp32;
  manifest.input.shape = {1, 3, 640, 640};
  manifest.input.layout = vie::Layout::Nchw;
  manifest.input.color = "rgb";
  manifest.input.normalization = "scale_0_1";
  manifest.input.resize = "letterbox";
  vie::OutputDesc output;
  output.name = "predictions";
  output.dtype = vie::DataType::Fp32;
  output.shape = {1, -1, 8400};
  manifest.outputs.push_back(output);
  EXPECT_EQ(vie::deploy::manifest_input_signature(manifest),
            "images:fp32:1x3x640x640:nchw:rgb:scale_0_1:letterbox:?");
  EXPECT_EQ(vie::deploy::manifest_output_signature(manifest), "predictions:fp32:1x?x8400");

  ModelManifest empty;
  EXPECT_EQ(vie::deploy::manifest_input_signature(empty), "?:unknown:?:unknown:?:?:?:?");
}

TEST(DeployManifestCriticalFields, CoverTaskSpecificContracts) {
  const auto contains = [](const std::vector<std::string>& fields, const std::string& field) {
    return std::find(fields.begin(), fields.end(), field) != fields.end();
  };
  const std::vector<std::string> detection =
      vie::deploy::manifest_critical_fields(TaskType::Detection);
  EXPECT_TRUE(contains(detection, "input.color"));
  EXPECT_TRUE(contains(detection, "decoder.box_format"));
  EXPECT_TRUE(contains(detection, "decoder.box_decode"));

  const std::vector<std::string> classification =
      vie::deploy::manifest_critical_fields(TaskType::Classification);
  EXPECT_TRUE(contains(classification, "classification.output_name"));
  EXPECT_TRUE(contains(classification, "classification.score_type"));
  EXPECT_FALSE(contains(classification, "decoder.box_format"));

  const std::vector<std::string> semantic =
      vie::deploy::manifest_critical_fields(TaskType::SemanticSegmentation);
  EXPECT_TRUE(contains(semantic, "semantic_segmentation.logits_semantics"));
  EXPECT_FALSE(contains(semantic, "decoder.box_format"));

  const std::vector<std::string> pose = vie::deploy::manifest_critical_fields(TaskType::Pose);
  EXPECT_TRUE(contains(pose, "pose.output_name"));
  EXPECT_TRUE(contains(pose, "pose.keypoint_count"));

  // OBB and pose decoders never read decoder.box_decode, so a manifest that
  // runs correctly must not be reported as critically unresolved for it.
  const std::vector<std::string> obb = vie::deploy::manifest_critical_fields(TaskType::Obb);
  EXPECT_TRUE(contains(obb, "obb.angle_unit"));
  EXPECT_FALSE(contains(obb, "decoder.box_decode"));
  EXPECT_FALSE(contains(pose, "decoder.box_decode"));
}

TEST(DeployPlacement, StrictCudaRequiresEveryNodeOnCuda) {
  OrtProfileStats stats;
  stats.total_node_events = 10;
  stats.cuda_node_events = 10;
  const PlacementInfo pass = vie::deploy::placement_from_profile("profile.json", stats, true);
  EXPECT_EQ(pass.status, DeployStatus::Pass);
  EXPECT_TRUE(pass.gpu_only());
  EXPECT_EQ(pass.classification, "all_cuda");

  stats.cuda_node_events = 9;
  stats.cpu_node_events = 1;
  OrtNodeEvent cpu_event;
  cpu_event.name = "Conv_12";
  cpu_event.provider = "CPUExecutionProvider";
  cpu_event.provider_class = OrtProviderClass::Cpu;
  stats.node_events.push_back(cpu_event);
  const PlacementInfo fail = vie::deploy::placement_from_profile("profile.json", stats, true);
  EXPECT_EQ(fail.status, DeployStatus::Fail);
  EXPECT_FALSE(fail.gpu_only());
  EXPECT_EQ(fail.classification, "cpu_ep_fallback");
  ASSERT_EQ(fail.cpu_node_names.size(), 1u);
  EXPECT_EQ(fail.cpu_node_names[0], "Conv_12");
}

TEST(DeployPlacement, IncompleteProfileNeverPassesStrict) {
  OrtProfileStats stats;
  stats.total_node_events = 8;
  stats.cuda_node_events = 8;
  stats.incomplete = true;
  const PlacementInfo info = vie::deploy::placement_from_profile("profile.json", stats, true);
  EXPECT_EQ(info.status, DeployStatus::Warn);
  EXPECT_FALSE(info.gpu_only());
}

TEST(DeployPlacement, FallbackAuditsCpuNodesWithoutFailing) {
  OrtProfileStats stats;
  stats.total_node_events = 10;
  stats.cuda_node_events = 7;
  stats.cpu_node_events = 3;
  const PlacementInfo info = vie::deploy::placement_from_profile("profile.json", stats, false);
  EXPECT_EQ(info.status, DeployStatus::Pass);
  EXPECT_EQ(info.cpu_nodes, 3u);
  EXPECT_EQ(info.classification, "cpu_ep_fallback");
  EXPECT_FALSE(info.gpu_only());

  const PlacementInfo missing = vie::deploy::placement_unavailable("profile_missing");
  EXPECT_EQ(missing.status, DeployStatus::NotRun);
  EXPECT_FALSE(missing.audited);
  EXPECT_EQ(missing.classification, "profile_missing");
}

TEST(DeployDetectionComparison, IdenticalAndToleranceBandsAreDistinct) {
  const DetectionBatch reference = detection_batch(
      {detection(1, 0.9f, box(10, 20, 110, 220)), detection(2, 0.8f, box(200, 30, 300, 130))});
  const ValidationInfo identical = vie::deploy::compare_detection_results(reference, reference, false);
  EXPECT_EQ(identical.status, DeployStatus::Pass);
  EXPECT_EQ(identical.category, "completely_equal");

  DetectionBatch shifted = reference;
  shifted.results[0].detections[0].box = box(10.5f, 20.5f, 110.5f, 220.5f);
  shifted.results[0].detections[0].confidence = 0.9005f;
  const ValidationInfo within = vie::deploy::compare_detection_results(reference, shifted, false);
  EXPECT_EQ(within.status, DeployStatus::Pass);
  EXPECT_EQ(within.category, "within_tolerance");

  DetectionBatch moved = reference;
  moved.results[0].detections[0].box = box(40, 50, 140, 250);
  const ValidationInfo mismatch =
      vie::deploy::compare_detection_results(reference, moved, false);
  EXPECT_EQ(mismatch.status, DeployStatus::Fail);
  EXPECT_EQ(mismatch.category, "mismatch");
}

TEST(DeployDetectionComparison, MissingOneOfManyIsASemanticWarning) {
  std::vector<Detection> many;
  for (int index = 0; index < 10; ++index) {
    many.push_back(detection(1, 0.9f - 0.01f * static_cast<float>(index),
                             box(static_cast<float>(index * 40), 10, static_cast<float>(index * 40 + 30),
                                 100)));
  }
  const DetectionBatch reference = detection_batch(many);
  many.pop_back();
  const DetectionBatch candidate = detection_batch(many);
  const ValidationInfo info = vie::deploy::compare_detection_results(reference, candidate, false);
  EXPECT_EQ(info.status, DeployStatus::Warn);
  EXPECT_EQ(info.category, "semantic_difference");
}

TEST(DeployDetectionComparison, RtdetrRequiresQueryAlignment) {
  const DetectionBatch reference =
      rtdetr_batch({detection(3, 0.7f, box(10, 10, 60, 90), 17)});
  DetectionBatch shifted = reference;
  shifted.results[0].detections[0].query_index = 42;
  const ValidationInfo mismatch =
      vie::deploy::compare_detection_results(reference, shifted, true);
  EXPECT_EQ(mismatch.status, DeployStatus::Fail);
  EXPECT_EQ(mismatch.category, "mismatch");
  EXPECT_NE(mismatch.summary.find("query"), std::string::npos) << mismatch.summary;

  DetectionBatch unidentified = reference;
  unidentified.results[0].detections[0].query_index = -1;
  const ValidationInfo unavailable =
      vie::deploy::compare_detection_results(reference, unidentified, true);
  EXPECT_EQ(unavailable.status, DeployStatus::Fail);
  EXPECT_NE(unavailable.summary.find("not recorded"), std::string::npos);
}

TEST(DeploySegmentationComparison, MasksAreComparedNotOnlyBoxes) {
  const Mask first = binary_mask(4, 4, {1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1});
  const SegmentationBatch reference =
      segmentation_batch({instance(0, 0.9f, box(10, 10, 90, 90), first)});
  const ValidationInfo identical =
      vie::deploy::compare_segmentation_results(reference, reference);
  EXPECT_EQ(identical.status, DeployStatus::Pass);
  EXPECT_EQ(identical.category, "completely_equal");
  EXPECT_DOUBLE_EQ(identical.metrics.at("min_mask_iou"), 1.0);

  SegmentationBatch different_mask = reference;
  different_mask.instances[0].mask =
      binary_mask(4, 4, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1});
  const ValidationInfo mismatch =
      vie::deploy::compare_segmentation_results(reference, different_mask);
  EXPECT_EQ(mismatch.status, DeployStatus::Fail);

  SegmentationBatch resized = reference;
  resized.instances[0].mask = binary_mask(2, 2, {1, 1, 1, 1});
  const ValidationInfo box_only = vie::deploy::compare_segmentation_results(reference, resized);
  EXPECT_EQ(box_only.status, DeployStatus::Warn);
  EXPECT_EQ(box_only.category, "semantic_difference");
  EXPECT_EQ(box_only.details.at("mask_comparison"), "box_only_size_mismatch");

  const SegmentationBatch empty = segmentation_batch({});
  EXPECT_EQ(vie::deploy::compare_segmentation_results(empty, empty).status, DeployStatus::Pass);
}

TEST(DeployClassificationComparison, RankSwapIsNotAPass) {
  const ClassificationBatch reference =
      classification_batch({label(7, 2.0f), label(3, 1.5f), label(9, 1.0f)});
  const ValidationInfo identical =
      vie::deploy::compare_classification_results(reference, reference);
  EXPECT_EQ(identical.status, DeployStatus::Pass);
  EXPECT_EQ(identical.category, "completely_equal");

  const ClassificationBatch swapped =
      classification_batch({label(7, 2.0f), label(9, 1.5f), label(3, 1.0f)});
  const ValidationInfo warn =
      vie::deploy::compare_classification_results(reference, swapped);
  EXPECT_EQ(warn.status, DeployStatus::Warn);
  EXPECT_EQ(warn.category, "semantic_difference");

  const ClassificationBatch different =
      classification_batch({label(4, 2.0f), label(3, 1.5f), label(9, 1.0f)});
  EXPECT_EQ(vie::deploy::compare_classification_results(reference, different).status,
            DeployStatus::Fail);
}

TEST(DeployObbComparison, AngleEquivalenceIsNotAnError) {
  OrientedBox area;
  area.cx = 100.f;
  area.cy = 100.f;
  area.width = 40.f;
  area.height = 20.f;
  const ObbBatch reference = obb_batch({obb_object(3, 0.8f, area)});

  const ValidationInfo identical = vie::deploy::compare_obb_results(reference, reference);
  EXPECT_EQ(identical.status, DeployStatus::Pass);
  EXPECT_EQ(identical.category, "completely_equal");

  OrientedBox equivalent;
  equivalent.cx = 100.f;
  equivalent.cy = 100.f;
  equivalent.width = 20.f;
  equivalent.height = 40.f;
  equivalent.angle = static_cast<float>(kPi / 2.0);
  const ObbBatch rotated = obb_batch({obb_object(3, 0.8f, equivalent)});
  const ValidationInfo same_shape = vie::deploy::compare_obb_results(reference, rotated);
  EXPECT_EQ(same_shape.status, DeployStatus::Pass);

  OrientedBox moved = area;
  moved.cx += 10.f;
  const ObbBatch shifted = obb_batch({obb_object(3, 0.8f, moved)});
  EXPECT_EQ(vie::deploy::compare_obb_results(reference, shifted).status, DeployStatus::Fail);
}

TEST(DeployPoseComparison, KeypointsHaveTheirOwnTolerance) {
  const PoseBatch reference =
      pose_batch({pose_object(0.9f, 100.f, 120.f, {keypoint(90.f, 100.f, 0.9f),
                                                   keypoint(110.f, 100.f, 0.8f)})});
  const ValidationInfo identical = vie::deploy::compare_pose_results(reference, reference);
  EXPECT_EQ(identical.status, DeployStatus::Pass);
  EXPECT_EQ(identical.category, "completely_equal");

  PoseBatch within = reference;
  within.results[0].objects[0].keypoints[1].x += 0.4f;
  EXPECT_EQ(vie::deploy::compare_pose_results(reference, within).status, DeployStatus::Pass);

  PoseBatch moved = reference;
  moved.results[0].objects[0].keypoints[0].x += 2.f;
  EXPECT_EQ(vie::deploy::compare_pose_results(reference, moved).status, DeployStatus::Fail);

  PoseBatch fewer = reference;
  fewer.results[0].objects[0].keypoints.pop_back();
  const ValidationInfo not_comparable = vie::deploy::compare_pose_results(reference, fewer);
  EXPECT_EQ(not_comparable.status, DeployStatus::NotRun);
  EXPECT_EQ(not_comparable.category, "not_comparable");
}

TEST(DeploySemanticComparison, PixelAgreementBands) {
  const SemanticSegmentationResult reference =
      semantic(4, 2, 3, {0, 0, 1, 1, 2, 2, 0, 0});
  const ValidationInfo identical = vie::deploy::compare_semantic_results(reference, reference);
  EXPECT_EQ(identical.status, DeployStatus::Pass);
  EXPECT_EQ(identical.category, "completely_equal");

  SemanticSegmentationResult fail_map = reference;
  fail_map.class_ids[0] = 1;  // 7/8 = 0.875 agreement, below the 0.95 warning band
  const ValidationInfo low = vie::deploy::compare_semantic_results(reference, fail_map);
  EXPECT_EQ(low.status, DeployStatus::Fail);

  const SemanticSegmentationResult big_reference =
      semantic(100, 1, 4, std::vector<std::int32_t>(100, 0));
  SemanticSegmentationResult mostly = big_reference;
  mostly.class_ids[0] = 1;
  mostly.class_ids[1] = 1;
  mostly.class_ids[2] = 1;  // 97/100 agreement
  const ValidationInfo semantic_warn = vie::deploy::compare_semantic_results(big_reference, mostly);
  EXPECT_EQ(semantic_warn.status, DeployStatus::Warn);
  EXPECT_EQ(semantic_warn.category, "semantic_difference");

  SemanticSegmentationResult resized = reference;
  resized.width = 2;
  resized.height = 2;
  resized.class_ids = {0, 0, 1, 1};
  EXPECT_EQ(vie::deploy::compare_semantic_results(reference, resized).status,
            DeployStatus::NotRun);
}

TEST(DeployPayloadComparison, DispatchesOnTheTask) {
  TaskPayload reference;
  reference.task = TaskType::Detection;
  reference.protocol = "yolov8_detect_raw";
  reference.detection = detection_batch({detection(1, 0.9f, box(1, 1, 10, 10))});
  const ValidationInfo info = vie::deploy::compare_payloads(reference, reference);
  EXPECT_EQ(info.status, DeployStatus::Pass);
  EXPECT_EQ(info.comparator, "detection_iou");

  TaskPayload unknown;
  unknown.task = TaskType::Unknown;
  EXPECT_EQ(vie::deploy::compare_payloads(unknown, unknown).status, DeployStatus::NotRun);
}

TEST(DeployFinalize, PassesAndWarnsStayDistinct) {
  DeploymentReport pass;
  pass.requested_modes = {ExecutionMode::Cpu};
  pass.executions[ExecutionMode::Cpu] = execution(ExecutionMode::Cpu, DeployStatus::Pass);
  vie::deploy::finalize_report(pass);
  EXPECT_EQ(pass.overall_status, DeployStatus::Pass);
  EXPECT_EQ(pass.exit_code, DeployExitCode::Ok);

  DeploymentReport warn;
  warn.requested_modes = {ExecutionMode::StrictCuda};
  warn.executions[ExecutionMode::StrictCuda] =
      execution(ExecutionMode::StrictCuda, DeployStatus::Warn);
  vie::deploy::finalize_report(warn);
  EXPECT_EQ(warn.overall_status, DeployStatus::Warn);
  EXPECT_EQ(warn.exit_code, DeployExitCode::Ok);
}

TEST(DeployFinalize, CpuFailureNamesItsStage) {
  DeploymentReport report;
  report.requested_modes = {ExecutionMode::Cpu};
  report.executions[ExecutionMode::Cpu] =
      execution(ExecutionMode::Cpu, DeployStatus::Fail);
  vie::deploy::finalize_report(report);
  EXPECT_EQ(report.overall_status, DeployStatus::Fail);
  EXPECT_EQ(report.exit_code, DeployExitCode::CpuExecutionFailed);
  EXPECT_NE(report.overall_reason.find("cpu"), std::string::npos) << report.overall_reason;
}

TEST(DeployFinalize, FallbackSuccessNeverMasksStrictFailure) {
  DeploymentReport report;
  report.requested_modes = {ExecutionMode::Cpu, ExecutionMode::StrictCuda,
                            ExecutionMode::CudaCpuFallback};
  report.executions[ExecutionMode::Cpu] = execution(ExecutionMode::Cpu, DeployStatus::Pass);
  report.executions[ExecutionMode::StrictCuda] =
      execution(ExecutionMode::StrictCuda, DeployStatus::Fail);
  report.executions[ExecutionMode::CudaCpuFallback] =
      execution(ExecutionMode::CudaCpuFallback, DeployStatus::Pass);
  vie::deploy::finalize_report(report);
  EXPECT_EQ(report.overall_status, DeployStatus::Fail);
  EXPECT_EQ(report.exit_code, DeployExitCode::StrictCudaFailed);
}

TEST(DeployFinalize, NumericalAndEnvironmentFailuresHaveTheirOwnCodes) {
  DeploymentReport numerical;
  numerical.requested_modes = {ExecutionMode::Cpu, ExecutionMode::StrictCuda};
  numerical.executions[ExecutionMode::Cpu] = execution(ExecutionMode::Cpu, DeployStatus::Pass);
  numerical.executions[ExecutionMode::StrictCuda] =
      execution(ExecutionMode::StrictCuda, DeployStatus::Pass);
  ValidationInfo failed;
  failed.status = DeployStatus::Fail;
  failed.category = "mismatch";
  numerical.validation.push_back(failed);
  vie::deploy::finalize_report(numerical);
  EXPECT_EQ(numerical.exit_code, DeployExitCode::NumericalValidationFailed);
  EXPECT_EQ(numerical.overall_status, DeployStatus::Fail);

  DeploymentReport unsupported;
  unsupported.requested_modes = {ExecutionMode::Cpu, ExecutionMode::StrictCuda};
  unsupported.executions[ExecutionMode::Cpu] = execution(ExecutionMode::Cpu, DeployStatus::Pass);
  ExecutionInfo missing = execution(ExecutionMode::StrictCuda, DeployStatus::Unsupported);
  missing.executed = false;
  missing.unsupported_reason = "this build has no ONNX Runtime CUDA backend";
  unsupported.executions[ExecutionMode::StrictCuda] = missing;
  vie::deploy::finalize_report(unsupported);
  EXPECT_EQ(unsupported.exit_code, DeployExitCode::EnvironmentUnsupported);
  EXPECT_EQ(unsupported.overall_status, DeployStatus::Unsupported);

  DeploymentReport none;
  none.requested_modes = {ExecutionMode::Cpu};
  none.executions[ExecutionMode::Cpu] = execution(ExecutionMode::Cpu, DeployStatus::NotRun, false);
  vie::deploy::finalize_report(none);
  EXPECT_EQ(none.exit_code, DeployExitCode::NotExecuted);
  EXPECT_EQ(none.overall_status, DeployStatus::NotRun);
}

TEST(DeployFinalize, FatalSetupErrorKeepsItsExitCode) {
  DeploymentReport report;
  report.fatal_error = "cannot read manifest";
  report.exit_code = DeployExitCode::InvalidManifest;
  vie::deploy::finalize_report(report);
  EXPECT_EQ(report.overall_status, DeployStatus::Fail);
  EXPECT_EQ(report.exit_code, DeployExitCode::InvalidManifest);
  EXPECT_EQ(report.overall_reason, "cannot read manifest");
}

TEST(DeployReportJson, SchemaTwoCarriesEveryModeAndLegacyFields) {
  DeploymentReport report;
  report.generated_at_utc = "2026-11-30T00:00:00Z";
  report.model = "testdata/onnx/yolov8n.onnx";
  report.manifest = "testdata/deploy_manifests/yolov8n_detection.json";
  report.image = "testdata/images/bus.ppm";
  report.model_name = "yolov8n";
  report.task = "detection";
  report.protocol = "yolov8_detect_raw";
  report.input_signature = "images:fp32:1x3x640x640";
  report.output_signature = "predictions:fp32:1x84x8400";
  report.requested_modes = {ExecutionMode::Cpu, ExecutionMode::StrictCuda};
  ExecutionInfo cpu = execution(ExecutionMode::Cpu, DeployStatus::Pass);
  cpu.execution_device = "cpu";
  TaskPayload payload;
  payload.task = TaskType::Detection;
  payload.protocol = "yolov8_detect_raw";
  payload.detection = detection_batch({detection(1, 0.9f, box(1, 2, 30, 40))});
  cpu.payload = payload;
  cpu.result_captured = true;
  report.executions[ExecutionMode::Cpu] = cpu;
  ExecutionInfo strict = execution(ExecutionMode::StrictCuda, DeployStatus::Fail);
  strict.session_status = DeployStatus::Fail;
  strict.session_error = "fallback to CPU EP has been disabled";
  strict.inference_status = DeployStatus::NotRun;
  strict.placement = vie::deploy::placement_unavailable("session_create_failed");
  report.executions[ExecutionMode::StrictCuda] = strict;
  report.primary_mode = ExecutionMode::Cpu;
  vie::deploy::finalize_report(report);

  const json document = json::parse(vie::deploy::deployment_report_to_json(report));
  EXPECT_EQ(document.at("schema_version"), "2.0");
  EXPECT_EQ(document.at("task"), "detection");
  ASSERT_TRUE(document.contains("execution"));
  EXPECT_TRUE(document.at("execution").contains("cpu"));
  EXPECT_TRUE(document.at("execution").contains("strict_cuda"));
  EXPECT_TRUE(document.at("execution").contains("cuda_cpu_fallback"));
  EXPECT_TRUE(document.at("execution").at("cuda_cpu_fallback").is_null());
  EXPECT_EQ(document.at("execution").at("cpu").at("status"), "PASS");
  EXPECT_EQ(document.at("execution").at("strict_cuda").at("session_create").at("status"), "FAIL");
  EXPECT_EQ(document.at("execution").at("strict_cuda").at("placement").at("classification"),
            "session_create_failed");
  EXPECT_EQ(document.at("execution").at("cpu").at("result").at("count"), 1);
  EXPECT_EQ(document.at("execution").at("cpu").at("result").at("detections").at(0).at("class_id"),
            1);
  ASSERT_TRUE(document.contains("validation"));
  EXPECT_TRUE(document.at("validation").is_array());
  EXPECT_EQ(document.at("summary").at("status"), "FAIL");
  EXPECT_EQ(document.at("summary").at("exit_code"), 7);
  EXPECT_EQ(document.at("summary").at("exit_code_name"), "STRICT_CUDA_FAILED");
  EXPECT_EQ(document.at("device"), "cpu");
  EXPECT_EQ(document.at("strict_cuda"), false);
  EXPECT_TRUE(document.contains("session_create"));
  EXPECT_TRUE(document.contains("latency_ms"));
  EXPECT_TRUE(document.contains("detections"));
}

TEST(DeployReportJson, UnsupportedAndNotRunAreNotSerializedAsPass) {
  DeploymentReport report;
  report.requested_modes = {ExecutionMode::StrictCuda};
  ExecutionInfo unsupported = execution(ExecutionMode::StrictCuda, DeployStatus::Unsupported, false);
  unsupported.unsupported_reason = "no CUDA device is available";
  report.executions[ExecutionMode::StrictCuda] = unsupported;
  vie::deploy::finalize_report(report);
  json document = json::parse(vie::deploy::deployment_report_to_json(report));
  EXPECT_EQ(document.at("execution").at("strict_cuda").at("status"), "UNSUPPORTED");
  EXPECT_EQ(document.at("summary").at("status"), "UNSUPPORTED");
  EXPECT_EQ(document.at("summary").at("exit_code"), 10);

  DeploymentReport none;
  none.requested_modes = {ExecutionMode::CudaCpuFallback};
  none.executions[ExecutionMode::CudaCpuFallback] =
      execution(ExecutionMode::CudaCpuFallback, DeployStatus::NotRun, false);
  vie::deploy::finalize_report(none);
  document = json::parse(vie::deploy::deployment_report_to_json(none));
  EXPECT_EQ(document.at("summary").at("status"), "NOT_RUN");
  EXPECT_EQ(document.at("summary").at("exit_code"), 11);
}

TEST(DeployReportJson, SemanticMapAndManifestStatusAreExplicit) {
  DeploymentReport report;
  report.task = "semantic_segmentation";
  report.protocol = "deeplabv3_semantic_seg_raw";
  report.manifest_status.source = "user";
  report.manifest_status.unresolved_fields = {"outputs.0.layout"};
  report.manifest_status.critical_unresolved = false;
  report.limitations = {"CPU and CUDA sessions are executed independently"};
  report.requested_modes = {ExecutionMode::Cpu};
  ExecutionInfo cpu = execution(ExecutionMode::Cpu, DeployStatus::Pass);
  TaskPayload payload;
  payload.task = TaskType::SemanticSegmentation;
  payload.protocol = "deeplabv3_semantic_seg_raw";
  payload.semantic = semantic(2, 2, 3, {0, 1, 1, 2});
  cpu.payload = payload;
  cpu.result_captured = true;
  report.executions[ExecutionMode::Cpu] = cpu;
  vie::deploy::finalize_report(report);

  const json document = json::parse(vie::deploy::deployment_report_to_json(report));
  const json& result = document.at("execution").at("cpu").at("result");
  EXPECT_EQ(result.at("kind"), "semantic_class_map");
  EXPECT_EQ(result.at("class_histogram").at("0"), 1);
  EXPECT_EQ(result.at("class_histogram").at("1"), 2);
  EXPECT_EQ(document.at("manifest_status").at("unresolved_fields").at(0), "outputs.0.layout");
  EXPECT_EQ(document.at("limitations").at(0),
            "CPU and CUDA sessions are executed independently");
}
