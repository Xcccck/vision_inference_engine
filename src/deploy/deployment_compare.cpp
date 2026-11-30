// Phase 17 task-specific comparisons. Each task keeps its own semantics:
// detection matches boxes by IoU, RT-DETR additionally requires query
// alignment, classification compares the ranked label sequence, OBB compares
// rotated polygons and angle equivalence, pose compares boxes plus keypoints,
// instance segmentation compares boxes plus masks, and semantic segmentation
// compares dense class maps.
//
// The labels "completely_equal", "within_tolerance", "semantic_difference",
// "mismatch" and "not_comparable" are kept distinct on purpose: a WARN is not
// a PASS and a non-comparable pair is never reported as equal.

#include "vie/deploy/deployment_report.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <vector>

namespace vie::deploy {
namespace {

constexpr double kBoxCornerTolerancePx = 1.0;
constexpr double kScoreTolerance = 1e-3;
constexpr double kExactTolerance = 1e-9;
constexpr double kMatchIou = 0.5;
constexpr double kStrictMaskIou = 0.99;
constexpr double kStrictPixelAgreement = 0.99;
constexpr double kSemanticWarnAgreement = 0.95;
constexpr double kKeypointTolerancePx = 0.5;
constexpr double kObbAngleToleranceRad = 1e-3;
constexpr double kObbIouTolerance = 0.99;
constexpr double kPi = 3.14159265358979323846264338327950288;

double box_iou(const BoundingBox& a, const BoundingBox& b) {
  const double inter_w = std::max(0.0, std::min<double>(a.x2, b.x2) - std::max<double>(a.x1, b.x1));
  const double inter_h = std::max(0.0, std::min<double>(a.y2, b.y2) - std::max<double>(a.y1, b.y1));
  const double inter = inter_w * inter_h;
  const double area_a = std::max(0.0, static_cast<double>(a.x2 - a.x1)) *
                        std::max(0.0, static_cast<double>(a.y2 - a.y1));
  const double area_b = std::max(0.0, static_cast<double>(b.x2 - b.x1)) *
                        std::max(0.0, static_cast<double>(b.y2 - b.y1));
  const double uni = area_a + area_b - inter;
  return uni > 0.0 ? inter / uni : 0.0;
}

double box_corner_error(const BoundingBox& a, const BoundingBox& b) {
  return std::max({std::fabs(static_cast<double>(a.x1) - b.x1),
                   std::fabs(static_cast<double>(a.y1) - b.y1),
                   std::fabs(static_cast<double>(a.x2) - b.x2),
                   std::fabs(static_cast<double>(a.y2) - b.y2)});
}

// (width, height, angle) and (height, width, angle + pi/2) describe the same
// corner set, so the equivalent representation is not an error.
double angle_distance(double a, double b) {
  double wrapped = std::fmod(a - b, kPi);
  if (wrapped < 0.0) wrapped += kPi;
  return std::min(wrapped, kPi - wrapped);
}

double angle_error(double a, double b) {
  return std::min(angle_distance(a, b), angle_distance(a, b + kPi / 2.0));
}

// Size error follows the angle representation that actually matches: swapping
// width and height is only an error when the angle stays the same.
double obb_size_error(const OrientedBox& a, const OrientedBox& b) {
  const double direct = std::max(std::fabs(static_cast<double>(a.width) - b.width),
                                 std::fabs(static_cast<double>(a.height) - b.height));
  const double swapped = std::max(std::fabs(static_cast<double>(a.width) - b.height),
                                  std::fabs(static_cast<double>(a.height) - b.width));
  return angle_distance(a.angle, b.angle + kPi / 2.0) < angle_distance(a.angle, b.angle)
             ? swapped
             : direct;
}

double obb_iou(const OrientedBox& a, const OrientedBox& b) {
  try {
    return rotated_intersection_over_union(a, b);
  } catch (const std::exception&) {
    return 0.0;
  }
}

struct IndexMatch {
  int reference = -1;
  int candidate = -1;
  double iou = 0.0;
};

std::vector<int> order_by_confidence(const std::vector<double>& scores) {
  std::vector<int> order(scores.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](int a, int b) { return scores[static_cast<std::size_t>(a)] >
                                              scores[static_cast<std::size_t>(b)]; });
  return order;
}

ValidationInfo not_comparable(const std::string& comparator, const std::string& reason) {
  ValidationInfo info;
  info.status = DeployStatus::NotRun;
  info.category = "not_comparable";
  info.comparator = comparator;
  info.comparable = false;
  info.summary = reason;
  info.details["reason"] = reason;
  return info;
}

struct HostMask {
  int width = 0;
  int height = 0;
  bool binary = true;
  std::vector<std::uint8_t> pixels;  // binarized predicate (non-zero = inside)
  std::vector<float> probability;
  std::size_t area = 0;
};

bool make_host_mask(const Mask& mask, HostMask& out, std::string& error) {
  if (mask.empty()) {
    error = "mask is empty";
    return false;
  }
  Mask host;
  try {
    host = mask.to_cpu();
  } catch (const std::exception& exception) {
    error = std::string("mask to_cpu failed: ") + exception.what();
    return false;
  }
  out.width = host.width();
  out.height = host.height();
  out.binary = host.kind() == MaskKind::Binary;
  const std::size_t pixels = static_cast<std::size_t>(out.width) * out.height;
  out.pixels.assign(pixels, 0);
  if (host.kind() == MaskKind::Binary) {
    const std::uint8_t* data = host.binary_data();
    if (data == nullptr) {
      error = "binary mask has no host data";
      return false;
    }
    for (std::size_t index = 0; index < pixels; ++index) out.pixels[index] = data[index] != 0 ? 1 : 0;
  } else {
    const float* data = host.probability_data();
    if (data == nullptr) {
      error = "probability mask has no host data";
      return false;
    }
    out.probability.assign(data, data + pixels);
    for (std::size_t index = 0; index < pixels; ++index) out.pixels[index] = data[index] > 0.f ? 1 : 0;
  }
  out.area = static_cast<std::size_t>(
      std::count(out.pixels.begin(), out.pixels.end(), static_cast<std::uint8_t>(1)));
  return true;
}

double mask_iou(const HostMask& a, const HostMask& b) {
  if (a.width != b.width || a.height != b.height) return 0.0;
  std::size_t intersection = 0;
  std::size_t united = 0;
  for (std::size_t index = 0; index < a.pixels.size(); ++index) {
    const bool in_a = a.pixels[index] != 0;
    const bool in_b = b.pixels[index] != 0;
    if (in_a && in_b) ++intersection;
    if (in_a || in_b) ++united;
  }
  return united == 0 ? 1.0 : static_cast<double>(intersection) / static_cast<double>(united);
}

double mask_agreement(const HostMask& a, const HostMask& b) {
  if (a.pixels.size() != b.pixels.size()) return 0.0;
  if (a.pixels.empty()) return 1.0;
  std::size_t equal = 0;
  for (std::size_t index = 0; index < a.pixels.size(); ++index) {
    if ((a.pixels[index] != 0) == (b.pixels[index] != 0)) ++equal;
  }
  return static_cast<double>(equal) / static_cast<double>(a.pixels.size());
}

double max_probability_error(const HostMask& a, const HostMask& b) {
  if (a.probability.empty() || b.probability.empty() ||
      a.probability.size() != b.probability.size()) {
    return 0.0;
  }
  double worst = 0.0;
  for (std::size_t index = 0; index < a.probability.size(); ++index) {
    worst = std::max(worst, std::fabs(static_cast<double>(a.probability[index]) - b.probability[index]));
  }
  return worst;
}

ValidationInfo finish_comparison(ValidationInfo info, bool all_exact, bool within_tolerance,
                                 bool semantic_difference, double matched_fraction) {
  if (within_tolerance) {
    info.category = all_exact ? "completely_equal" : "within_tolerance";
    info.status = DeployStatus::Pass;
    info.summary = all_exact ? "outputs are identical" : "outputs agree within the documented tolerance";
    return info;
  }
  if (semantic_difference && matched_fraction >= 0.9) {
    info.category = "semantic_difference";
    info.status = DeployStatus::Warn;
    info.summary = "outputs differ semantically but remain mostly aligned";
    return info;
  }
  info.category = "mismatch";
  info.status = DeployStatus::Fail;
  info.summary = "outputs do not agree within tolerance";
  return info;
}

}  // namespace

ValidationInfo compare_detection_results(const DetectionBatch& reference, const DetectionBatch& candidate,
                                         bool align_query_index) {
  const std::string comparator = align_query_index ? "rtdetr_query_alignment" : "detection_iou";
  if (reference.results.empty() || candidate.results.empty()) {
    return not_comparable(comparator, "one side produced no DetectionResult");
  }
  const DetectionResult& a = reference.results.front();
  const DetectionResult& b = candidate.results.front();
  if (a.protocol != b.protocol) {
    return not_comparable(comparator, "protocol mismatch: " + a.protocol + " vs " + b.protocol);
  }

  std::vector<double> a_scores;
  std::vector<double> b_scores;
  for (const Detection& detection : a.detections) a_scores.push_back(detection.confidence);
  for (const Detection& detection : b.detections) b_scores.push_back(detection.confidence);
  const std::vector<int> a_order = order_by_confidence(a_scores);

  std::vector<bool> used(b.detections.size(), false);
  std::vector<IndexMatch> matches;
  double max_corner_error = 0.0;
  double max_score_error = 0.0;
  double min_matched_iou = 1.0;
  int query_mismatches = 0;
  int query_unavailable = 0;
  int class_mismatches = 0;
  if (align_query_index) {
    // RT-DETR keeps one query per slot. Two near-duplicate boxes can both pass
    // IoU matching in either order, so the query index -- not IoU -- decides
    // the correspondence.
    std::map<int, int> candidate_by_query;
    for (std::size_t bi = 0; bi < b.detections.size(); ++bi) {
      const int query = b.detections[bi].query_index;
      if (query < 0) {
        ++query_unavailable;
        continue;
      }
      candidate_by_query.emplace(query, static_cast<int>(bi));
    }
    for (const int ai : a_order) {
      const Detection& left = a.detections[static_cast<std::size_t>(ai)];
      if (left.query_index < 0) {
        ++query_unavailable;
        continue;
      }
      const auto found = candidate_by_query.find(left.query_index);
      if (found == candidate_by_query.end()) {
        ++query_mismatches;
        continue;
      }
      const int bi = found->second;
      if (used[static_cast<std::size_t>(bi)]) continue;
      used[static_cast<std::size_t>(bi)] = true;
      const Detection& right = b.detections[static_cast<std::size_t>(bi)];
      const double iou = box_iou(left.box, right.box);
      matches.push_back(IndexMatch{ai, bi, iou});
      min_matched_iou = std::min(min_matched_iou, iou);
      if (right.class_id != left.class_id) ++class_mismatches;
      max_corner_error = std::max(max_corner_error, box_corner_error(left.box, right.box));
      max_score_error =
          std::max(max_score_error, std::fabs(static_cast<double>(left.confidence) - right.confidence));
    }
  } else {
    for (const int ai : a_order) {
      const Detection& left = a.detections[static_cast<std::size_t>(ai)];
      int best = -1;
      double best_iou = 0.0;
      for (std::size_t bi = 0; bi < b.detections.size(); ++bi) {
        if (used[bi]) continue;
        const Detection& right = b.detections[bi];
        if (right.class_id != left.class_id) continue;
        const double value = box_iou(left.box, right.box);
        if (value >= best_iou) {
          best_iou = value;
          best = static_cast<int>(bi);
        }
      }
      if (best >= 0 && best_iou >= kMatchIou) {
        used[static_cast<std::size_t>(best)] = true;
        matches.push_back(IndexMatch{ai, best, best_iou});
        min_matched_iou = std::min(min_matched_iou, best_iou);
        const Detection& right = b.detections[static_cast<std::size_t>(best)];
        max_corner_error = std::max(max_corner_error, box_corner_error(left.box, right.box));
        max_score_error =
            std::max(max_score_error, std::fabs(static_cast<double>(left.confidence) - right.confidence));
      }
    }
  }

  const std::size_t matched = matches.size();
  const std::size_t unmatched_reference = a.detections.size() - matched;
  const std::size_t unmatched_candidate =
      b.detections.size() - static_cast<std::size_t>(std::count(used.begin(), used.end(), true));
  const std::size_t largest = std::max(a.detections.size(), b.detections.size());
  const double matched_fraction = largest == 0 ? 1.0 : static_cast<double>(matched) / largest;

  ValidationInfo info;
  info.comparator = comparator;
  info.comparable = true;
  info.metrics["reference_count"] = static_cast<double>(a.detections.size());
  info.metrics["candidate_count"] = static_cast<double>(b.detections.size());
  info.metrics["matched"] = static_cast<double>(matched);
  info.metrics["unmatched_reference"] = static_cast<double>(unmatched_reference);
  info.metrics["unmatched_candidate"] = static_cast<double>(unmatched_candidate);
  info.metrics["max_box_corner_error_px"] = max_corner_error;
  info.metrics["max_confidence_error"] = max_score_error;
  info.metrics["min_matched_iou"] = matched == 0 ? 0.0 : min_matched_iou;
  info.metrics["iou_threshold"] = kMatchIou;
  if (align_query_index) {
    info.metrics["query_index_mismatches"] = static_cast<double>(query_mismatches);
    info.metrics["query_index_unavailable"] = static_cast<double>(query_unavailable);
    info.metrics["class_mismatches"] = static_cast<double>(class_mismatches);
    info.details["query_alignment"] = query_mismatches == 0 ? "aligned" : "mismatched";
  }

  const bool all_matched = unmatched_reference == 0 && unmatched_candidate == 0;
  const bool query_ok = !align_query_index || (query_mismatches == 0 && query_unavailable == 0);
  const bool classes_ok = class_mismatches == 0;
  const bool within = all_matched && query_ok && classes_ok &&
                      max_corner_error <= kBoxCornerTolerancePx &&
                      max_score_error <= kScoreTolerance;
  const bool exact = all_matched && query_ok && classes_ok &&
                     max_corner_error <= kExactTolerance && max_score_error <= kExactTolerance;
  if (align_query_index && !query_ok) {
    info.status = DeployStatus::Fail;
    info.category = "mismatch";
    info.summary = query_unavailable > 0
                       ? "query indices were not recorded on one side"
                       : "matched detections come from different query indices";
    return info;
  }
  // A missing query is a query mismatch, not a semantic difference; only the
  // IoU-matched path may degrade one unmatched box to WARN.
  const bool semantic = !align_query_index && !within && !all_matched &&
                        unmatched_reference <= 1 && unmatched_candidate <= 1;
  return finish_comparison(std::move(info), exact, within, semantic, matched_fraction);
}

ValidationInfo compare_segmentation_results(const SegmentationBatch& reference,
                                            const SegmentationBatch& candidate) {
  const std::string comparator = "instance_mask_iou";
  if (reference.instances.empty() && candidate.instances.empty()) {
    ValidationInfo info;
    info.comparator = comparator;
    info.comparable = true;
    info.category = "completely_equal";
    info.status = DeployStatus::Pass;
    info.summary = "both sides produced no instances";
    info.metrics["reference_count"] = 0;
    info.metrics["candidate_count"] = 0;
    return info;
  }
  if (reference.protocol != candidate.protocol) {
    return not_comparable(comparator, "protocol mismatch: " + reference.protocol + " vs " +
                                          candidate.protocol);
  }
  if (reference.original_width != candidate.original_width ||
      reference.original_height != candidate.original_height) {
    return not_comparable(comparator, "original image sizes differ");
  }

  std::vector<bool> used(candidate.instances.size(), false);
  std::vector<int> matches;  // candidate index per reference index
  std::vector<double> match_iou;
  double max_box_error = 0.0;
  double max_score_error = 0.0;
  double min_mask_iou = 1.0;
  double min_mask_agreement = 1.0;
  double max_mask_probability_error = 0.0;
  int mask_size_mismatches = 0;
  int mask_errors = 0;
  for (std::size_t ri = 0; ri < reference.instances.size(); ++ri) {
    const InstanceSegmentation& left = reference.instances[ri];
    int best = -1;
    double best_iou = 0.0;
    for (std::size_t ci = 0; ci < candidate.instances.size(); ++ci) {
      if (used[ci]) continue;
      if (candidate.instances[ci].detection.class_id != left.detection.class_id) continue;
      const double value = box_iou(left.detection.box, candidate.instances[ci].detection.box);
      if (value >= best_iou) {
        best_iou = value;
        best = static_cast<int>(ci);
      }
    }
    if (best < 0 || best_iou < kMatchIou) continue;
    used[static_cast<std::size_t>(best)] = true;
    const InstanceSegmentation& right = candidate.instances[static_cast<std::size_t>(best)];
    matches.push_back(best);
    match_iou.push_back(best_iou);
    max_box_error = std::max(max_box_error, box_corner_error(left.detection.box, right.detection.box));
    max_score_error = std::max(
        max_score_error, std::fabs(static_cast<double>(left.detection.confidence) - right.detection.confidence));

    HostMask host_left;
    HostMask host_right;
    std::string error;
    if (!make_host_mask(left.mask, host_left, error) || !make_host_mask(right.mask, host_right, error)) {
      ++mask_errors;
      continue;
    }
    if (host_left.width != host_right.width || host_left.height != host_right.height) {
      ++mask_size_mismatches;
      continue;
    }
    min_mask_iou = std::min(min_mask_iou, mask_iou(host_left, host_right));
    min_mask_agreement = std::min(min_mask_agreement, mask_agreement(host_left, host_right));
    max_mask_probability_error =
        std::max(max_mask_probability_error, max_probability_error(host_left, host_right));
  }

  const std::size_t matched = matches.size();
  const std::size_t unmatched_reference = reference.instances.size() - matched;
  const std::size_t unmatched_candidate =
      candidate.instances.size() - static_cast<std::size_t>(std::count(used.begin(), used.end(), true));
  const std::size_t largest = std::max(reference.instances.size(), candidate.instances.size());
  const double matched_fraction = largest == 0 ? 1.0 : static_cast<double>(matched) / largest;
  const bool mask_compared = mask_errors == 0 && mask_size_mismatches == 0 && matched > 0;

  ValidationInfo info;
  info.comparator = comparator;
  info.comparable = true;
  info.metrics["reference_count"] = static_cast<double>(reference.instances.size());
  info.metrics["candidate_count"] = static_cast<double>(candidate.instances.size());
  info.metrics["matched"] = static_cast<double>(matched);
  info.metrics["unmatched_reference"] = static_cast<double>(unmatched_reference);
  info.metrics["unmatched_candidate"] = static_cast<double>(unmatched_candidate);
  info.metrics["max_box_corner_error_px"] = max_box_error;
  info.metrics["max_confidence_error"] = max_score_error;
  info.metrics["min_instance_iou"] = matched == 0 ? 0.0
                                                  : *std::min_element(match_iou.begin(), match_iou.end());
  info.metrics["mask_size_mismatches"] = static_cast<double>(mask_size_mismatches);
  info.metrics["mask_errors"] = static_cast<double>(mask_errors);
  if (mask_compared) {
    info.metrics["min_mask_iou"] = min_mask_iou;
    info.metrics["min_mask_pixel_agreement"] = min_mask_agreement;
    info.metrics["max_mask_probability_error"] = max_mask_probability_error;
  }

  const bool all_matched = unmatched_reference == 0 && unmatched_candidate == 0;
  const bool exact = all_matched && mask_compared && max_box_error <= kExactTolerance &&
                     max_score_error <= kExactTolerance && min_mask_iou >= 1.0 &&
                     min_mask_agreement >= 1.0;
  const bool within = all_matched && mask_size_mismatches == 0 && mask_errors == 0 &&
                      max_box_error <= kBoxCornerTolerancePx && max_score_error <= kScoreTolerance &&
                      min_mask_iou >= kStrictMaskIou && min_mask_agreement >= kStrictPixelAgreement;
  if (mask_size_mismatches > 0 || mask_errors > 0) {
    info.details["mask_comparison"] = mask_size_mismatches > 0 ? "box_only_size_mismatch"
                                                               : "box_only_mask_unavailable";
  }
  // A mask that could not be compared (size mismatch, missing host data) is a
  // box-only WARN when every instance still matched; a mask that was compared
  // and disagrees beyond the agreement band is a numeric mismatch.
  const bool box_only =
      all_matched && matched > 0 && (mask_size_mismatches > 0 || mask_errors > 0);
  const bool semantic =
      !within && all_matched &&
      (box_only || (mask_compared && min_mask_agreement >= kSemanticWarnAgreement));
  return finish_comparison(std::move(info), exact, within, semantic, matched_fraction);
}

ValidationInfo compare_classification_results(const ClassificationBatch& reference,
                                              const ClassificationBatch& candidate) {
  const std::string comparator = "classification_topk";
  if (reference.results.empty() || candidate.results.empty()) {
    return not_comparable(comparator, "one side produced no ClassificationResult");
  }
  const ClassificationResult& a = reference.results.front();
  const ClassificationResult& b = candidate.results.front();
  if (a.protocol != b.protocol) {
    return not_comparable(comparator, "protocol mismatch: " + a.protocol + " vs " + b.protocol);
  }
  if (a.num_classes != b.num_classes) {
    return not_comparable(comparator, "num_classes differs: " + std::to_string(a.num_classes) + " vs " +
                                          std::to_string(b.num_classes));
  }
  if (a.labels.size() != b.labels.size()) {
    return not_comparable(comparator, "top-k size differs: " + std::to_string(a.labels.size()) + " vs " +
                                          std::to_string(b.labels.size()));
  }

  bool top1_match = !a.labels.empty() && a.labels.front().class_id == b.labels.front().class_id;
  bool sequence_match = true;
  double max_score_error = 0.0;
  int rank_mismatches = 0;
  for (std::size_t index = 0; index < a.labels.size(); ++index) {
    if (a.labels[index].class_id != b.labels[index].class_id) {
      sequence_match = false;
      ++rank_mismatches;
    }
    max_score_error = std::max(
        max_score_error,
        std::fabs(static_cast<double>(a.labels[index].score) - b.labels[index].score));
  }

  ValidationInfo info;
  info.comparator = comparator;
  info.comparable = true;
  info.metrics["num_classes"] = a.num_classes;
  info.metrics["top_k"] = static_cast<double>(a.labels.size());
  info.metrics["top1_match"] = top1_match ? 1.0 : 0.0;
  info.metrics["sequence_match"] = sequence_match ? 1.0 : 0.0;
  info.metrics["rank_mismatches"] = static_cast<double>(rank_mismatches);
  info.metrics["max_score_error"] = max_score_error;
  info.details["score_type"] = a.score_type == b.score_type ? a.score_type : "mismatch";

  const bool within = sequence_match && max_score_error <= kScoreTolerance;
  const bool exact = sequence_match && max_score_error <= kExactTolerance;
  if (within) {
    info.category = exact ? "completely_equal" : "within_tolerance";
    info.status = DeployStatus::Pass;
    info.summary = exact ? "top-k labels and scores are identical"
                         : "top-k labels agree and scores stay within 1e-3";
    return info;
  }
  if (top1_match && max_score_error <= kScoreTolerance) {
    info.category = "semantic_difference";
    info.status = DeployStatus::Warn;
    info.summary = "top-1 agrees but the lower ranks differ";
    return info;
  }
  info.category = "mismatch";
  info.status = DeployStatus::Fail;
  info.summary = top1_match ? "top-1 agrees but scores differ beyond 1e-3"
                            : "top-1 class differs";
  return info;
}

ValidationInfo compare_obb_results(const ObbBatch& reference, const ObbBatch& candidate) {
  const std::string comparator = "obb_polygon_iou";
  if (reference.results.empty() || candidate.results.empty()) {
    return not_comparable(comparator, "one side produced no ObbResult");
  }
  const ObbResult& a = reference.results.front();
  const ObbResult& b = candidate.results.front();
  if (a.protocol != b.protocol) {
    return not_comparable(comparator, "protocol mismatch: " + a.protocol + " vs " + b.protocol);
  }
  if (a.image_width != b.image_width || a.image_height != b.image_height) {
    return not_comparable(comparator, "image sizes differ");
  }
  if (a.objects.empty() && b.objects.empty()) {
    ValidationInfo info;
    info.comparator = comparator;
    info.comparable = true;
    info.category = "completely_equal";
    info.status = DeployStatus::Pass;
    info.summary = "both sides produced no oriented boxes";
    info.metrics["reference_count"] = 0;
    info.metrics["candidate_count"] = 0;
    return info;
  }

  std::vector<double> a_scores;
  std::vector<double> b_scores;
  for (const ObbObject& object : a.objects) a_scores.push_back(object.score);
  for (const ObbObject& object : b.objects) b_scores.push_back(object.score);
  const std::vector<int> a_order = order_by_confidence(a_scores);

  std::vector<bool> used(b.objects.size(), false);
  std::size_t matched = 0;
  double max_center_error = 0.0;
  double max_size_error = 0.0;
  double max_angle_error = 0.0;
  double max_score_error = 0.0;
  double min_polygon_iou = 1.0;
  for (const int ai : a_order) {
    const ObbObject& left = a.objects[static_cast<std::size_t>(ai)];
    int best = -1;
    double best_iou = 0.0;
    for (std::size_t bi = 0; bi < b.objects.size(); ++bi) {
      if (used[bi] || b.objects[bi].class_id != left.class_id) continue;
      const double value = obb_iou(left.box, b.objects[bi].box);
      if (value >= best_iou) {
        best_iou = value;
        best = static_cast<int>(bi);
      }
    }
    if (best < 0 || best_iou < kMatchIou) continue;
    used[static_cast<std::size_t>(best)] = true;
    ++matched;
    const ObbObject& right = b.objects[static_cast<std::size_t>(best)];
    min_polygon_iou = std::min(min_polygon_iou, best_iou);
    max_center_error = std::max({max_center_error,
                                 std::fabs(static_cast<double>(left.box.cx) - right.box.cx),
                                 std::fabs(static_cast<double>(left.box.cy) - right.box.cy)});
    max_size_error = std::max(max_size_error, obb_size_error(left.box, right.box));
    max_angle_error = std::max(max_angle_error, angle_error(left.box.angle, right.box.angle));
    max_score_error =
        std::max(max_score_error, std::fabs(static_cast<double>(left.score) - right.score));
  }

  const std::size_t unmatched_reference = a.objects.size() - matched;
  const std::size_t unmatched_candidate =
      b.objects.size() - static_cast<std::size_t>(std::count(used.begin(), used.end(), true));
  const std::size_t largest = std::max(a.objects.size(), b.objects.size());
  const double matched_fraction = largest == 0 ? 1.0 : static_cast<double>(matched) / largest;

  ValidationInfo info;
  info.comparator = comparator;
  info.comparable = true;
  info.metrics["reference_count"] = static_cast<double>(a.objects.size());
  info.metrics["candidate_count"] = static_cast<double>(b.objects.size());
  info.metrics["matched"] = static_cast<double>(matched);
  info.metrics["unmatched_reference"] = static_cast<double>(unmatched_reference);
  info.metrics["unmatched_candidate"] = static_cast<double>(unmatched_candidate);
  info.metrics["min_polygon_iou"] = matched == 0 ? 0.0 : min_polygon_iou;
  info.metrics["max_center_error_px"] = max_center_error;
  info.metrics["max_size_error_px"] = max_size_error;
  info.metrics["max_angle_error_rad"] = max_angle_error;
  info.metrics["max_score_error"] = max_score_error;

  const bool all_matched = unmatched_reference == 0 && unmatched_candidate == 0;
  const bool within = all_matched && min_polygon_iou >= kObbIouTolerance &&
                      max_center_error <= kBoxCornerTolerancePx &&
                      max_size_error <= kBoxCornerTolerancePx &&
                      max_angle_error <= kObbAngleToleranceRad && max_score_error <= kScoreTolerance;
  const bool exact = all_matched && min_polygon_iou >= 1.0 && max_center_error <= kExactTolerance &&
                     max_size_error <= kExactTolerance && max_angle_error <= kExactTolerance &&
                     max_score_error <= kExactTolerance;
  const bool semantic = !within && !all_matched && unmatched_reference <= 1 &&
                        unmatched_candidate <= 1;
  return finish_comparison(std::move(info), exact, within, semantic, matched_fraction);
}

ValidationInfo compare_pose_results(const PoseBatch& reference, const PoseBatch& candidate) {
  const std::string comparator = "pose_keypoints";
  if (reference.results.empty() || candidate.results.empty()) {
    return not_comparable(comparator, "one side produced no PoseResult");
  }
  const PoseResult& a = reference.results.front();
  const PoseResult& b = candidate.results.front();
  if (a.protocol != b.protocol) {
    return not_comparable(comparator, "protocol mismatch: " + a.protocol + " vs " + b.protocol);
  }
  if (a.image_width != b.image_width || a.image_height != b.image_height) {
    return not_comparable(comparator, "image sizes differ");
  }
  if (a.objects.empty() && b.objects.empty()) {
    ValidationInfo info;
    info.comparator = comparator;
    info.comparable = true;
    info.category = "completely_equal";
    info.status = DeployStatus::Pass;
    info.summary = "both sides produced no poses";
    info.metrics["reference_count"] = 0;
    info.metrics["candidate_count"] = 0;
    return info;
  }

  std::vector<bool> used(b.objects.size(), false);
  std::size_t matched = 0;
  double max_box_error = 0.0;
  double max_score_error = 0.0;
  double max_keypoint_error = 0.0;
  double sum_keypoint_error = 0.0;
  std::size_t keypoint_count = 0;
  double max_confidence_error = 0.0;
  int inside_image_mismatches = 0;
  int keypoint_count_mismatches = 0;
  for (std::size_t ai = 0; ai < a.objects.size(); ++ai) {
    const PoseObject& left = a.objects[ai];
    int best = -1;
    double best_iou = 0.0;
    const BoundingBox left_box{left.cx - left.width / 2.f, left.cy - left.height / 2.f,
                               left.cx + left.width / 2.f, left.cy + left.height / 2.f};
    for (std::size_t bi = 0; bi < b.objects.size(); ++bi) {
      if (used[bi] || b.objects[bi].class_id != left.class_id) continue;
      const PoseObject& right = b.objects[bi];
      const BoundingBox right_box{right.cx - right.width / 2.f, right.cy - right.height / 2.f,
                                  right.cx + right.width / 2.f, right.cy + right.height / 2.f};
      const double value = box_iou(left_box, right_box);
      if (value >= best_iou) {
        best_iou = value;
        best = static_cast<int>(bi);
      }
    }
    if (best < 0 || best_iou < kMatchIou) continue;
    used[static_cast<std::size_t>(best)] = true;
    ++matched;
    const PoseObject& right = b.objects[static_cast<std::size_t>(best)];
    const BoundingBox right_box{right.cx - right.width / 2.f, right.cy - right.height / 2.f,
                                right.cx + right.width / 2.f, right.cy + right.height / 2.f};
    max_box_error = std::max(max_box_error, box_corner_error(left_box, right_box));
    max_score_error =
        std::max(max_score_error, std::fabs(static_cast<double>(left.score) - right.score));
    if (left.keypoints.size() != right.keypoints.size()) {
      ++keypoint_count_mismatches;
      continue;
    }
    for (std::size_t ki = 0; ki < left.keypoints.size(); ++ki) {
      const Keypoint& lk = left.keypoints[ki];
      const Keypoint& rk = right.keypoints[ki];
      const double dx = static_cast<double>(lk.x) - rk.x;
      const double dy = static_cast<double>(lk.y) - rk.y;
      const double distance = std::sqrt(dx * dx + dy * dy);
      max_keypoint_error = std::max(max_keypoint_error, distance);
      sum_keypoint_error += distance;
      ++keypoint_count;
      max_confidence_error =
          std::max(max_confidence_error, std::fabs(static_cast<double>(lk.confidence) - rk.confidence));
      if (lk.inside_image != rk.inside_image) ++inside_image_mismatches;
    }
  }

  const std::size_t unmatched_reference = a.objects.size() - matched;
  const std::size_t unmatched_candidate =
      b.objects.size() - static_cast<std::size_t>(std::count(used.begin(), used.end(), true));
  const std::size_t largest = std::max(a.objects.size(), b.objects.size());
  const double matched_fraction = largest == 0 ? 1.0 : static_cast<double>(matched) / largest;

  ValidationInfo info;
  info.comparator = comparator;
  info.comparable = true;
  info.metrics["reference_count"] = static_cast<double>(a.objects.size());
  info.metrics["candidate_count"] = static_cast<double>(b.objects.size());
  info.metrics["matched"] = static_cast<double>(matched);
  info.metrics["unmatched_reference"] = static_cast<double>(unmatched_reference);
  info.metrics["unmatched_candidate"] = static_cast<double>(unmatched_candidate);
  info.metrics["max_box_corner_error_px"] = max_box_error;
  info.metrics["max_score_error"] = max_score_error;
  info.metrics["max_keypoint_error_px"] = max_keypoint_error;
  info.metrics["mean_keypoint_error_px"] =
      keypoint_count == 0 ? 0.0 : sum_keypoint_error / static_cast<double>(keypoint_count);
  info.metrics["max_keypoint_confidence_error"] = max_confidence_error;
  info.metrics["inside_image_mismatches"] = static_cast<double>(inside_image_mismatches);
  info.metrics["keypoint_count_mismatches"] = static_cast<double>(keypoint_count_mismatches);

  // Keypoint-to-keypoint correspondence is only defined when both sides carry
  // the same keypoint count; a box-only WARN would hide that.
  if (keypoint_count_mismatches > 0) {
    info.status = DeployStatus::NotRun;
    info.category = "not_comparable";
    info.comparable = false;
    info.summary = "matched poses have different keypoint counts";
    info.details["reason"] = info.summary;
    return info;
  }

  const bool all_matched = unmatched_reference == 0 && unmatched_candidate == 0;
  const bool within = all_matched && keypoint_count_mismatches == 0 &&
                      max_box_error <= kBoxCornerTolerancePx && max_score_error <= kScoreTolerance &&
                      max_keypoint_error <= kKeypointTolerancePx &&
                      max_confidence_error <= kScoreTolerance && inside_image_mismatches == 0;
  const bool exact = all_matched && keypoint_count_mismatches == 0 &&
                     max_box_error <= kExactTolerance && max_score_error <= kExactTolerance &&
                     max_keypoint_error <= kExactTolerance && max_confidence_error <= kExactTolerance &&
                     inside_image_mismatches == 0;
  const bool semantic = !within && !all_matched && unmatched_reference <= 1 &&
                        unmatched_candidate <= 1;
  return finish_comparison(std::move(info), exact, within, semantic, matched_fraction);
}

ValidationInfo compare_semantic_results(const SemanticSegmentationResult& reference,
                                        const SemanticSegmentationResult& candidate) {
  const std::string comparator = "semantic_pixel_agreement";
  if (reference.class_ids.empty() || candidate.class_ids.empty()) {
    return not_comparable(comparator, "one side produced no semantic class map");
  }
  if (reference.protocol != candidate.protocol) {
    return not_comparable(comparator, "protocol mismatch: " + reference.protocol + " vs " +
                                          candidate.protocol);
  }
  if (reference.width != candidate.width || reference.height != candidate.height) {
    return not_comparable(comparator, "class-map sizes differ: " + std::to_string(reference.width) + "x" +
                                          std::to_string(reference.height) + " vs " +
                                          std::to_string(candidate.width) + "x" +
                                          std::to_string(candidate.height));
  }
  if (reference.num_classes != candidate.num_classes) {
    return not_comparable(comparator, "num_classes differs: " + std::to_string(reference.num_classes) +
                                          " vs " + std::to_string(candidate.num_classes));
  }

  std::size_t mismatched = 0;
  std::map<int, std::size_t> reference_counts;
  std::map<int, std::size_t> candidate_counts;
  std::map<int, std::size_t> intersections;
  for (std::size_t index = 0; index < reference.class_ids.size(); ++index) {
    const int left = reference.class_ids[index];
    const int right = candidate.class_ids[index];
    ++reference_counts[left];
    ++candidate_counts[right];
    if (left == right) {
      ++intersections[left];
    } else {
      ++mismatched;
    }
  }
  std::set<int> classes;
  for (const auto& [class_id, count] : reference_counts) classes.insert(class_id);
  for (const auto& [class_id, count] : candidate_counts) classes.insert(class_id);
  double min_iou = 1.0;
  double sum_iou = 0.0;
  std::size_t counted = 0;
  for (const int class_id : classes) {
    const std::size_t inter = intersections.count(class_id) ? intersections[class_id] : 0;
    const std::size_t uni = reference_counts[class_id] + candidate_counts[class_id] - inter;
    const double value = uni == 0 ? 1.0 : static_cast<double>(inter) / static_cast<double>(uni);
    min_iou = std::min(min_iou, value);
    sum_iou += value;
    ++counted;
  }

  const double agreement =
      1.0 - static_cast<double>(mismatched) / static_cast<double>(reference.class_ids.size());
  ValidationInfo info;
  info.comparator = comparator;
  info.comparable = true;
  info.metrics["width"] = reference.width;
  info.metrics["height"] = reference.height;
  info.metrics["num_classes"] = reference.num_classes;
  info.metrics["pixel_agreement"] = agreement;
  info.metrics["mismatched_pixels"] = static_cast<double>(mismatched);
  info.metrics["observed_classes"] = static_cast<double>(classes.size());
  info.metrics["min_class_iou"] = counted == 0 ? 1.0 : min_iou;
  info.metrics["mean_class_iou"] = counted == 0 ? 1.0 : sum_iou / static_cast<double>(counted);

  if (mismatched == 0) {
    info.category = "completely_equal";
    info.status = DeployStatus::Pass;
    info.summary = "every pixel has the same class id";
    return info;
  }
  if (agreement >= kStrictPixelAgreement && min_iou >= kStrictMaskIou) {
    info.category = "within_tolerance";
    info.status = DeployStatus::Pass;
    info.summary = "class maps agree on at least 99% of pixels";
    return info;
  }
  if (agreement >= kSemanticWarnAgreement) {
    info.category = "semantic_difference";
    info.status = DeployStatus::Warn;
    info.summary = "class maps are close but differ on more than 1% of pixels";
    return info;
  }
  info.category = "mismatch";
  info.status = DeployStatus::Fail;
  info.summary = "class maps differ on more than 5% of pixels";
  return info;
}

ValidationInfo compare_payloads(const TaskPayload& reference, const TaskPayload& candidate) {
  if (reference.task != candidate.task) {
    return not_comparable("task_payload", "task mismatch: " + std::string(to_string(reference.task)) +
                                             " vs " + to_string(candidate.task));
  }
  switch (reference.task) {
    case TaskType::Detection:
      return compare_detection_results(reference.detection, candidate.detection,
                                       is_rtdetr_protocol(reference.protocol));
    case TaskType::Segmentation:
      return compare_segmentation_results(reference.segmentation, candidate.segmentation);
    case TaskType::Classification:
      return compare_classification_results(reference.classification, candidate.classification);
    case TaskType::Obb:
      return compare_obb_results(reference.obb, candidate.obb);
    case TaskType::Pose:
      return compare_pose_results(reference.pose, candidate.pose);
    case TaskType::SemanticSegmentation:
      return compare_semantic_results(reference.semantic, candidate.semantic);
    case TaskType::Unknown:
      break;
  }
  return not_comparable("task_payload", "unknown task");
}

}  // namespace vie::deploy
