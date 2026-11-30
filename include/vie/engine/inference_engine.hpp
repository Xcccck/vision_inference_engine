#pragma once

#include "vie/backend/backend_registry.hpp"
#include "vie/core/device_context.hpp"
#include "vie/decoder/classification.hpp"
#include "vie/decoder/decoder_registry.hpp"
#include "vie/decoder/obb.hpp"
#include "vie/decoder/pose.hpp"
#include "vie/decoder/semantic_segmentation.hpp"
#include "vie/decoder/segmentation.hpp"
#include "vie/model/model_config.hpp"
#include "vie/preprocess/preprocess.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <type_traits>

namespace vie {

// Caller-supplied decode policy. Every field stays unset until the caller
// writes it. infer_segmentation() does not read these values from the manifest
// and does not write them back.
struct SegmentationRuntimeConfig {
  std::optional<float> confidence_threshold;
  std::optional<float> iou_threshold;
  std::optional<ClassSelection> class_selection;
  std::optional<bool> class_aware_nms;
  std::optional<int> pre_nms_top_k;
  std::optional<int> max_detections;
  std::optional<bool> nms_enabled;
  std::optional<bool> retina_masks;
  std::optional<bool> binary_mask_gt_zero;
  std::optional<std::size_t> max_mask_bytes;
};

// Wall time of one infer() call. On CUDA, preprocess and the backend
// synchronize before they return, and the decoder's kept-box copy is inside
// decode_ms. The caller's H2D of ImageInput is outside this.
struct DetectionInferTiming {
  double preprocess_ms = 0;
  double execute_ms = 0;
  double decode_ms = 0;
  double total_ms = 0;
  bool includes_sync = false;
  bool includes_h2d = false;
  bool includes_d2h = false;
};

// top_k is required for each call. It is not written back to the manifest.
struct ClassificationRuntimeConfig {
  std::optional<int> top_k;
};

// execute_ms is the backend. d2h_ms and d2h_bytes are the explicit copy of the
// classification vector. output_bytes is that tensor. validate_ms is the CPU
// numeric check and topk_ms is only the sort. decode_ms is d2h_ms plus those
// two. ORT's own transfers are not included in d2h_bytes.
// Thresholds for one infer_obb() call. They are not written back to the manifest.
struct ObbRuntimeConfig {
  std::optional<float> confidence_threshold;
  std::optional<float> iou_threshold;
  std::optional<ClassSelection> class_selection;
  std::optional<bool> class_aware;
  std::optional<int> pre_nms_top_k;
  std::optional<int> max_detections;
  std::optional<bool> nms_enabled;
};

// Thresholds for one infer_pose() call. They are not written back to the manifest.
struct PoseRuntimeConfig {
  std::optional<float> confidence_threshold;
  std::optional<float> iou_threshold;
  std::optional<ClassSelection> class_selection;
  std::optional<bool> class_aware;
  std::optional<int> pre_nms_top_k;
  std::optional<int> max_detections;
  std::optional<bool> nms_enabled;
};

struct PoseInferTiming {
  double preprocess_ms = 0;
  double execute_ms = 0;
  double d2h_ms = 0;
  double validate_ms = 0;
  double pose_decode_ms = 0;
  double nms_ms = 0;
  double decode_ms = 0;
  double total_ms = 0;
  std::size_t output_bytes = 0;
  std::size_t d2h_bytes = 0;
  int candidates_before_nms = 0;
  int results_after_nms = 0;
  bool includes_sync = false;
  bool includes_h2d = false;
  bool includes_d2h = false;
};

struct ObbInferTiming {
  double preprocess_ms = 0;
  double execute_ms = 0;
  double d2h_ms = 0;
  double validate_ms = 0;
  double sort_ms = 0;
  double map_ms = 0;
  double nms_ms = 0;
  double decode_ms = 0;
  double total_ms = 0;
  std::size_t output_bytes = 0;
  std::size_t d2h_bytes = 0;
  int candidates_before_nms = 0;
  int results_after_nms = 0;
  long long iou_calls = 0;
  bool includes_sync = false;
  bool includes_h2d = false;
  bool includes_d2h = false;
};

// Wall time of one infer_classification() call. On CPU decode_ms is d2h_ms
// plus validate_ms and topk_ms (both CPU time; d2h_ms is 0 because the decoder
// copies nothing). On CUDA the three component values are GPU event times and
// decode_ms is the wall clock of the decoder call, so kernel-launch and
// stream-sync cost stays visible; only the top-k pairs are copied D2H
// (d2h_bytes). includes_d2h reports whether a D2H happened.
struct ClassificationInferTiming {
  double preprocess_ms = 0;
  double execute_ms = 0;
  double d2h_ms = 0;
  double validate_ms = 0;
  double topk_ms = 0;
  double decode_ms = 0;
  double total_ms = 0;
  std::size_t output_bytes = 0;
  std::size_t d2h_bytes = 0;
  bool includes_sync = false;
  bool includes_h2d = false;
  bool includes_d2h = false;
};

// Wall time of one infer_semantic_segmentation() call. decode_ms is the wall
// clock of the decoder call; on CUDA the decoder copies only the compact class
// map D2H (d2h_bytes, GPU event time in d2h_ms), on CPU d2h_bytes is 0 because
// the decoder copies nothing. includes_d2h reports whether a D2H happened.
struct SemanticSegmentationInferTiming {
  double preprocess_ms = 0;
  double execute_ms = 0;
  double d2h_ms = 0;
  double validate_ms = 0;
  double argmax_ms = 0;
  double decode_ms = 0;
  double total_ms = 0;
  std::size_t output_bytes = 0;
  std::size_t d2h_bytes = 0;
  bool includes_sync = false;
  bool includes_h2d = false;
  bool includes_d2h = false;
};

// Wall time of one infer_segmentation() call. includes_sync is true on CUDA
// because preprocess, the backend, and the decoder synchronize before return.
// The caller's H2D of ImageInput and a later Mask::to_cpu() are outside this.
struct SegmentationInferTiming {
  double load_ms = 0;
  double preprocess_ms = 0;
  double execute_ms = 0;
  double decode_ms = 0;
  double total_ms = 0;
  bool includes_sync = false;
  bool includes_h2d = false;
  bool includes_mask_d2h = false;
};

// Loads a resolved manifest and runs prepare -> execute -> decode.
// Image files and NMS are outside this build. The ONNX Runtime CPU backend is
// available when the library is built with VIE_ENABLE_ONNXRUNTIME. The CUDA
// backend is available only when that build also has the ONNX Runtime GPU
// package. load() throws when a critical field is unresolved or the requested
// backend is absent. Device selection lives in load(), not in the backends.
// One engine is not safe for concurrent load(), infer(), infer_segmentation(),
// infer_classification(), infer_obb(), or infer_pose() calls. Those calls share
// the session with no lock; overlapping them is a data race. device() is the
// device committed by the
// last successful load. A failed load leaves the previous session in place,
// and an engine that has never loaded reports the default CPU context.
class InferenceEngine {
 public:
  InferenceEngine();

  void load(const ModelConfig& config);
  bool loaded() const noexcept { return loaded_; }

  const ModelManifest& manifest() const;
  const DeviceContext& device() const noexcept { return device_; }
  // Model-level defaults captured at load(). Empty when the model was loaded
  // without ModelConfig::inference_options.
  const InferenceOptions& model_inference_options() const noexcept { return model_options_; }

  // Phase 12: resolve request > model default > usable manifest value >
  // framework default for a loaded engine. The result is an immutable snapshot:
  // mutating `request` afterwards cannot affect it. Throws InvalidArgument for
  // an invalid value or a block that does not belong to this engine's task.
  ResolvedInferenceConfig resolve_inference_config(const InferenceOptions& request = {}) const;

  BackendOutput execute(const BackendRequest& request);
  // Image entry point. Uses the image's own color and layout as the source
  // and the manifest for the model-side parameters. Missing manifest fields
  // throw UnresolvedField. execute() is unchanged and does not call this.
  PreprocessResult preprocess(const ImageInput& image) const;
  // Preprocess, execute, then decode. Missing decoder or NMS fields throw.
  // execute() does not call this and does not require those fields.
  // A segmentation, classification, OBB, or pose manifest throws Unsupported.
  // This never returns masks, class labels, oriented boxes, or keypoints.
  //
  // Phase 12: the no-options overload resolves the framework defaults. The
  // InferenceOptions overload layers a per-call policy on top of the model
  // defaults and the manifest. The ResolvedInferenceConfig overload runs an
  // already-resolved snapshot (used by Runtime::submit()); it rejects a config
  // whose task/protocol does not match this engine.
  DetectionBatch infer(const ImageInput& image, DetectionInferTiming* timing = nullptr);
  // Phase 12 per-call policy. This is a template so that an existing
  // `infer(image, {})` still resolves to the timing pointer instead of becoming
  // ambiguous with the options overload.
  template <typename T, typename = std::enable_if_t<std::is_same_v<std::decay_t<T>, InferenceOptions>>>
  DetectionBatch infer(const ImageInput& image, T&& options, DetectionInferTiming* timing = nullptr) {
    return infer_resolved(image, resolve_inference_config(options), timing);
  }
  // Runs an already-resolved snapshot (used by Runtime::submit()), rejecting a
  // config whose task/protocol does not match this engine. Public so a caller
  // can inspect or log the effective config before running it.
  DetectionBatch infer_resolved(const ImageInput& image, const ResolvedInferenceConfig& resolved,
                                DetectionInferTiming* timing = nullptr);
  // Phase 9.1: Batch detection. Preprocesses N images into a single
  // [N, 3, H, W] (or NHWC) Tensor, runs one Backend execute() call, then
  // decodes the [N, ...] output with N independent GeometryTransform and NMS
  // passes. Only task detection with a batch-capable decoder (currently
  // yolov8_detect_raw on CPU) is accepted; CUDA yolov8_detect_raw and every
  // other task decoder throw Unsupported when the batch size exceeds one.
  // Empty vector throws InvalidArgument. Results are returned in input
  // order. The single-image infer() API is unchanged.
  DetectionBatch infer_batch(const std::vector<ImageInput>& images,
                             DetectionInferTiming* timing = nullptr);
  template <typename T, typename = std::enable_if_t<std::is_same_v<std::decay_t<T>, InferenceOptions>>>
  DetectionBatch infer_batch(const std::vector<ImageInput>& images, T&& options,
                             DetectionInferTiming* timing = nullptr) {
    return infer_batch_resolved(images, resolve_inference_config(options), timing);
  }
  DetectionBatch infer_batch_resolved(const std::vector<ImageInput>& images,
                                      const ResolvedInferenceConfig& resolved,
                                      DetectionInferTiming* timing = nullptr);
  // Preprocess, execute, then decode_segmentation. runtime is the only source
  // of thresholds, NMS, retina_masks, and the mask budget. timing may be null.
  // A detection manifest throws Unsupported. Mask storage outlives this engine.
  SegmentationBatch infer_segmentation(const ImageInput& image, const SegmentationRuntimeConfig& runtime,
                                       SegmentationInferTiming* timing = nullptr);
  // Phase 12: same decode pass, but thresholds/NMS/mask policy come from the
  // unified resolver (request > model > manifest > framework default) instead
  // of a hand-filled SegmentationRuntimeConfig. Mask shape fields that remain
  // unresolved after all layers still throw UnresolvedField: this overload does
  // not invent a mask budget.
  template <typename T, typename = std::enable_if_t<std::is_same_v<std::decay_t<T>, InferenceOptions>>>
  SegmentationBatch infer_segmentation(const ImageInput& image, T&& options,
                                       SegmentationInferTiming* timing = nullptr) {
    return infer_segmentation_options(image, options, timing);
  }
  // Preprocess, execute, then decode_classification on the engine device. Only
  // task classification with classification_logits_raw or
  // classification_probabilities_raw is accepted. A CUDA output tensor stays on
  // the device: the CUDA decoder validates, sorts, and runs Top-K in kernels and
  // copies only the compact top-k entries back to the host.
  ClassificationBatch infer_classification(const ImageInput& image, const ClassificationRuntimeConfig& runtime,
                                           ClassificationInferTiming* timing = nullptr);
  // Phase 12: top_k resolves request > model > framework default (5, capped by
  // num_classes). The manifest has no classification top_k field.
  template <typename T, typename = std::enable_if_t<std::is_same_v<std::decay_t<T>, InferenceOptions>>>
  ClassificationBatch infer_classification(const ImageInput& image, T&& options,
                                           ClassificationInferTiming* timing = nullptr) {
    return infer_classification_options(image, options, timing);
  }
  // Preprocess, execute, then the OBB decoder on the engine device: CPU reads
  // the host tensor, CUDA runs candidate validation, the score sort, the
  // GeometryTransform map, Polygon IoU, and rotated NMS in kernels and copies
  // only the kept objects. Only task obb with yolov8_obb_raw is accepted.
  ObbBatch infer_obb(const ImageInput& image, const ObbRuntimeConfig& runtime, ObbInferTiming* timing = nullptr);
  // Phase 12: rotated-box IoU/NMS policy from the unified resolver. The class
  // selection is best_class, matching the decoder's single-class output.
  template <typename T, typename = std::enable_if_t<std::is_same_v<std::decay_t<T>, InferenceOptions>>>
  ObbBatch infer_obb(const ImageInput& image, T&& options, ObbInferTiming* timing = nullptr) {
    return infer_obb_options(image, options, timing);
  }
  // Preprocess, execute, then the pose decoder on the engine device: CPU reads
  // the host tensor, CUDA runs filtering, box and keypoint decode, the inverse
  // map, and person-box NMS in kernels and copies only the kept objects. Only
  // task pose with yolov8_pose_raw is accepted. Keypoints are inverse-mapped on
  // their own, not from the box.
  PoseBatch infer_pose(const ImageInput& image, const PoseRuntimeConfig& runtime, PoseInferTiming* timing = nullptr);
  // Phase 12: person-box conf/IoU/NMS policy from the unified resolver. There
  // is still no keypoint-score filter.
  template <typename T, typename = std::enable_if_t<std::is_same_v<std::decay_t<T>, InferenceOptions>>>
  PoseBatch infer_pose(const ImageInput& image, T&& options, PoseInferTiming* timing = nullptr) {
    return infer_pose_options(image, options, timing);
  }
  // Preprocess, execute, then the semantic segmentation decoder on the engine
  // device. The CPU decoder runs ArgMax over the class axis with inverse
  // coordinate recovery to the original image; the CUDA decoder resizes and
  // runs ArgMax in kernels and copies only the dense class map back to the
  // host. Only task semantic_segmentation with deeplabv3_semantic_seg_raw is
  // accepted. Returns one dense class map.
  SemanticSegmentationResult infer_semantic_segmentation(const ImageInput& image,
                                                         SemanticSegmentationInferTiming* timing = nullptr);
  RawPredictions decode(const BackendOutput& output) const;
  RawPredictions run(const BackendRequest& request);

  void synchronize() const;

  // Phase 9.3.2.1: Flush ORT profiling for the engine's real backend session and
  // return the generated Chrome-trace JSON path. Empty when profiling was not
  // enabled at load() or the backend does not support it. Diagnostic only; it
  // never changes inference behavior and returns "" in CPU-only builds.
  std::string end_profiling();

  BackendRegistry& backends() noexcept { return backends_; }
  DecoderRegistry& decoders() noexcept { return decoders_; }

 private:
  // Non-template implementations of the InferenceOptions overloads. They live
  // out of line so the public templates stay header-only and thin.
  SegmentationBatch infer_segmentation_options(const ImageInput& image, const InferenceOptions& options,
                                               SegmentationInferTiming* timing);
  ClassificationBatch infer_classification_options(const ImageInput& image, const InferenceOptions& options,
                                                   ClassificationInferTiming* timing);
  ObbBatch infer_obb_options(const ImageInput& image, const InferenceOptions& options,
                             ObbInferTiming* timing);
  PoseBatch infer_pose_options(const ImageInput& image, const InferenceOptions& options,
                               PoseInferTiming* timing);

  DeviceContext device_;
  BackendRegistry backends_;
  DecoderRegistry decoders_;
  ModelManifest manifest_{};
  InferenceOptions model_options_{};
  std::unique_ptr<IInferenceBackend> backend_;
  std::unique_ptr<IModelDecoder> decoder_;
  bool loaded_ = false;
};

}  // namespace vie
