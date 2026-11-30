# 部署验证：七类任务与三种执行模式

本文件描述 `vie_deploy_verify` 与 `validate_model_deployment.py --deploy-reports`
的部署验证契约：能验证什么、如何执行、报告与退出码是什么、每种任务如何比较数值、
需要哪些 Manifest 字段、fixture 从哪里来，以及已知限制。

## 1. 覆盖的任务

| 报告 task | 协议 | 结果类型 |
|---|---|---|
| `detection` | `yolov8_detect_raw` | `DetectionBatch` |
| `instance_segmentation` | `yolov8_seg_raw` | `SegmentationBatch`（框 + mask） |
| `rtdetr_detection` | `rtdetr_detection_raw` | `DetectionBatch`（保留 query index） |
| `classification` | `classification_logits_raw` / `classification_probabilities_raw` | `ClassificationBatch` |
| `obb` | `yolov8_obb_raw` | `ObbBatch` |
| `pose` | `yolov8_pose_raw` | `PoseBatch` |
| `semantic_segmentation` | `deeplabv3_semantic_seg_raw` | `SemanticSegmentationResult` |

RT-DETR 是检测架构，但单独成为一个报告 task，因为它的数值比较按 query index
对齐，而不是按 IoU 贪心匹配。`--task` 传入的名字必须与 Manifest 的 task/protocol
一致，否则在 setup 阶段以退出码 5 结束。

## 2. 三种执行模式

`--mode` 接受 `cpu`、`strict-cuda`、`cuda-fallback`、`all`。`all` 依次独立执行
CPU、Strict CUDA、CUDA→CPU fallback，三者各自建 Session、各自记录结果与
placement，互不复用，也不会因为某一种模式成功而跳过另一种。

- **CPU**：`CPUExecutionProvider`。没有 GPU placement 可审计，placement 分类为
  `not_applicable` / `NOT_RUN`，不代表“未知”。
- **Strict CUDA**：`cuda_cpu_ep_fallback=false`。ORT 只要把任一计算节点分配到
  CPU EP，建 Session 就会失败；报告把失败归类为
  `cuda_ep_unsupported_op_would_fallback_to_cpu`（或 `session_create_failed`），
  退出码 7。即使 fallback 模式随后成功，也不会覆盖这个失败。
- **CUDA→CPU Fallback**：`cuda_cpu_ep_fallback=true`，显式允许 ORT 把不支持的
  节点放回 CPU。placement 审计只作信息记录（`cpu_ep_fallback` / `all_cuda` /
  `mixed`），CPU 节点数与节点名照实写入报告；这一模式的成功不等价于 GPU-only。

Strict CUDA 的 placement 判定是硬规则：`cuda_nodes == total_nodes`、`cpu_nodes == 0`、
`other_nodes == 0`、`unknown_nodes == 0` 且 profile 完整，才是 `all_cuda` / PASS；
否则 FAIL 或 WARN。`memcpy` 事件单独统计，不计入 CPU 节点。

## 3. CLI

```bash
# 单任务，三种模式独立执行并写 schema 2.0 报告
./build-ort-gpu/vie_deploy_verify \
  --model testdata/onnx/yolov8n-seg.onnx \
  --manifest testdata/deploy_manifests/yolov8n_seg_instance.json \
  --image testdata/images/bus.ppm \
  --mode all --warmup 3 --repeat 20 \
  --json /tmp/reports/instance_segmentation.json

# 七份报告汇总；缺报告的任务记为 NOT_RUN，不会被当成 PASS
python3 tools/diagnostics/model_deployment/validate_model_deployment.py \
  --deploy-reports /tmp/reports/*.json \
  --expect-tasks detection,instance_segmentation,rtdetr_detection,classification,obb,pose,semantic_segmentation \
  --report /tmp/reports/aggregate.json
```

参数：`--model`、`--manifest`、`--image` 必填；`--task` 可省略（默认取 Manifest）；
`--device` / `--strict` 是旧版映射；`--profile-dir` 指定 ORT profile 输出目录；
`--json PATH`（别名 `--report`）写报告，省略则输出到 stdout。工具不转换、不修改模型。

Python 汇总器也可以读取目录或 glob，默认期望全部七类任务；`--expect-tasks` 可缩减
期望集合。它的报告是汇总 schema 1.0，内含 `deploy_schema_version: "2.0"`、
每份单任务报告的判定、任务矩阵与 `invalid_reports`。

## 4. 报告 schema 2.0

顶层字段：

```
schema_version        "2.0"
tool                  vie_deploy_verify
generated_at_utc
model / model_name / manifest / image
task / protocol
input_signature       预处理签名，如 images:fp32:1x3x640x640:nchw:rgb:scale_0_1:letterbox:bilinear
output_signature
preprocess            color / resize / interpolation / normalization / padding_value
runtime_config        confidence / iou / nms / top_k 等实际生效值
manifest_status       source / unresolved_fields / critical_unresolved
environment           cuda_compiled / cuda_available / ort_cuda_compiled / ...
requested_modes
execution             {cpu, strict_cuda, cuda_cpu_fallback}
validation[]          {status, category, reference, candidate, comparator, comparable, metrics, details, summary}
validation_status
summary               {status, exit_code, exit_code_name, reason}
limitations
```

每个 `execution.<mode>` 记录 `requested / supported / executed / status /
session_create{status,error} / inference{status,error} / placement{...} /
latency_ms / result{...}`。`placement` 含 `classification`、`cuda_nodes`、
`cpu_nodes`、`other_nodes`、`unknown_nodes`、`total_nodes`、`profile_complete`、
`cpu_node_names`、`transfer_events`、`unique_node_names`。

报告同时保留 schema 1.0 的镜像字段（`device`、`strict_cuda`、`session_create`、
`inference`、`latency_ms`、`detections`、`detection_meta`），方便旧消费方读取；
新消费方应使用 `execution` 与 `validation`。

## 5. 状态与退出码

状态：`PASS` / `WARN` / `FAIL` / `NOT_RUN` / `UNSUPPORTED`。`WARN` 是已完成但存在
语义差异（例如 mask 尺寸不一致、分类排序交换）；`NOT_RUN` 与 `UNSUPPORTED` 永远
不会升级为 `PASS`。比较类别：`completely_equal` / `within_tolerance` /
`semantic_difference` / `mismatch` / `not_comparable`。

| 退出码 | 名称 | 含义 |
|---|---|---|
| 0 | `OK` | 所有请求模式通过（WARN 记录在报告中，不隐藏） |
| 1 | `INTERNAL_ERROR` | 内部错误（报告写失败等） |
| 2 | `INVALID_ARGUMENTS` | 参数错误 |
| 3 | `INVALID_MANIFEST` | Manifest 加载/校验失败 |
| 4 | `MODEL_CHECK_FAILED` | 模型文件缺失或检查失败 |
| 5 | `UNSUPPORTED_TASK` | task/protocol 不在七类支持范围 |
| 6 | `CPU_EXECUTION_FAILED` | CPU 模式建 Session 或推理失败 |
| 7 | `STRICT_CUDA_FAILED` | Strict CUDA 建 Session 或推理失败 |
| 8 | `FALLBACK_FAILED` | 显式 fallback 模式失败 |
| 9 | `NUMERICAL_VALIDATION_FAILED` | 两种模式的输出比较失败 |
| 10 | `ENVIRONMENT_UNSUPPORTED` | 环境缺 ORT/CUDA，或构建未启用对应后端 |
| 11 | `NOT_EXECUTED` | 没有任何模式真正执行 |

优先级：CPU 失败 > Strict 失败 > Fallback 失败 > 数值失败 > 环境不支持 > 未执行 >
OK。setup 阶段的 fatal error 直接决定退出码（3/4/5）。`build`（无 ORT）中的工具
会把所有模式标为 `UNSUPPORTED` 并返回 10，而不是伪装成 CPU 执行失败。

Python 汇总器的退出码只有三种：0（全 PASS）、1（任一任务非 PASS）、2（用法错误）。
它比 C++ 工具更严格：`WARN` 也返回 1，且任何 `critical_unresolved` 都判 FAIL。

## 6. 任务专属数值比较

所有比较都以 CPU 结果为 reference，分别与 Strict CUDA、Fallback 的结果比较；
容差集中定义在 `src/deploy/deployment_compare.cpp`：

| 任务 | 比较器 | 匹配与容差 |
|---|---|---|
| Detection | `detection_iou` | 按 class 分组、IoU ≥ 0.5 贪心匹配；框角点 ≤ 1.0 px、score ≤ 1e-3；完全一致用 1e-9 |
| Instance Segmentation | `segmentation_mask_iou` | 框按 IoU 匹配；mask IoU ≥ 0.99、像素一致率 ≥ 0.99；mask 尺寸不一致或仅框可比重时记 WARN |
| RT-DETR | `rtdetr_query_alignment` | 按 query index 对齐，缺失 query 记 `query_unavailable` / `query_mismatches`；不使用 IoU 贪心掩盖 query 身份差异 |
| Classification | `classification_topk` | top-1 必须一致；后续排名交换记 WARN；score ≤ 1e-3 |
| OBB | `obb_polygon_iou` | 多边形 IoU ≥ 0.99、中心/尺寸误差 ≤ 1.0 px、角度误差 ≤ 1e-3 rad（π/2 等价表示按角度选择宽高）；score ≤ 1e-3 |
| Pose | `pose_keypoints` | 框 IoU 匹配；关键点误差 ≤ 0.5 px；关键点数量不同 → NOT_RUN/`not_comparable` |
| Semantic Segmentation | `semantic_pixel_agreement` | 像素一致率 ≥ 0.99 为 PASS；≥ 0.95 记 WARN；同时输出每类 IoU 直方图 |

`completely_equal` 只用于数值完全一致（≤ 1e-9）；`within_tolerance` 是容差内；
`semantic_difference` 是 WARN；`mismatch` 是 FAIL；`not_comparable` 是 NOT_RUN。

## 7. Manifest 与 Preprocess 要求

Manifest 的 `schema_version` 必须是 `"1.0"`。省略 `provenance` 时验证器自动标为
`user`，不会冒充官方或推断结果。以下字段缺失会让 `engine.load()` 失败，报告
`manifest_status.critical_unresolved = true`：

- 公共：`input.name / shape / dtype / layout / color / normalization / resize /
  interpolation`、`decoder.protocol`、`num_classes`。
- Detection / Segmentation：`decoder.box_format`、`decoder.box_decode`、
  `decoder.box_channels`、`decoder.channel_axis`、`decoder.scores_are_probabilities`。
- Instance Segmentation 追加：`segmentation.mask_channels / prototype_name /
  prototype_layout / prototype_channel_axis / prototype_height / prototype_width /
  mask_coefficient_activation / prototype_activation / has_objectness`。
- Classification：`classification.output_name / class_axis / score_type`。
- Semantic Segmentation：`semantic_segmentation.output_name / channel_axis /
  logits_semantics / output_interpolation / class_id_interpolation`。
- OBB：`obb.output_name / channel_axis / angle_unit / angle_range / score_type`。
- Pose：`pose.output_name / channel_axis / keypoint_count / keypoint_dimensions /
  keypoint_layout / score_type`。

OBB 与 Pose 解码器不读取 `decoder.box_decode`，因此这两类任务不会因为该字段
未设置而被判为 critical unresolved。`manifest_status.unresolved_fields` 还列出来源
无法确认的软字段（`model_path`、`nms.*` 等），它们只记录，不阻塞执行。

Preprocess 由 Manifest 驱动：`letterbox` 与 `stretch` 都支持，`padding_value` 只在
letterbox 下使用；`interpolation` 记录到 `input_signature`。验证器不重写
Manifest，也不自动修补缺字段。

## 8. Fixtures

仓库内直接可用：

- `testdata/onnx/yolov8n.onnx`（opset 20）与 `testdata/onnx/yolov8n-seg.onnx`
- `testdata/onnx/rtdetr-l.onnx`
- `testdata/onnx/deeplabv3_mobilenet_v3_large_520_opset18.onnx`
- `testdata/images/bus.ppm`
- `testdata/deploy_manifests/` 下的七份 Manifest

需要外部导出（权重不随仓库分发）：

```bash
python3 tools/export_yolov8n_obb.py       # 输出 /tmp/vie_phase71/yolov8n-obb.onnx
python3 tools/export_yolov8n_pose.py      # 输出 /tmp/vie_phase72/yolov8n-pose.onnx
python3 tools/export_classification_models.py  # 输出 /tmp/vie_phase66/resnet18_untrained_opset17.onnx
```

这些脚本只导出并计算独立参考值，不自动下载、不修改仓库模型；缺 fixture 时相关
用例记 SKIP/NOT_RUN，不会伪造 PASS。`yolov8n.onnx` 的 opset 20 在 ORT 1.20.1
CUDA EP 下缺 Resize v19 kernel，Strict CUDA 会失败；用
`tools/diagnostics/model_deployment/convert_onnx_opset.py` 显式转 opset 18 后必须
重新做 Strict CUDA 验证，转换本身不保证数值等价。

## 9. 已知限制

- RT-DETR 在 CUDA EP 下可能交换低频 query 的行顺序（本机实测 query 21/22 内容
  互换，其余 query 数值一致）。按 query index 对齐时这是真实差异，报告 FAIL/9；
  这不是验证器误报，也不应通过放宽容差掩盖。
- opset 转换后的数值等价性没有被证明，只被测量；转换产物必须重新跑三模式验证。
- 无 CUDA 设备时 Strict/Fallback 记 `UNSUPPORTED`/10；无 ORT 的构建所有模式记
  `UNSUPPORTED`/10；两者都不是模型失败。
- ASan + ORT 1.20.1 在进程退出时报告 512 字节的 ORT 内部泄漏（栈完全位于
  `libonnxruntime.so`），VIE 自身用例全通过；这不是 VIE 的分配。
- TSan 在本机内核/编译器组合下运行时报 `unexpected memory mapping`，无法执行；
  不是 VIE 数据竞争结论。
- 验证器只覆盖单图、batch = 1、FP32、固定输入的输出比较；不做吞吐基准、不替代
  `runtime_benchmark`。
