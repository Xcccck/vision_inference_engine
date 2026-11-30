# VIE 系统能力审计（Phase 16）

本文档回答三个问题：VIE 真正能做什么、不能做什么、哪些结论已被真实模型验证。
所有等级都按四个独立层面区分，不用接口存在或 Mock 测试代替真实能力：

| 层面 | 含义 |
|---|---|
| 接口存在 | 头文件/API/CLI 参数存在 |
| 实现存在 | 有非 Mock 的代码路径 |
| 测试覆盖 | 有自动化测试，但可能只用合成 Tensor |
| 真实模型验证 | 用真实导出的 ONNX 跑通并做数值/结构断言 |

等级定义：

- `Verified`：有真实模型 + 自动化测试（给出测试名）。
- `Implemented`：实现存在、合成测试通过，但没有真实模型端到端断言。
- `Partial`：只覆盖链路的一部分（例如 CUDA EP 真实验证、Decoder 只做合成验证）。
- `Unsupported`：显式拒绝或不可达。
- `Unknown`：没有证据。

## 1. 七类任务能力矩阵

| 任务 | CPU | CUDA | 关键证据 |
|---|---|---|---|
| YOLOv8 Detection | **Verified** | **Partial** | CPU：`OnnxRuntimeBackend.RunsYoloV8nCpuAndRecordsTiming`、`Yolov8BatchE2E.BatchMatchesPerImageInference`（真实 `yolov8n_batch.onnx`）。CUDA：`OnnxRuntimeCudaBackend.RunsYoloV8nOnCuda` / `ComparesYoloV8nCpuAndCuda` 验证 CUDA EP 原始输出，但显式开启 `cuda_cpu_ep_fallback=true`；CUDA Decoder 只有合成测试 `YoloV8DecoderCuda.MatchesCpuOnSyntheticPredictions`，没有“真实 ORT CUDA 输出 → CUDA Decoder”的 E2E；严格 CUDA EP 建 Session 失败（见 §4） |
| YOLOv8 Instance Segmentation | **Verified** | **Partial** | CPU：`YoloV8SegCpu.RealModelUsesExplicitCpuConfig`（真实 `yolov8n-seg.onnx`）。CUDA：`YoloV8SegCuda.RealCpuEpOutputsDriveCudaDecoder` 是“真实 CPU EP 输出 → CUDA Decoder”，Decoder 另有合成一致性测试；没有严格 CUDA EP 真实 E2E；batch > 1 拒绝 |
| RT-DETR Detection | **Verified** | **Verified** | CPU：`RtdetrCpu.BusMatchesOfficialPredictAndSeparatesPreprocessFromDecode`（真实 `rtdetr-l.onnx`）。CUDA：`RtdetrCudaE2E.StrictCudaEpDecodesOnDeviceAndRecordsThresholds`（真实模型、严格 CUDA、CUDA Decoder） |
| Classification | **Verified** | **Verified** | CPU：`ClassificationRealModels.CpuEndToEndKeepsRawScores`、`ClassificationRecognizer.GeneratedManifestRunsInferClassification`。CUDA：`ClassificationRealModels.StrictCudaAgreesWithCpuOnRawTopK`、`CudaDecoderE2E.ClassificationTopKMatchesCpuOnResNet18Logits`（真实 ResNet18，严格 CUDA，只回传 `top_k * 8` 字节） |
| YOLOv8 OBB | **Verified** | **Verified** | CPU：`YoloV8ObbReal.CpuMatchesIndependentReference`。CUDA：`YoloV8ObbReal.StrictCudaMatchesCpu`（真实 `yolov8n-obb.onnx`，严格 CUDA，GPU 完成过滤、排序、逆映射、Polygon IoU、Rotated NMS） |
| YOLOv8 Pose | **Verified** | **Verified** | CPU：`YoloV8PoseReal.CpuMatchesIndependentReference`。CUDA：`YoloV8PoseReal.StrictCudaMatchesCpu`（真实 `yolov8n-pose.onnx`，严格 CUDA，GPU 完成关键点解码与人体框 NMS） |
| DeepLabV3 Semantic Segmentation | **Verified** | **Verified** | `CudaDecoderE2E.SemanticDeepLabV3ClassMapMatchesCpu`（真实 DeepLabV3-MobileNetV3、严格 CUDA；CPU 与 CUDA 类别图逐元素一致；`d2h_bytes = width * height * 4`） |

结论：七类任务的 CPU 路径都有真实模型验证；CUDA 路径中五类 `Verified`，
Detection 与 Instance Segmentation 只能算 `Partial`。

### Phase 13 复审更新

- Detection 的严格 CUDA 真实模型验证已用 opset 18 导出完成（`vie_deploy_verify
  --mode all`，报告 PASS）；opset 20 的 `yolov8n.onnx` 因 ORT 1.20.1 CUDA EP 缺
  Resize v19 kernel 在建 Session 时失败，属 Backend 限制，不是 Decoder 缺陷。
- Instance Segmentation 的真实模型三模式部署报告为 PASS（框 + mask 数值比较）；
  C++ 用例中的 `YoloV8SegCuda.RealCpuEpOutputsDriveCudaDecoder` 仍只覆盖
  “真实 CPU EP 输出 → CUDA Decoder”。
- YOLOv8 Detection 与 Segmentation 的 CUDA timing 现在都记录 `d2h_bytes`：
  Detection 为 `mapped * 48 + kept * 4`；Segmentation 为
  `candidates_before_nms * 48 + instances * 4`，mask 不回传。

## 2. 执行路径

| 路径 | 组成 | 可达性 | 结论 |
|---|---|---|---|
| CPU | ORT CPU EP + CPU Preprocess + CPU Decoder | 公开 API | 七类任务全部可用 |
| CUDA-A | 严格 CUDA EP + CUDA Preprocess + CUDA Decoder | `ModelConfig::device=Cuda`（默认 `cuda_cpu_ep_fallback=false`） | RT-DETR / Classification / OBB / Pose / Semantic `Verified`；Detection 严格模式建 Session 失败；Instance Segmentation 缺真实 E2E |
| CUDA-B | CUDA EP + CPU Decoder | 无公开开关 | 不可达。设备为 CUDA 时 Engine 固定选择 CUDA Decoder |
| CUDA-C | CUDA EP + 部分 CPU EP 节点 + CUDA Decoder | `cuda_cpu_ep_fallback=true` | 只有 Detection 的真实 E2E 使用；属于混合执行，不能称为“全 GPU” |

“Session 创建成功”不等于“全部节点在 GPU”。`vie_ort_profile_inspect` 与
`OnnxRuntimeCudaBackend.StrictIdentityProfilePlacesAllNodesOnCuda` 是 placement 证据；
Detection 的真实测试明确打开了 fallback，因此它的 CUDA 结论只能按 CUDA-C 记录。

## 3. Batch 与异步

| 路径 | 结论 | 证据 |
|---|---|---|
| Engine `infer_batch`（CPU） | 仅 Detection；`yolov8_detect_raw` 支持任意 N | `Yolov8BatchE2E.BatchFourProducesFourResults`、`BatchMatchesPerImageInference`（真实 `yolov8n_batch.onnx`） |
| Engine `infer_batch`（CPU 静态图 batch=1） | 后端 shape 检查拒绝 batch>1 | `OnnxRuntimeBackend` 的 `check_model_shape` / `check_profile` |
| Engine `infer_batch`（CUDA） | 显式 `Unsupported` | `YoloV8DetectionDecoder` CUDA 分支；`Yolov8BatchCuda` 两个用例显式禁用 |
| 其他任务 batch>1 | 显式 `Unsupported` | 各 Decoder 的 rank/batch 校验 |
| Runtime `submit` | 只接受 CPU 图像；结果类型固定 `DetectionResult` | `src/runtime/runtime.cpp` |
| Runtime 动态聚合 | 只对“CPU + Detection + `yolov8_detect_raw` + 动态 batch 轴”的模型形成 batch>1；其余请求独占一组、立即以 batch=1 执行 | `ModelInstance::supports_batch_inference()`、`InferenceRequest::batchable`、`DynamicBatchAggregator`（Phase 16 修复） |
| CUDA 异步输入 | `CudaAsyncInput` 独占 pinned host 暂存、`cudaMallocAsync` 设备缓冲和完成 Event；`CudaInputBuffer` 是它的同步外观。Runtime 仍拒绝 CUDA 输入，没有跨队列的 CUDA 异步请求 | `tests/test_cuda_async_input.cpp`、`tests/test_cuda_async_lifecycle.cpp` |

Phase 16 修复前的缺陷：聚合器只看 `ImageInput.device`（Runtime 恒为 CPU），
静态图模型在默认 `max_batch_size=4` 下会被合成 batch=2，后端 shape 检查让整批 future 失败；
CUDA 模型同样会被合成 batch>1，由 Decoder 拒绝。现在由模型能力在 `submit()` 时冻结，
非 batchable 请求永不共享分组。

Phase 14A 更新：`CudaInputBuffer` 不再是手写 memcpy + `cudaDeviceSynchronize` 的包装，
而是 `CudaAsyncInput` 的同步外观（`stage()` 返回时 H2D 已完成）。异步路径由
`CudaAsyncInput::stage_async()` 提供：pinned host → `cudaMemcpyAsync`（走 `DeviceContext`
的 stream）→ `CudaEvent`；`ready()` 的 NotReady 是正常在途状态，`wait()` 幂等且可多线程
调用。设备缓冲用 `cudaMallocAsync`/`cudaFreeAsync` 绑定同一 stream，释放排在已入队工作
之后；`TensorStorage` 通过 type-erased owner 保活 `CudaState`。本次修复的真实缺陷是
CHW 图像只上传第一个 plane。边界不变：Runtime 不接收 CUDA `ImageInput`，`stage_async()`
只是底层设施，没有与推理计算重叠的证据。

## 4. CUDA EP 逐模型差异

| 模型 | 严格 CUDA EP（`disable_cpu_ep_fallback=1`） | 说明 |
|---|---|---|
| `yolov8n.onnx`（opset 20） | **失败** | ORT 1.20.1 把部分节点分给 CPU EP（Resize v19 等）；需 `convert_onnx_opset.py` 降到 opset 18，或显式接受 fallback |
| `rtdetr-l.onnx` | 成功 | `RtdetrCudaE2E` |
| `resnet18`（opset 17） | 成功 | `CudaDecoderE2E` |
| `deeplabv3`（opset 18） | 成功 | `CudaDecoderE2E` |
| `yolov8n-obb` / `yolov8n-pose`（opset 17） | 成功 | `YoloV8ObbReal` / `YoloV8PoseReal` |

因此不能把“VIE 支持 CUDA”当作与模型无关的结论；部署前必须逐模型验证
placement 与 strict 是否成功。

## 5. Manifest 与预处理

- `ManifestGenerator` 只填图上可证明的字段：task、family、num_classes、input.name/shape/
  dtype/layout、decoder.*、outputs.*、semantic/pose/obb/classification 头。
- `input.color`、`input.normalization`、`input.resize`、`input.interpolation` 从不猜测。
  生成结果因此永远不是 `runnable()`，`engine.load()` 会报 `UnresolvedField`。
- `ManifestValidator` 的 `unresolved_critical` 包含 color/normalization/resize；
  `interpolation` 不参与 critical，但 `preprocess()` 运行时必填。
- provenance 五级：Observed / Metadata / Inferred / User / Unresolved。未标注但已设置的
  字段按 User 处理并记录 “manifest value without provenance”；Unresolved 字段不参与
  Phase 12 参数解析。
- `resize` 支持 `letterbox` / `stretch` / `shortest_side`；旧词 `crop` 抛 `Unsupported`。
  `shortest_side` 必须同时给出 `short_side`、`crop_width`、`crop_height`。
- `preprocess()` 的 `input.color` 是模型期望颜色；源图颜色来自 `ImageInput.color`，
  不是同一个字段。

Phase 16 修复：`vie_model_inspect --manifest M --cpu/--cuda` 之前只校验用户 Manifest、
不保存、不用于执行；执行门控用的是永远 unresolved 的生成 Manifest。现在用户 Manifest
可运行即由它驱动执行测试，报告新增 `execution.manifest_source`（user/generated/none）。

## 6. 部署工作流真实覆盖

| 工具 | 覆盖 | 不覆盖 |
|---|---|---|
| `vie_model_inspect` | 分析、识别、Manifest 校验、CPU/CUDA 各一次真实执行（使用用户 Manifest） | 不校验输出数值正确性；不做逐节点 placement |
| `vie_ort_profile_inspect` | ORT trace 的节点 placement 与 kernel 统计 | 不执行模型 |
| `convert_onnx_opset.py` | opset 降级并复验输入名/shape/opset | 不保证数值等价 |
| `validate_model_deployment.py` | 串起 inspect/profile/convert，输出 PASS/WARN/FAIL/NOT_RUN | 依赖外部工具的实际输出；缺模型时只能 NOT_RUN |
| `vie_deploy_verify` | Detection 单图全链路：session、NMS 后检测、延迟、profile | **只支持 Detection**；其他任务没有等价数值验证工具 |

部署结论的可信边界：CPU Detection 可以做到“文件 → 明确 PASS”；CUDA 必须按模型分别
确认 strict 是否可用；OBB/Pose/Classification/Semantic 有测试级数值验证，但没有
`vie_deploy_verify` 级别的通用 CLI 验证。

## 7. 测试与真实模型证据

### 7.1 可重建 fixture

| 模型 | 位置 | 重建方式 |
|---|---|---|
| `yolov8n.onnx` / `yolov8n-seg.onnx` / `yolov8n_batch.onnx` / `rtdetr-l.onnx` | `testdata/onnx`、`testdata/onnx_dynamic` | `tools/export_test_models.py` |
| DeepLabV3 | `testdata/onnx/deeplabv3_mobilenet_v3_large_520_opset18.onnx` | Git LFS，随仓库分发 |

### 7.2 依赖本机 `/tmp` 的 fixture（新 clone 会跳过）

| 模型 | 路径 | 影响用例 |
|---|---|---|
| YOLOv8n-OBB | `/tmp/vie_phase71/yolov8n-obb.onnx` | `YoloV8ObbReal.*` |
| YOLOv8n-Pose | `/tmp/vie_phase72/yolov8n-pose.onnx` | `YoloV8PoseReal.*` |
| ResNet18（分类 E2E） | `/tmp/vie_phase66/resnet18_untrained_opset17.onnx` | `CudaDecoderE2E.Classification*` |
| ResNet50（分类识别） | `/tmp/resnet50_untrained_static.onnx` | `ClassificationRecognizer.UntrainedResNet*`、`GeneratedManifestRunsInferClassification` |

这些模型不在导出脚本内，属于“当前可复现、新环境不可复现”。本轮审计时全部存在，
`build-ort-gpu` 的 2 个跳过项都不是真实模型缺失（见 §8）。

## 8. 本轮验证结果（Phase 14A 复测）

以各构建目录的 CMake Cache 为准：

| 构建 | 关键配置 | 用例 | 结果 |
|---|---|---:|---|
| `build` | Release；CUDA/ORT/OpenCV 全 OFF | 399 | 399 passed |
| `build-ort` | Release；ORT CPU | 479 | 479 passed |
| `build-opencv` | Release；ORT + OpenCV | 500 | 500 passed |
| `build-cuda` | Release；CUDA，无 ORT | 481 | 481 passed；2 个 `Yolov8BatchCuda` 显式禁用 |
| `build-ort-gpu` | Release；CUDA + ORT GPU 包 | 597 执行 | 0 failed；2 skipped（CUDA 下并发计时证明不成立）、2 disabled |
| `build-opencv-cuda` | Release；CUDA + ORT GPU 包 + OpenCV | 618 执行 | 0 failed；2 skipped、2 disabled |
| `build-asan` | Debug；OpenCV；`-fsanitize=address` | 415 | 415 passed（ASan + LeakSanitizer） |
| compute-sanitizer | memcheck / racecheck / initcheck | 13 个 `CudaAsyncInput.*` / `CudaAsyncPerf.*` | 三项均 0 errors |
| TSan | `build-tsan`（Debug） | — | **NOT VERIFIED**：容器内 `ThreadSanitizer: unexpected memory mapping`，非代码失败 |
| 部署 Python 测试 | — | 20 | 20 passed |

用例数相对 Phase 16 审计的增长来自两个新文件：`tests/test_cuda_async_lifecycle.cpp`
加入所有构建，`tests/test_cuda_async_input.cpp` 只加入 CUDA 构建。Phase 16 的
`build-asan-ort`（458 passed，`detect_leaks=0`）未被本次重跑覆盖，ASan 结论以上表
`build-asan` 为准。

`build-cuda` 在本轮之前无法链接：`tests/test_cuda_decoder_e2e.cpp` 引用 ORT CUDA Backend，
却被无条件加入 `VIE_ENABLE_CUDA` 构建。Phase 16 把该文件移入
`VIE_ENABLE_ONNXRUNTIME_CUDA` 条件后修复。

## 9. 缺陷与修复

### Phase 16

| 级别 | 缺陷 | 修复 |
|---|---|---|
| P1 | `vie_model_inspect --manifest` 不驱动执行测试，永远 `manifest_invalid` | 保存用户 Manifest；有效用户 Manifest 优先驱动 CPU/CUDA 测试；`diagnostic_status()` 不再因生成草稿误报 |
| P1 | 动态聚合会把静态图/CUDA 模型合成 batch>1，整批 future 失败 | `ModelInstance::supports_batch_inference()` + `InferenceRequest::batchable` + 聚合器独占组 |
| P1 | `vie_model_inspect` 在 `--cuda` 执行失败或用户 Manifest 无效时仍返回 0 | 退出码纳入 `user_manifest_invalid` / `cpu_execution_failed` / `cuda_execution_failed` |
| P1 | `build-cuda` 因测试源条件错误无法链接 | 测试源移入 `VIE_ENABLE_ONNXRUNTIME_CUDA` |
| P2 | `inference_engine.hpp` 两处注释仍描述 D2H + CPU Decoder | 改为 device-resident 语义 |
| P2 | `RuntimeShuttingDown` 声明但从未抛出；shutdown 竞争报 `RuntimeNotStarted`/`RequestQueueFull` | 记录，未改公开错误语义 |
| P2 | `RequestQueue::push` 把“队列满”和“已关闭”合并为 false | 记录；调用方无法区分 |
| P2 | `OnnxRuntimeBackend::prepare` 不校验输入 name/dtype/shape 与 Session 一致 | 错误延迟到首次 execute |
| P2 | CUDA Backend 输出先 `Tensor::zeros` 再 D2D 拷贝（多一次设备写），并用设备级同步 | 正确性无问题，性能可优化 |
| P2 | `Runtime::start()` 在 shutdown 后不能真正重启 | 记录 |
| P2 | `vie_deploy_verify` 只支持 Detection | 记录；Phase 17-D 建议 |

### Phase 14A

| 级别 | 缺陷 | 修复 |
|---|---|---|
| P1 | `cuda_stage_byte_count()` 只算 `row_bytes*height`，CHW 图像只上传第一个 plane | 新增 `cuda_stage_row_bytes()` 统一解析 HWC/CHW 行距；CHW 按 `row_bytes*height*channels` 计算 |
| P1 | CUDA 设备缓冲只有同步 `cudaFree`，无法表达“释放排在流上工作之后” | 新增 `TensorStorage::allocate_cuda_async()`，`cudaMallocAsync`/`cudaFreeAsync` 与 H2D 同 stream；Storage 持有 `CudaState` 保活 stream |
| P1 | `CudaState` 持裸 `cudaStream_t`，析构不排空，直接 destroy 会丢弃未完成操作 | 改持 `CudaStream` RAII；析构先恢复创建时的 device，再 `cudaStreamSynchronize`、`cudaStreamDestroy` |
| P2 | 手写 `cudaEvent` 的创建/销毁，无 RAII | `CudaEvent` RAII；析构恢复创建时的 device 后 destroy，不隐式等待，读事件保护内存前显式 `synchronize()` |
| P2 | `allocate_cuda_async` 在同一实参列表里 `state.get()` 与 `std::move(state)`，求值顺序未指定 | 先保存 `CudaState* raw_state`，再分别传参 |
| P2 | `PinnedHostBuffer` 的 pageable 回退抛 `std::bad_alloc`，不是项目错误类型 | catch 后转 `VieError(Internal)` |
| P2 | `CudaAsyncInput`/`CudaStream`/`CudaEvent` 默认构造在头文件内联，pimpl 析构需要完整类型 | 改为头文件声明、`.cpp` 中 `= default` |
| P3 | `TensorStorage` 析构注释把“析构函数体先于成员析构”描述反了 | 注释改为准确描述 `release_owner_` 的保活时机 |

## 10. 建议路线

按证据强度排序：

1. **D. 部署自动化**：把 `vie_deploy_verify` 扩展到六类非检测任务，并让
   `validate_model_deployment.py` 覆盖 strict/fallback 两种 CUDA 结论。当前部署结论
   只在 Detection 上闭环。
2. **A. CUDA Batch>1**：两个显式禁用用例 + Runtime 不能聚合 CUDA 是明确缺口；
   优先级低于 D，因为现有 CUDA 真实模型验证都是 batch=1。
3. **B. 通用预处理语义**：生成 Manifest 永远缺 color/normalization/resize，导致每次
   部署都要手写；可在 Recognizer 证据充分时给出 `Inferred`（不得静默升级为确定值）。
4. **C. Runtime 任务通用化**：`submit()` 固定返回 `DetectionResult` 且只接受 CPU 图像，
   其他六类任务没有异步入口。
5. **E. OBB NMS 优化**：OBB CUDA 已有正确性与性能用例，属于性能项而非能力缺口。

## 11. 一句话结论

VIE 已经是一个“七类任务、CPU 全验证、CUDA 五类全验证、另两类部分验证”的推理引擎；
它不是“任意 ONNX 拖进来就能部署”的通用平台：预处理语义必须由用户补齐，CUDA 严格模式
必须逐模型确认，异步 Runtime 只覆盖 CPU Detection。CUDA 异步输入的 RAII 所有权与
生命周期已有底层设施（`CudaAsyncInput`/`CudaInputBuffer`），但尚未开放 Runtime 级的
CUDA 异步请求入口，也没有已证明的 H2D/计算重叠。
