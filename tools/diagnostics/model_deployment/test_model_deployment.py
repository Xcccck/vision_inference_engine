#!/usr/bin/env python3
"""Tests for the Phase 9.3.4 model-deployment workflow.

Two tiers:
  * Pure / conversion tests -- no GPU, no native C++ tools, no real model. They
    exercise the decision logic, report writer, comparison maths and the
    convert_onnx_opset.py CLI (with a tiny generated model). These MUST pass in
    a CPU-only build environment (Phase 9.3.4 section 11).
  * Real-model tests -- run yolov8n opset20 -> opset18 through the native VIE
    verifier + profile auditor. These SKIP (never silently PASS) when the GPU,
    the built tools, or the fixtures are unavailable.

Run:  pytest -q tools/diagnostics/model_deployment/test_model_deployment.py
"""

import importlib.util
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CONVERT = os.path.join(HERE, "convert_onnx_opset.py")
VALIDATE = os.path.join(HERE, "validate_model_deployment.py")


def _load_validate_module():
    spec = importlib.util.spec_from_file_location("vmd", VALIDATE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


vmd = _load_validate_module()


def _tiny_model(tmp_path, opset=20):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    node = helper.make_node("Relu", ["X"], ["Y"])
    graph = helper.make_graph(
        [node], "g",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 3])])
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", opset)],
                              ir_version=9)
    path = str(tmp_path / f"tiny_op{opset}.onnx")
    onnx.save(model, path)
    return path


def _run_convert(*args):
    return subprocess.run([sys.executable, CONVERT, *args], capture_output=True, text=True)


# --------------------------------------------------------------------------- #
#  Conversion tool (section 11: convert tool)
# --------------------------------------------------------------------------- #
def test_convert_missing_input(tmp_path):
    proc = _run_convert("--input", str(tmp_path / "nope.onnx"),
                        "--output", str(tmp_path / "out.onnx"), "--target-opset", "18")
    assert proc.returncode == vmd.__dict__.get("EXIT_USAGE", 2) or proc.returncode == 2
    assert "input file not found" in proc.stdout + proc.stderr


def test_convert_output_equals_input(tmp_path):
    model = _tiny_model(tmp_path)
    proc = _run_convert("--input", model, "--output", model, "--target-opset", "18")
    assert proc.returncode == 2
    assert "equals input" in proc.stdout + proc.stderr


def test_convert_success_and_sha(tmp_path):
    onnx = pytest.importorskip("onnx")
    model = _tiny_model(tmp_path, opset=20)
    out = str(tmp_path / "conv.onnx")
    proc = _run_convert("--input", model, "--output", out, "--target-opset", "18", "--json")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["status"] == "success"
    assert summary["checker_passed"] is True
    assert summary["input_opset"]["ai.onnx"] == 20
    assert summary["output_opset"]["ai.onnx"] == 18
    # SHA256 values are real, distinct and match a fresh computation.
    assert summary["input_sha256"] == vmd.sha256_file(model)
    assert summary["output_sha256"] == vmd.sha256_file(out)


def test_convert_refuses_existing_output(tmp_path):
    model = _tiny_model(tmp_path)
    out = _tiny_model(tmp_path, opset=13)
    out = str(tmp_path / "tiny_op13.onnx")  # exists now
    proc = _run_convert("--input", model, "--output", out, "--target-opset", "18")
    assert proc.returncode == 2
    assert "output exists" in proc.stdout + proc.stderr


def test_convert_overwrite_allowed(tmp_path):
    model = _tiny_model(tmp_path)
    out = str(tmp_path / "conv.onnx")
    open(out, "w").close()  # pre-create
    proc = _run_convert("--input", model, "--output", out, "--target-opset", "18", "--overwrite")
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_convert_invalid_target_opset(tmp_path):
    model = _tiny_model(tmp_path)
    proc = _run_convert("--input", model, "--output", str(tmp_path / "c.onnx"),
                        "--target-opset", "9999")
    assert proc.returncode != 0
    assert "conversion_failed" in proc.stdout + proc.stderr or "invalid version" in proc.stdout


# --------------------------------------------------------------------------- #
#  Decision logic (section 11: compatibility verdict)
# --------------------------------------------------------------------------- #
def test_aggregate_all_pass():
    assert vmd.aggregate_overall({"a": "PASS", "b": "PASS"}) == "PASS"


def test_aggregate_any_fail_wins():
    assert vmd.aggregate_overall({"a": "PASS", "b": "FAIL", "c": None}) == "FAIL"


def test_aggregate_unsupported_beats_incomplete():
    assert vmd.aggregate_overall({"a": "PASS", "b": "UNSUPPORTED", "c": "NOT_RUN"}) == "UNSUPPORTED"


def test_aggregate_not_run_is_incomplete_not_pass():
    # Session/numeric/etc. not executed must never read as PASS.
    assert vmd.aggregate_overall({"a": "PASS", "b": "NOT_RUN"}) == "INCOMPLETE"
    assert vmd.aggregate_overall({"a": "PASS", "b": None}) == "INCOMPLETE"


def test_aggregate_single_nonpass_not_pass():
    for bad in ("FAIL", "UNSUPPORTED", "NOT_RUN", None, "INCOMPLETE"):
        assert vmd.aggregate_overall({"x": "PASS", "y": bad}) != "PASS"


# --------------------------------------------------------------------------- #
#  Comparison maths (sections 5.2 / 5.3)
# --------------------------------------------------------------------------- #
def test_numeric_metrics_identical():
    np = pytest.importorskip("numpy")
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    m = vmd.numeric_metrics(arr, arr.copy())
    assert m["compatible"] is True
    assert m["max_abs_error"] == 0.0
    assert m["rmse"] == 0.0


def test_numeric_metrics_shape_mismatch_not_comparable():
    np = pytest.importorskip("numpy")
    m = vmd.numeric_metrics(np.zeros((2, 2)), np.zeros((3, 3)))
    assert m["compatible"] is False
    # A shape mismatch must NOT be reported as an equivalence number; it is a
    # structural incompatibility.
    assert "max_abs_error" not in m


def test_detection_compare_identical_pass():
    dets = [{"class_id": 0, "confidence": 0.9, "x1": 1, "y1": 2, "x2": 30, "y2": 40}]
    result = vmd.detection_compare(dets, [dict(d) for d in dets])
    assert result["status"] == "PASS"
    assert result["matched"] == 1 and result["unmatched_original"] == 0


def test_detection_compare_missing_detection_fails():
    a = [{"class_id": 0, "confidence": 0.9, "x1": 1, "y1": 2, "x2": 30, "y2": 40},
         {"class_id": 2, "confidence": 0.7, "x1": 5, "y1": 5, "x2": 20, "y2": 20}]
    b = [a[0]]
    result = vmd.detection_compare(a, b)
    assert result["status"] == "FAIL"
    assert result["unmatched_original"] == 1


def test_iou_basic():
    box = {"x1": 0, "y1": 0, "x2": 10, "y2": 10}
    assert abs(vmd.iou(box, box) - 1.0) < 1e-6
    disjoint = {"x1": 100, "y1": 100, "x2": 110, "y2": 110}
    assert vmd.iou(box, disjoint) == 0.0


# --------------------------------------------------------------------------- #
#  Report writer (section 11: report generation)
# --------------------------------------------------------------------------- #
def test_write_report_overwrite_guard(tmp_path):
    path = str(tmp_path / "report.json")
    vmd.write_report(path, {"schema_version": "1.0", "overall_status": "PASS"}, overwrite=False)
    with pytest.raises(FileExistsError):
        vmd.write_report(path, {"schema_version": "1.0"}, overwrite=False)
    vmd.write_report(path, {"schema_version": "1.0", "overall_status": "FAIL"}, overwrite=True)
    assert json.load(open(path))["overall_status"] == "FAIL"


def test_static_info_missing_is_not_run_not_zero(tmp_path):
    info = vmd.read_static_info(str(tmp_path / "absent.onnx"))
    assert info["status"] == "NOT_RUN"
    assert info["sha256"] is None


# --------------------------------------------------------------------------- #
#  Real model (sections 9 / 11) -- skip when the environment cannot run them
# --------------------------------------------------------------------------- #
MODEL = os.path.join(REPO, "testdata/onnx/yolov8n.onnx")
IMAGE = os.path.join(REPO, "testdata/images/bus.ppm")
BUILD = os.path.join(REPO, "build-ort-gpu")
VERIFY = os.path.join(BUILD, "vie_deploy_verify")
INSPECT = os.path.join(BUILD, "vie_ort_profile_inspect")
MANIFEST = os.path.join(HERE, "yolov8n.manifest.json")

_gpu = vmd.gpu_available()
_tools = os.path.isfile(VERIFY) and os.path.isfile(INSPECT)
_cuda_only_skip = pytest.mark.skipif(
    not (_gpu and _tools and os.path.isfile(MODEL) and os.path.isfile(MANIFEST)),
    reason="requires GPU + built native VIE verifier + fixtures (skip, not pass)")


@_cuda_only_skip
def test_real_yolov8n_workflow_passes(tmp_path):
    report = str(tmp_path / "report.json")
    converted = str(tmp_path / "yolov8n_op18.onnx")
    proc = subprocess.run(
        [sys.executable, VALIDATE, "--model", MODEL,
         "--run-conversion", "--target-opset", "18", "--output-converted", converted,
         "--target-device", "cuda", "--build-dir", BUILD,
         "--workdir", str(tmp_path), "--report", report, "--overwrite",
         "--warmup", "3", "--repeat", "10"],
        capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    data = json.load(open(report))
    assert data["overall_status"] == "PASS"
    assert data["numerical_validation"]["cpu_comparison"]["status"] == "PASS"
    assert data["numerical_validation"]["cpu_comparison"]["max_abs_error"] <= 1e-5
    assert data["numerical_validation"]["detection_result_comparison"]["status"] == "PASS"
    placement = data["provider_placement"]
    assert placement["status"] == "PASS"
    assert placement["cpu_nodes"] == 0 and placement["unknown_nodes"] == 0
    assert placement["cuda_nodes"] == placement["total_nodes"] and placement["cuda_nodes"] > 0


@_cuda_only_skip
def test_real_opset20_strict_cuda_is_recorded_as_expected_failure():
    # Original opset20 must FAIL strict CUDA with the CPU-fallback classification and
    # must NOT be re-labelled as a VIE runtime fault or hidden by enabling fallback.
    report = "/tmp/vie_model_deployment/op20_report.json"
    os.makedirs("/tmp/vie_model_deployment", exist_ok=True)
    proc = subprocess.run(
        [sys.executable, VALIDATE, "--model", MODEL, "--converted-model", MODEL,
         "--target-device", "cuda", "--build-dir", BUILD, "--report", report,
         "--skip-numerical", "--skip-performance", "--overwrite"],
        capture_output=True, text=True, timeout=300)
    assert proc.returncode in (0, 1), proc.stdout + proc.stderr
    data = json.load(open(report))
    assert data["original_strict_cuda"]["status"] == "FAIL"
    assert data["original_strict_cuda"]["classification"] == \
        "cuda_ep_unsupported_op_would_fallback_to_cpu"


# --------------------------------------------------------------------------- #
#  Phase 17: seven-task schema 2.0 report aggregation
# --------------------------------------------------------------------------- #
def _mode(status="PASS", *, requested=True, classification="all_cuda", cpu_nodes=0,
          cuda_nodes=600, total_nodes=600, session="PASS", error=""):
    """One execution mode block shaped like vie_deploy_verify schema 2.0."""
    executed = status in ("PASS", "WARN")
    return {
        "requested": requested, "supported": True, "executed": executed,
        "status": status, "mode": "x", "strict_cuda": False,
        "cpu_fallback_allowed": False, "device": "cuda", "execution_device": "cuda",
        "session_create": {"status": session, "error": error},
        "inference": {"status": status if executed else "NOT_RUN", "error": ""},
        "placement": {
            "audited": executed, "classification": classification,
            "status": "PASS" if status == "PASS" else "NOT_RUN",
            "cpu_nodes": cpu_nodes, "cuda_nodes": cuda_nodes, "other_nodes": 0,
            "unknown_nodes": 0, "total_nodes": total_nodes,
            "profile_complete": executed, "cpu_node_names":
                [f"/cpu/node{i}" for i in range(cpu_nodes)],
            "transfer_events": 0, "unique_node_names": 0, "profile_path": None,
        },
        "latency_ms": None, "profile_path": None, "result": {"kind": "none"},
    }


def _deploy_report(task="detection", *, cpu=None, strict=None, fallback=None,
                   validation=None, manifest_critical=False, manifest_fields=(),
                   summary_status="PASS", exit_code=0):
    """A structurally valid schema 2.0 report; callers override what they test."""
    if cpu is None:
        cpu = _mode("PASS")
    if strict is None:
        strict = _mode("PASS")
    if fallback is None:
        fallback = _mode("PASS", classification="cpu_ep_fallback",
                         cpu_nodes=6, cuda_nodes=531, total_nodes=537)
    if validation is None:
        validation = [{"status": "PASS", "category": "within_tolerance",
                       "reference": "cpu", "candidate": "cuda_cpu_fallback",
                       "comparator": "detection_iou", "comparable": True,
                       "metrics": {}, "details": {}, "summary": "outputs agree"}]
    return {
        "schema_version": "2.0", "tool": "vie_deploy_verify", "task": task,
        "protocol": "yolov8_detect_raw", "model": "model.onnx",
        "manifest": "manifest.json", "input_signature": "x", "output_signature": "y",
        "execution": {"cpu": cpu, "strict_cuda": strict, "cuda_cpu_fallback": fallback},
        "validation": validation, "validation_status": "PASS",
        "manifest_status": {"source": "user", "critical_unresolved": manifest_critical,
                            "unresolved_fields": list(manifest_fields)},
        "summary": {"status": summary_status, "exit_code": exit_code,
                    "exit_code_name": "OK" if exit_code == 0 else "STRICT_CUDA_FAILED",
                    "reason": ""},
        "fatal_error": "",
    }


def test_deploy_report_problems_accepts_valid_report():
    assert vmd.deploy_report_problems(_deploy_report()) == []


def test_deploy_report_problems_flags_unsupported_schema():
    report = _deploy_report()
    report["schema_version"] = "1.0"
    problems = vmd.deploy_report_problems(report)
    assert any("schema_version" in p for p in problems)


def test_deploy_report_problems_flags_missing_task():
    report = _deploy_report()
    del report["task"]
    problems = vmd.deploy_report_problems(report)
    assert any("task is missing" in p for p in problems)


def test_deploy_report_problems_flags_missing_execution_fields():
    report = _deploy_report()
    del report["execution"]["strict_cuda"]["placement"]
    report["execution"]["cpu"]["status"] = "SOMETHING"
    problems = vmd.deploy_report_problems(report)
    assert any("execution.strict_cuda.placement" in p for p in problems)
    assert any("execution.cpu.status" in p for p in problems)


def test_summarize_deploy_report_pass():
    summary = vmd.summarize_deploy_report(_deploy_report())
    assert summary["status"] == "PASS"
    assert summary["execution"]["strict_cuda"]["status"] == "PASS"
    assert summary["validation"]["status"] == "PASS"


def test_summarize_deploy_report_strict_failure_not_masked_by_fallback():
    strict = _mode("FAIL", session="FAIL", classification="cuda_ep_unsupported_op_would_fallback_to_cpu",
                   cuda_nodes=0, total_nodes=0,
                   error="session contains graph nodes assigned to the default CPU EP")
    fallback = _mode("PASS", classification="cpu_ep_fallback",
                     cpu_nodes=6, cuda_nodes=531, total_nodes=537)
    report = _deploy_report(strict=strict, fallback=fallback,
                            summary_status="FAIL", exit_code=7)
    summary = vmd.summarize_deploy_report(report)
    assert summary["status"] == "FAIL"
    assert any("does not mask" in reason for reason in summary["reasons"])


def test_summarize_deploy_report_strict_cpu_ep_nodes_fail():
    strict = _mode("PASS", classification="cpu_ep_fallback",
                   cpu_nodes=2, cuda_nodes=10, total_nodes=12)
    summary = vmd.summarize_deploy_report(_deploy_report(strict=strict))
    assert summary["status"] == "FAIL"
    assert any("CPU EP node" in reason for reason in summary["reasons"])


def test_summarize_deploy_report_validation_failure():
    validation = [{"status": "FAIL", "category": "mismatch", "reference": "cpu",
                   "candidate": "cuda_cpu_fallback", "comparable": True,
                   "summary": "matched detections come from different query indices"}]
    summary = vmd.summarize_deploy_report(_deploy_report(validation=validation))
    assert summary["status"] == "FAIL"
    assert any("comparison failed" in reason for reason in summary["reasons"])


def test_summarize_deploy_report_warn_is_not_pass():
    validation = [{"status": "WARN", "category": "semantic_difference", "reference": "cpu",
                   "candidate": "cuda_cpu_fallback", "comparable": True,
                   "summary": "only 97% of pixels agree"}]
    summary = vmd.summarize_deploy_report(_deploy_report(validation=validation,
                                                         summary_status="WARN"))
    assert summary["status"] == "WARN"
    assert summary["status"] != "PASS"


def test_summarize_deploy_report_not_run_never_pass():
    strict = _mode("NOT_RUN", session="NOT_RUN", classification="profile_missing",
                   cuda_nodes=0, total_nodes=0)
    report = _deploy_report(strict=strict, summary_status="NOT_RUN", exit_code=11)
    summary = vmd.summarize_deploy_report(report)
    assert summary["status"] == "NOT_RUN"
    assert summary["status"] != "PASS"


def test_summarize_deploy_report_manifest_unresolved():
    report = _deploy_report(manifest_critical=True,
                            manifest_fields=["decoder.box_channels", "input.color"])
    summary = vmd.summarize_deploy_report(report)
    assert summary["status"] == "FAIL"
    assert any("manifest critical" in reason for reason in summary["reasons"])


def test_aggregate_deploy_missing_report_file_fails(tmp_path):
    aggregate = vmd.build_deploy_aggregate([str(tmp_path / "absent.json")], ["detection"])
    assert aggregate["summary"]["status"] == "FAIL"
    assert "not found" in aggregate["summary"]["reason"] or \
        "invalid" in aggregate["summary"]["reason"]


def test_aggregate_deploy_bad_json_fails(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not json")
    aggregate = vmd.build_deploy_aggregate([str(path)], ["detection"])
    assert aggregate["summary"]["status"] == "FAIL"
    assert "invalid JSON" in aggregate["invalid_reports"][0]["reasons"][0]


def test_aggregate_deploy_seven_tasks_pass(tmp_path):
    paths = []
    for task in vmd.DEPLOY_TASKS:
        path = tmp_path / f"{task}.json"
        path.write_text(json.dumps(_deploy_report(task)))
        paths.append(str(path))
    aggregate = vmd.build_deploy_aggregate(paths)
    assert aggregate["summary"]["status"] == "PASS"
    assert aggregate["counts"]["PASS"] == len(vmd.DEPLOY_TASKS)
    assert aggregate["summary"]["task_statuses"]["rtdetr_detection"] == "PASS"


def test_aggregate_deploy_missing_task_is_not_run(tmp_path):
    paths = []
    for task in vmd.DEPLOY_TASKS:
        if task == "pose":
            continue
        path = tmp_path / f"{task}.json"
        path.write_text(json.dumps(_deploy_report(task)))
        paths.append(str(path))
    aggregate = vmd.build_deploy_aggregate(paths)
    assert aggregate["summary"]["task_statuses"]["pose"] == "NOT_RUN"
    assert aggregate["summary"]["status"] == "NOT_RUN"
    assert aggregate["summary"]["status"] != "PASS"


def test_aggregate_deploy_unsupported_is_not_pass(tmp_path):
    strict = _mode("UNSUPPORTED", session="NOT_RUN", classification="profile_missing",
                   cuda_nodes=0, total_nodes=0)
    path = tmp_path / "detection.json"
    path.write_text(json.dumps(_deploy_report(strict=strict, summary_status="UNSUPPORTED",
                                              exit_code=10)))
    aggregate = vmd.build_deploy_aggregate([str(path)], ["detection"])
    assert aggregate["summary"]["status"] == "UNSUPPORTED"
    assert aggregate["summary"]["status"] != "PASS"


def test_deploy_aggregate_cli_failure_exit(tmp_path):
    good = tmp_path / "detection.json"
    good.write_text(json.dumps(_deploy_report("detection")))
    bad = json.loads(json.dumps(_deploy_report("obb")))
    bad["schema_version"] = "9.9"
    bad_path = tmp_path / "obb.json"
    bad_path.write_text(json.dumps(bad))
    out = tmp_path / "aggregate.json"
    proc = subprocess.run(
        [sys.executable, VALIDATE, "--deploy-reports", str(good), str(bad_path),
         "--expect-tasks", "detection,obb", "--report", str(out)],
        capture_output=True, text=True, timeout=120)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    data = json.loads(out.read_text())
    assert data["summary"]["status"] == "FAIL"
    assert data["tasks"]["detection"]["status"] == "PASS"
    assert data["tasks"]["obb"]["status"] == "FAIL"


def test_deploy_aggregate_cli_pass_exit(tmp_path):
    path = tmp_path / "detection.json"
    path.write_text(json.dumps(_deploy_report("detection")))
    out = tmp_path / "aggregate.json"
    proc = subprocess.run(
        [sys.executable, VALIDATE, "--deploy-reports", str(path),
         "--expect-tasks", "detection", "--report", str(out)],
        capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(out.read_text())["summary"]["status"] == "PASS"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
