"""Offline checks for measurement, model outputs, placement and device inventory."""
from dataclasses import replace
import math

import pytest

import benchmark_embeddings as bench
from system_inference.hardware import Device, choose
from system_inference.protocol import Fault
from build_broker_fixture import build


def test_nearest_rank_and_throughput():
    samples = [1000, *range(1, 20)]
    summary = bench.summarize(samples, 4)
    assert summary["samples_ms"] == samples
    assert summary["median_ms"] == 10.5
    assert summary["p95_ms"] == 19
    assert summary["items_per_second"] == pytest.approx(80000 / sum(samples))


@pytest.mark.parametrize("samples", [[], [0], [-1], [math.inf], [1, math.nan]])
def test_invalid_samples_fail(samples):
    with pytest.raises(ValueError):
        bench.summarize(samples, 1)


@pytest.mark.parametrize("field, value", [
    ("model_id", "other"), ("execution_id", "stale"), ("placement", "cpu"),
    ("provider", "CPUExecutionProvider"), ("verified", False),
    ("total_ms", math.nan), ("total_ms", 0), ("dimension", 512), ("vectors", []),
    ("vectors", [[0] * 384]), ("vectors", [[math.nan] * 384]),
])
def test_receipt_or_embedding_mismatch(field, value):
    execution = {"execution_id": "run", "device": {"type": "gpu"}, "provider": "CUDAExecutionProvider"}
    placement = {"verified": True, "provider": execution["provider"]}
    receipt = {"model_id": "model", "execution_id": "run", "placement": "gpu", "total_ms": 1.25,
               "effective_placement": {"model": placement}}
    result = {"receipt": receipt, "dimension": 384, "vectors": [[1] + [0] * 383]}
    bench.validate(result, 1, execution, "model")
    for record in (receipt, placement, result):
        if field in record:
            record[field] = value
    with pytest.raises(ValueError):
        bench.validate(result, 1, execution, "model")


def test_multiple_gpus_must_be_distinct_and_accessible(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    devices = [Device(str(i), "gpu", "CUDAExecutionProvider", "T4", "driver", index=i)
               for i in range(4)]
    assert bench.targets(devices, 4) == devices
    with pytest.raises(ValueError):
        bench.targets(devices[:1] * 4, 4)
    devices[0] = replace(devices[0], accessible=False)
    with pytest.raises(ValueError):
        bench.targets(devices, 4)


def test_measured_fixture_drives_placement(tmp_path):
    # Exercise the existing broker benchmark independently of external downloads.
    registry, _ = build(tmp_path / "affine")
    entry = registry["profiles"][0]
    measurement = entry["performance"]
    assert measurement["samples"] == 20
    for workload in ("interactive", "background"):
        _, reason = choose([entry], bench.discover(), workload=workload)
        assert reason["warm_p95_ms"] == measurement[workload + "_p95_ms"] > 0
        assert reason["cold_load_ms"] == measurement["load_ms"] > 0
    measurement["execution_id"] = "stale"
    with pytest.raises(Fault, match="No certified measured execution"):
        choose([entry], bench.discover())
