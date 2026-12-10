from __future__ import annotations

import json
import tempfile
from functools import partial
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from pydantic import ValidationError

from bioimageio.core.axis import AxisId
from bioimageio.core.common import MemberId, PadWidth, SampleId
from bioimageio.core.proc_ops import (
    AddKnownDatasetStats,
    Clip,
    UpdateStats,
)
from bioimageio.core.remote_backends.gradio.serializer import (
    GradioSampleSerializer,
    SerializedSampleBlock,
)
from bioimageio.core.sample import Sample
from bioimageio.core.stat_calculators import StatsCalculator
from bioimageio.core.stat_measures import DatasetMean, SampleMean
from bioimageio.core.tensor import Tensor


@pytest.fixture(autouse=True)
def local_temp_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        tempfile,
        "NamedTemporaryFile",
        partial(tempfile.NamedTemporaryFile, dir=tmp_path),
    )


def make_sample(sample_id: SampleId, lazy: bool = False) -> Sample:
    member = MemberId("raw")
    raw = Tensor(np.arange(24, dtype=np.int16).reshape(4, 6), dims=["y", "x"])
    value = Tensor(np.arange(6, dtype=np.float32), dims=["x"])
    if lazy:
        raw = raw.chunk({AxisId("y"): 2, AxisId("x"): 3})
        value = value.as_dask()
    return Sample(
        id=sample_id,
        members={
            member: raw,
            MemberId("mask"): Tensor(np.eye(6, 4, dtype=bool), dims=["x", "y"]),
        },
        stat={
            SampleMean(member_id=member): 11.5,
            SampleMean(member_id=member, axes=(AxisId("y"),)): value,
        },
    )


def assert_same_sample(actual: Sample, expected: Sample):
    assert actual.id == expected.id
    assert actual.applied_ops == expected.applied_ops
    assert actual.members.keys() == expected.members.keys()
    for member, tensor in expected.members.items():
        restored = actual.members[member]
        assert restored.dims == tensor.dims
        assert restored.dtype == tensor.dtype
        np.testing.assert_array_equal(restored.to_numpy(), tensor.to_numpy())
    assert actual.stat.keys() == expected.stat.keys()
    for measure, value in expected.stat.items():
        restored_value = actual.stat[measure]
        if isinstance(value, Tensor):
            assert isinstance(restored_value, Tensor)
            assert restored_value.dims == value.dims
            np.testing.assert_array_equal(restored_value.to_numpy(), value.to_numpy())
        else:
            assert restored_value == value


@pytest.mark.parametrize("sample_id", [None, "sample", 7, ("sample", (7, None))])
@pytest.mark.parametrize("lazy", [False, True])
def test_json_round_trip(sample_id: SampleId, lazy: bool):
    sample = make_sample(sample_id, lazy)
    serialized = GradioSampleSerializer.serialize_sample(sample)
    assert isinstance(serialized, dict)
    payload = cast(SerializedSampleBlock, json.loads(json.dumps(serialized)))
    restored = GradioSampleSerializer.deserialize_sample(payload)
    assert_same_sample(restored, sample)


def test_padding_round_trip():
    sample = make_sample("sample").pad(
        {MemberId("raw"): {AxisId("y"): (1, 2), AxisId("x"): 3}}, mode="symmetric"
    )
    assert sample.padding
    serialized = GradioSampleSerializer.serialize_sample(sample)
    payload = cast(SerializedSampleBlock, json.loads(json.dumps(serialized)))
    restored = GradioSampleSerializer.deserialize_sample(payload)
    assert_same_sample(restored, sample)
    assert restored.padding == {
        MemberId("raw"): {AxisId("y"): PadWidth(1, 2), AxisId("x"): PadWidth(3, 3)}
    }


def test_file_paths():
    sample = make_sample("sample")
    payload = GradioSampleSerializer.serialize_sample_block(sample)
    data = payload["data"]
    assert isinstance(data, dict)
    for member, file in data.items():
        assert isinstance(file, dict)
        data[member] = file["path"]
    assert_same_sample(GradioSampleSerializer.deserialize_sample_block(payload), sample)


def test_nested_block_round_trip():
    sample = make_sample("sample")
    _ = sample.members.pop(MemberId("mask"))
    member = MemberId("raw")
    clip = Clip(input=member, output=member, min=0.0, max=10.0)
    clip(sample)
    known_measure = DatasetMean(member_id=member, preceding_ops=(clip,))
    AddKnownDatasetStats(
        {known_measure: Tensor(np.arange(6, dtype=np.float32), dims=("x",))}
    )(sample)
    sample_measure = SampleMean(member_id=member, preceding_ops=(clip,))
    UpdateStats(StatsCalculator([sample_measure]))(sample)
    serialized = GradioSampleSerializer.serialize_sample_with_fixed_blocking(
        sample,
        block_shapes={MemberId("raw"): {AxisId("y"): 2, AxisId("x"): 3}},
        halo={},
    )
    assert isinstance(serialized, list)
    restored = GradioSampleSerializer.deserialize_sample(
        json.loads(json.dumps(serialized))
    )
    assert_same_sample(restored, sample)
    assert isinstance(restored.applied_ops[-1], UpdateStats)
    with pytest.raises(RuntimeError, match="reference and cannot run"):
        restored.applied_ops[-1](restored)


def test_mismatched_members():
    payload = GradioSampleSerializer.serialize_sample_block(make_sample("sample"))
    dims = payload["dims"]
    assert isinstance(dims, dict)
    _ = dims.pop("raw")
    with pytest.raises(ValueError, match="different members"):
        _ = GradioSampleSerializer.deserialize_sample_block(payload)


def test_missing_applied_ops():
    payload = GradioSampleSerializer.serialize_sample_block(make_sample("sample"))
    _ = payload.pop("applied_ops")
    with pytest.raises(ValidationError, match="applied_ops"):
        _ = GradioSampleSerializer.deserialize_sample_block(payload)


@pytest.mark.parametrize("lazy", [False, True])
def test_singleton_batch_round_trip(lazy: bool):
    tensor = Tensor(
        np.arange(6).reshape(1, 1, 2, 3), dims=["batch", "channel", "y", "x"]
    )
    if lazy:
        tensor = tensor.as_dask()
    sample = Sample(id="batch", members={MemberId("raw"): tensor}, stat={})
    restored = GradioSampleSerializer.deserialize_sample(
        GradioSampleSerializer.serialize_sample(sample)
    )
    assert_same_sample(restored, sample)


@pytest.mark.parametrize("lazy", [False, True])
def test_batch_multi_index_round_trip(lazy: bool):
    tensor = Tensor(
        np.arange(12).reshape(1, 2, 2, 3), dims=["batch", "extra", "y", "x"]
    )
    if lazy:
        tensor = tensor.as_dask()
    tensor = tensor.transpose(["batch", "y", "x"], extra_dims="stack")
    sample = Sample(id="stacked", members={MemberId("raw"): tensor}, stat={})
    payload = json.loads(json.dumps(GradioSampleSerializer.serialize_sample(sample)))
    restored = GradioSampleSerializer.deserialize_sample(payload)
    assert_same_sample(restored, sample)
    index = restored.members[MemberId("raw")].batch_multi_index
    assert index is not None
    assert index.equals(tensor.batch_multi_index)


def test_empty_sample_round_trip():
    sample = Sample(id=("empty", 0), members={}, stat={})
    restored = GradioSampleSerializer.deserialize_sample(
        json.loads(json.dumps(GradioSampleSerializer.serialize_sample(sample)))
    )
    assert_same_sample(restored, sample)


def test_deserialization_rejects_pickled_numpy_objects(tmp_path: Path):
    payload = GradioSampleSerializer.serialize_sample_block(make_sample("sample"))
    path = tmp_path / "unsafe.npy"
    np.save(path, np.array([{"value": 1}], dtype=object))
    data = payload["data"]
    assert isinstance(data, dict)
    data["raw"] = str(path)
    with pytest.raises(ValueError, match="allow_pickle=False"):
        _ = GradioSampleSerializer.deserialize_sample_block(payload)
