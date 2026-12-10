from __future__ import annotations

from collections.abc import Iterable
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from typing import Any, TypeGuard, TypeVar

import numpy as np
import pytest
import scipy  # pyright: ignore[reportMissingTypeStubs]
import xarray as xr
from numpy.typing import NDArray

from bioimageio.core._utils.type_hints import cast_and_assert
from bioimageio.core.axis import AxisId
from bioimageio.core.common import MemberId
from bioimageio.core.sample import Sample
from bioimageio.core.stat_calculators import compute_measures
from bioimageio.core.stat_measures import SampleMean, SampleQuantile, SampleStd
from bioimageio.core.tensor import Tensor


def test_sample_tracks_successful_operators_and_copies_history():
    from bioimageio.core.proc_ops import AddKnownDatasetStats, Clip

    mid = MemberId("input")
    sample = Sample(
        id=None,
        members={mid: Tensor(np.asarray([[0.0, 2.0]]), dims=("batch", "x"))},
        stat={},
    )
    clip = Clip(input=mid, output=mid, min=0.0, max=1.0)
    stats = AddKnownDatasetStats({})
    clip(sample)
    stats(sample)
    assert sample.applied_ops == (clip, stats)
    for copied in (
        sample.copy(),
        sample.copy(deep=True),
        sample.as_numpy(),
        sample.as_dask(),
        sample[{AxisId("x"): slice(None)}],
        sample.pad({}, "symmetric"),
    ):
        assert copied.applied_ops == (clip, stats)

    with pytest.raises(ValueError, match="Input"):
        Clip(input=MemberId("missing"), output=mid, min=0.0)(sample)
    assert sample.applied_ops == (clip, stats)


def test_known_dataset_statistics_compare_by_value():
    from bioimageio.core.proc_ops import AddKnownDatasetStats
    from bioimageio.core.stat_measures import DatasetMean, DatasetStd

    mid = MemberId("input")
    mean, std = DatasetMean(member_id=mid), DatasetStd(member_id=mid)
    values: NDArray[np.float64] = np.asarray([1.0, np.nan], dtype=np.float64)
    same_values: NDArray[np.float64] = np.asarray([1.0, np.nan], dtype=np.float64)
    op = AddKnownDatasetStats(
        {mean: Tensor(values, dims=("x",)).as_dask(), std: float("nan")}
    )
    same = AddKnownDatasetStats(
        {mean: Tensor(same_values, dims=("x",)), std: float("nan")}
    )
    different = AddKnownDatasetStats(
        {mean: Tensor(np.asarray([2.0, np.nan]), dims=("x",)), std: float("nan")}
    )
    wrong_axis = AddKnownDatasetStats(
        {mean: Tensor(values, dims=("y",)), std: float("nan")}
    )
    wrong_type = AddKnownDatasetStats({mean: 1.0, std: float("nan")})
    missing = AddKnownDatasetStats({mean: Tensor(values, dims=("x",))})

    assert op == same
    assert op != different
    assert op != wrong_axis
    assert op != wrong_type
    assert op != missing
    assert op != object()


def test_update_stats_records_success_but_not_failure():
    from bioimageio.core.proc_ops import Clip, UpdateStats
    from bioimageio.core.stat_calculators import StatsCalculator

    mid = MemberId("input")
    sample = Sample(
        id=None,
        members={mid: Tensor(np.asarray([0.0, 2.0]), dims=("x",))},
        stat={},
    )
    clip = Clip(input=mid, output=mid, min=0.0, max=1.0)
    clip(sample)
    invalid = UpdateStats(StatsCalculator([SampleMean(member_id=mid)]))
    with pytest.raises(ValueError, match="applied_ops"):
        invalid(sample)
    assert sample.applied_ops == (clip,)

    mean = SampleMean(member_id=mid, preceding_ops=(clip,))
    updater = UpdateStats(StatsCalculator([mean]))
    updater(sample)
    assert sample.applied_ops == (clip, updater)
    assert mean in sample.stat


@pytest.mark.parametrize("kind", ["clip", "scale_range", "normalize"])
def test_processing_uses_explicit_measure_provenance(kind: str):
    from bioimageio.core.proc_ops import (
        Clip,
        EnsureDtype,
        ScaleRange,
        ZeroMeanUnitVariance,
    )

    mid = MemberId("input")
    prior = EnsureDtype(input=mid, output=mid, dtype="float32")
    lower = SampleQuantile(member_id=mid, q=0.25, preceding_ops=(prior,))
    upper = SampleQuantile(member_id=mid, q=0.75, preceding_ops=(prior,))
    mean = SampleMean(member_id=mid, preceding_ops=(prior,))
    std = SampleStd(member_id=mid, preceding_ops=(prior,))
    if kind == "clip":
        op = Clip(input=mid, output=mid, min=lower, max=upper)
        expected_measures = (lower, upper)
        expected = np.asarray([0.25, 0.75])
    elif kind == "scale_range":
        op = ScaleRange(input=mid, output=mid, _lower=lower, _upper=upper)
        expected_measures = (lower, upper)
        expected = (np.asarray([0.0, 2.0]) - 0.25) / (0.5 + op.eps)
    else:
        op = ZeroMeanUnitVariance(input=mid, output=mid, mean=mean, std=std)
        expected_measures = (mean, std)
        expected = (np.asarray([0.0, 2.0]) - 1.0) / (2.0 + op.eps)

    required = op.get_required_measures()
    assert all(
        any(actual is expected for actual in required) for expected in expected_measures
    )
    sample = Sample(
        id=None,
        members={mid: Tensor(np.asarray([0.0, 2.0]), dims=("x",))},
        stat={lower: 0.25, upper: 0.75, mean: 1.0, std: 2.0},
    )
    op(sample)
    np.testing.assert_allclose(sample.members[mid].to_numpy(), expected)


def test_scale_range_replace_preserves_quantile_inputs():
    from bioimageio.core.proc_ops import ScaleRange

    mid = MemberId("input")
    default = ScaleRange(mid, mid)
    assert replace(default, eps=0.01).lower == default.lower
    assert replace(default, eps=0.01).upper == default.upper
    lower = SampleQuantile(member_id=mid, q=0.25)
    upper = SampleQuantile(member_id=mid, q=0.75)
    explicit = ScaleRange(mid, mid, _lower=lower, _upper=upper)
    updated = replace(explicit, eps=0.01)
    assert updated.lower == lower
    assert updated.upper == upper
    explicit_defaults = replace(default, _lower=default.lower, _upper=default.upper)
    assert default == explicit_defaults
    assert hash(default) == hash(explicit_defaults)


def test_scale_mean_variance_uses_explicit_measures_for_each_member():
    from bioimageio.core.proc_ops import Clip, ScaleMeanVariance

    mid, ref = MemberId("input"), MemberId("reference")
    input_clip = Clip(input=mid, output=mid, min=0.0, max=1.0)
    ref_clip = Clip(input=ref, output=ref, min=0.0, max=2.0)
    op = ScaleMeanVariance(
        input=mid,
        output=mid,
        reference_tensor=ref,
        _mean=SampleMean(member_id=mid, preceding_ops=(input_clip,)),
        _std=SampleStd(member_id=mid, preceding_ops=(input_clip,)),
        _ref_mean=SampleMean(member_id=ref, preceding_ops=(ref_clip,)),
        _ref_std=SampleStd(member_id=ref, preceding_ops=(ref_clip,)),
    )
    assert op.mean.preceding_ops == (input_clip,)
    assert op.std.preceding_ops == (input_clip,)
    assert op.ref_mean.preceding_ops == (ref_clip,)
    assert op.ref_std.preceding_ops == (ref_clip,)
    assert op.get_required_measures() == {op.mean, op.std, op.ref_mean, op.ref_std}

    sample = Sample(
        id=None,
        members={mid: Tensor(np.asarray([1.0, 3.0]), dims=("x",))},
        stat={op.mean: 1.0, op.std: 2.0, op.ref_mean: 4.0, op.ref_std: 3.0},
    )
    op(sample)
    np.testing.assert_allclose(
        sample.members[mid].to_numpy(),
        (np.asarray([1.0, 3.0]) - 1.0) / (2.0 + op.eps) * (3.0 + op.eps) + 4.0,
    )


def test_scale_mean_variance_defaults_unspecified_measures():
    from bioimageio.core.proc_ops import Clip, ScaleMeanVariance

    mid, ref = MemberId("input"), MemberId("reference")
    prior = Clip(input=mid, output=mid, min=0.0, max=1.0)
    mean = SampleMean(member_id=mid, preceding_ops=(prior,))
    op = ScaleMeanVariance(input=mid, output=mid, reference_tensor=ref, _mean=mean)

    assert op.mean is mean
    assert op.std == SampleStd(member_id=mid)
    assert op.ref_mean == SampleMean(member_id=ref)
    assert op.ref_std == SampleStd(member_id=ref)
    assert replace(op, eps=0.01).mean is mean

    default_op = ScaleMeanVariance(input=mid, output=mid, reference_tensor=ref)
    explicit_default = replace(default_op, _mean=SampleMean(member_id=mid))
    assert default_op == explicit_default
    assert hash(default_op) == hash(explicit_default)


def test_scale_mean_variance_rejects_mismatched_explicit_measures():
    from bioimageio.core.proc_ops import ScaleMeanVariance
    from bioimageio.core.stat_measures import DatasetStd

    mid, ref = MemberId("input"), MemberId("reference")
    with pytest.raises(ValueError, match="members, axes and scope"):
        _ = ScaleMeanVariance(
            input=mid, output=mid, reference_tensor=ref, _mean=SampleMean(member_id=ref)
        )
    with pytest.raises(ValueError, match="members, axes and scope"):
        _ = ScaleMeanVariance(input=mid, output=mid, _std=DatasetStd(member_id=mid))
    with pytest.raises(ValueError, match="members, axes and scope"):
        _ = ScaleMeanVariance(
            input=mid,
            output=mid,
            axes=(AxisId("x"),),
            _mean=SampleMean(member_id=mid, axes=(AxisId("y"),)),
        )


def test_described_processing_constructs_measures_with_member_provenance():
    from bioimageio.core.proc_ops import Clip, ScaleMeanVariance, ScaleRange, get_proc
    from bioimageio.spec.model import v0_5

    mid, ref = MemberId("input"), MemberId("reference")
    input_clip = Clip(input=mid, output=mid, min=0.0, max=1.0)
    ref_clip = Clip(input=ref, output=ref, min=0.0, max=2.0)
    preceding = (input_clip, ref_clip)
    axes = [v0_5.AxisId("x")]
    scale = get_proc(
        v0_5.ScaleMeanVarianceDescr(
            kwargs=v0_5.ScaleMeanVarianceKwargs(reference_tensor=ref, axes=axes)
        ),
        mid,
        preceding_ops=preceding,
    )
    assert isinstance(scale, ScaleMeanVariance)
    assert scale.mean.preceding_ops == scale.std.preceding_ops == (input_clip,)
    assert scale.ref_mean.preceding_ops == scale.ref_std.preceding_ops == (ref_clip,)

    range_op = get_proc(
        v0_5.ScaleRangeDescr(
            kwargs=v0_5.ScaleRangeKwargs(reference_tensor=ref, axes=axes)
        ),
        mid,
        preceding_ops=preceding,
    )
    assert isinstance(range_op, ScaleRange)
    assert range_op.lower.preceding_ops == range_op.upper.preceding_ops == (ref_clip,)


def test_v04_fixed_zmuv_is_immutable():
    from bioimageio.core.proc_ops import (
        FixedZeroMeanUnitVariance,
        get_proc,
    )
    from bioimageio.spec.model import v0_4

    descr = v0_4.ZeroMeanUnitVarianceDescr(
        name="zero_mean_unit_variance",
        kwargs=v0_4.ZeroMeanUnitVarianceKwargs(
            mode="fixed",
            axes="yx",
            mean=[1.0, 2.0],
            std=[3.0, 4.0],
        ),
    )
    proc = get_proc(descr, MemberId("input"), tensor_axes="bcyx")
    assert isinstance(proc, FixedZeroMeanUnitVariance)
    assert proc.axis == AxisId("channel")
    assert proc.mean == (1.0, 2.0)
    assert hash(proc)
    with pytest.raises(FrozenInstanceError):
        proc.eps = 1e-5  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.parametrize("activation", ["sigmoid", "softmax"])
@pytest.mark.parametrize("lazy", [False, True])
def test_activations_preserve_physical_metadata(activation: str, lazy: bool):
    from bioimageio.core.proc_ops import Sigmoid, Softmax

    tensor = Tensor(np.arange(12, dtype=np.float32).reshape(3, 4), dims="yx")
    tensor.set_physical_scale({AxisId("y"): 0.25, AxisId("x"): 0.2})
    tensor.set_physical_scale_unit({AxisId("y"): "um", AxisId("x"): "um"})
    if lazy:
        tensor = tensor.as_dask()
    mid = MemberId("input")
    sample = Sample(members={mid: tensor}, stat={}, id=None)
    op = (
        Sigmoid(mid, mid)
        if activation == "sigmoid"
        else Softmax(mid, mid, axis=AxisId("x"))
    )
    op(sample)
    actual = sample.members[mid]
    assert actual.get_physical_scale() == tensor.get_physical_scale()
    assert actual.get_physical_scale_unit() == tensor.get_physical_scale_unit()
    assert actual.dims == tensor.dims


@pytest.mark.parametrize("postprocessing", ["cellpose", "stardist"])
def test_instance_postprocessing_preserves_physical_metadata(
    postprocessing: str, monkeypatch: pytest.MonkeyPatch
):
    from bioimageio.core._ops_cellpose import CellposeFlowDynamics
    from bioimageio.core._ops_stardist import StardistPostprocessing2D

    mid = MemberId("prediction")
    tensor = Tensor(np.zeros((1, 3, 2, 4), dtype=np.float32), dims="bcyx")
    tensor.set_physical_scale({AxisId("y"): 0.6, AxisId("x"): 0.9})
    tensor.set_physical_scale_unit({AxisId("y"): "um", AxisId("x"): "um"})
    sample = Sample(members={mid: tensor}, stat={}, id=None)
    if postprocessing == "cellpose":

        def cellpose_labels(
            self: CellposeFlowDynamics, x: Tensor
        ) -> NDArray[np.uint16]:
            return np.zeros((1, *x.shape[1:]), dtype=np.uint16)

        monkeypatch.setattr(CellposeFlowDynamics, "_apply_impl", cellpose_labels)
        op = CellposeFlowDynamics(labels_id=mid)
        op(sample)
        expected = {AxisId("y"): 0.6, AxisId("x"): 0.9}
    else:

        def stardist_labels(
            self: StardistPostprocessing2D,
            prob: NDArray[Any],
            dist: NDArray[Any],
            spatial_shape: tuple[int, int],
        ) -> NDArray[np.int32]:
            return np.zeros(spatial_shape, dtype=np.int32)

        monkeypatch.setattr(StardistPostprocessing2D, "_impl", stardist_labels)
        stardist = StardistPostprocessing2D(
            prob_dist_input_id=mid,
            instance_labels_output_id=mid,
            grid=(2, 3),
            prob_threshold=0.5,
            nms_threshold=0.4,
            b=0,
            n_rays=2,
        )
        stardist(sample)
        expected = {AxisId("y"): 0.3, AxisId("x"): 0.3}
    actual = sample.members[mid]
    assert {a: actual.get_physical_scale()[a] for a in expected} == pytest.approx(
        expected
    )
    assert actual.get_physical_scale_unit() == tensor.get_physical_scale_unit()


@pytest.fixture(scope="module")
def tid():
    return MemberId("data123")


def test_scale_linear(tid: MemberId):
    from bioimageio.core.proc_ops import ScaleLinear

    data = xr.DataArray(np.arange(6).reshape((1, 2, 3)), dims=("x", "y", "channel"))
    sample = Sample(members={tid: Tensor.from_xarray(data)}, stat={}, id=None)

    op = ScaleLinear(
        input=tid, output=tid, offset=(1, 2, 42), gain=(1, 2, 3), axis=AxisId("channel")
    )
    op(sample)

    expected = xr.DataArray(
        np.array([[[1, 4, 48], [4, 10, 57]]]), dims=("x", "y", "channel")
    )
    xr.testing.assert_allclose(expected, sample.members[tid].data, rtol=1e-5, atol=1e-7)


def test_scale_linear_no_channel(tid: MemberId):
    from bioimageio.core.proc_ops import ScaleLinear

    op = ScaleLinear(tid, tid, offset=1, gain=2)
    data = xr.DataArray(np.arange(6).reshape(2, 3), dims=("x", "y"))
    sample = Sample(members={tid: Tensor.from_xarray(data)}, stat={}, id=None)
    op(sample)

    expected = xr.DataArray(np.array([[1, 3, 5], [7, 9, 11]]), dims=("x", "y"))
    xr.testing.assert_allclose(expected, sample.members[tid].data, rtol=1e-5, atol=1e-7)


def test_scale_linear_description_with_scalar_and_axis_values(tid: MemberId):
    from bioimageio.core.proc_ops import ScaleLinear
    from bioimageio.spec.model import v0_5

    descr = v0_5.ScaleLinearDescr(
        kwargs=v0_5.ScaleLinearAlongAxisKwargs(
            axis=v0_5.AxisId("channel"), gain=[2.0, 3.0], offset=1.0
        )
    )
    op = ScaleLinear.from_proc_descr(descr, tid)
    assert op.gain == (2.0, 3.0)
    assert op.offset == (1.0, 1.0)
    assert op.get_descr() == descr
    op = replace(op, offset=1.0)
    sample = Sample(
        members={tid: Tensor(np.asarray([1.0, 2.0]), dims=("channel",))},
        stat={},
        id=None,
    )
    op(sample)
    np.testing.assert_allclose(sample.members[tid].to_numpy(), [3.0, 7.0])


@pytest.mark.parametrize("axis", [None, AxisId("channel")])
def test_fixed_normalization_description_round_trip(tid: MemberId, axis: AxisId | None):
    from bioimageio.core.proc_ops import FixedZeroMeanUnitVariance

    op = FixedZeroMeanUnitVariance(
        tid,
        tid,
        mean=1.0 if axis is None else (1.0, 2.0),
        std=3.0 if axis is None else (3.0, 4.0),
        axis=axis,
    )
    assert FixedZeroMeanUnitVariance.from_proc_descr(op.get_descr(), tid) == op


@pytest.mark.parametrize("kind", ["scale", "normalize"])
def test_processing_rejects_data_array_parameters(tid: MemberId, kind: str):
    from bioimageio.core.proc_ops import FixedZeroMeanUnitVariance, ScaleLinear

    value: Any = xr.DataArray([1.0, 2.0], dims=("channel",))
    with pytest.raises(TypeError, match="scalars"):
        if kind == "scale":
            _ = ScaleLinear(tid, tid, gain=value, offset=value)
        else:
            _ = FixedZeroMeanUnitVariance(tid, tid, mean=value, std=value)


T = TypeVar("T")


def is_iterable(val: Iterable[T], inner: type[T]) -> TypeGuard[Iterable[T]]:
    """Determines whether all objects in the list are strings"""
    return all(isinstance(x, inner) for x in val)


def test_zero_mean_unit_variance(tid: MemberId):
    from bioimageio.core.proc_ops import ZeroMeanUnitVariance

    data = xr.DataArray(np.arange(9).reshape(3, 3), dims=("x", "y"))
    sample = Sample(members={tid: Tensor.from_xarray(data)}, stat={}, id=None)
    m = SampleMean(member_id=tid)
    std = SampleStd(member_id=tid)
    op = ZeroMeanUnitVariance(tid, tid, m, std)
    req = op.get_required_measures()
    sample.stat = compute_measures(req, [sample])
    op(sample)

    expected = xr.DataArray(
        np.array(
            [
                [-1.54919274, -1.16189455, -0.77459637],
                [-0.38729818, 0.0, 0.38729818],
                [0.77459637, 1.16189455, 1.54919274],
            ]
        ),
        dims=("x", "y"),
    )
    xr.testing.assert_allclose(expected, sample.members[tid].data, rtol=1e-5, atol=1e-7)


def test_zero_mean_unit_variance_fixed(tid: MemberId):
    from bioimageio.core.proc_ops import FixedZeroMeanUnitVariance

    op = FixedZeroMeanUnitVariance(
        tid,
        tid,
        mean=(3, 4, 5),
        std=(2.44948974, 2.44948974, 2.44948974),
        axis=AxisId("channel"),
    )
    data = xr.DataArray(np.arange(9).reshape((1, 3, 3)), dims=("batch", "channel", "x"))
    expected = xr.DataArray(
        np.array(
            [
                [
                    [-1.22474487, -0.81649658, -0.40824829],
                    [-0.40824829, 0.0, 0.40824829],
                    [0.40824829, 0.81649658, 1.22474487],
                ]
            ]
        ),
        dims=("batch", "channel", "x"),
    )
    sample = Sample(members={tid: Tensor.from_xarray(data)}, stat={}, id=None)
    op(sample)
    xr.testing.assert_allclose(expected, sample.members[tid].data, rtol=1e-5, atol=1e-7)


def test_zero_mean_unit_variance_fixed2(tid: MemberId):
    from bioimageio.core.proc_ops import FixedZeroMeanUnitVariance

    np_data = np.arange(9).reshape(3, 3).astype("float32")
    mean = float(np_data.mean())
    std = float(np_data.mean())
    eps = 1.0e-7
    op = FixedZeroMeanUnitVariance(tid, tid, mean=mean, std=std, eps=eps)

    data = xr.DataArray(np_data, dims=("x", "y"))
    sample = Sample(members={tid: Tensor.from_xarray(data)}, stat={}, id=None)
    expected = xr.DataArray((np_data - mean) / (std + eps), dims=("x", "y"))
    op(sample)
    xr.testing.assert_allclose(expected, sample.members[tid].data, rtol=1e-5, atol=1e-7)


def test_zero_mean_unit_across_axes(tid: MemberId):
    from bioimageio.core.proc_ops import ZeroMeanUnitVariance

    data = xr.DataArray(np.arange(18).reshape((2, 3, 3)), dims=("channel", "x", "y"))

    op = ZeroMeanUnitVariance(
        tid,
        tid,
        SampleMean(member_id=tid, axes=(AxisId("x"), AxisId("y"))),
        SampleStd(member_id=tid, axes=(AxisId("x"), AxisId("y"))),
    )
    sample = Sample(members={tid: Tensor.from_xarray(data)}, stat={}, id=None)
    sample.stat = compute_measures(op.get_required_measures(), [sample])

    expected = xr.concat(
        [
            cast_and_assert(
                xr.DataArray, (data[i : i + 1] - data[i].mean()) / data[i].std()
            )
            for i in range(2)
        ],
        dim="channel",
    )
    op(sample)
    xr.testing.assert_allclose(expected, sample.members[tid].data, rtol=1e-5, atol=1e-7)


def test_binarize(tid: MemberId):
    from bioimageio.core.proc_ops import Binarize

    op = Binarize(tid, tid, threshold=14)
    data = xr.DataArray(np.arange(30).reshape((2, 3, 5)), dims=("x", "y", "channel"))
    sample = Sample(members={tid: Tensor.from_xarray(data)}, stat={}, id=None)
    expected = xr.zeros_like(data)
    expected[{"x": slice(1, None)}] = 1
    op(sample)
    xr.testing.assert_allclose(expected, sample.members[tid].data)


def test_binarize2(tid: MemberId):
    from bioimageio.core.proc_ops import Binarize

    shape = (3, 32, 32)
    axes = ("channel", "y", "x")
    np_data = np.random.rand(*shape)
    data = xr.DataArray(np_data, dims=axes)

    threshold = 0.5
    exp = xr.DataArray(np_data > threshold, dims=axes)

    sample = Sample(members={tid: Tensor.from_xarray(data)}, stat={}, id=None)
    binarize = Binarize(tid, tid, threshold=threshold)
    binarize(sample)
    xr.testing.assert_allclose(exp, sample.members[tid].data)


def test_clip(tid: MemberId):
    from bioimageio.core.proc_ops import Clip

    op = Clip(tid, tid, min=3, max=5)
    data = xr.DataArray(np.arange(9).reshape(3, 3), dims=("x", "y"))
    sample = Sample(members={tid: Tensor.from_xarray(data)}, stat={}, id=None)

    expected = xr.DataArray(
        np.array([[3, 3, 3], [3, 4, 5], [5, 5, 5]]), dims=("x", "y")
    )
    op(sample)
    xr.testing.assert_equal(expected, sample.members[tid].data)


def test_clip_percentiles():
    from bioimageio.core.proc_ops import Clip
    from bioimageio.core.stat_measures import SampleQuantile
    from bioimageio.spec.model.v0_5 import AxisId, ClipDescr, ClipKwargs

    descr = ClipDescr(
        kwargs=ClipKwargs(min_percentile=30, max_percentile=70, axes=(AxisId("x"),))
    )
    op = Clip.from_proc_descr(
        descr,
        member_id=MemberId("data"),
    )
    assert op.get_required_measures() == {
        SampleQuantile(
            member_id=MemberId("data"),
            scope="sample",
            name="quantile",
            q=0.3,
            axes=(AxisId("x"),),
            method="inverted_cdf",
        ),
        SampleQuantile(
            member_id=MemberId("data"),
            scope="sample",
            name="quantile",
            q=0.7,
            axes=(AxisId("x"),),
            method="inverted_cdf",
        ),
    }

    data = xr.DataArray(np.arange(15).reshape(3, 5), dims=("channel", "x"))
    sample = Sample(
        members={MemberId("data"): Tensor.from_xarray(data)}, stat={}, id=None
    )
    sample.stat = compute_measures(op.get_required_measures(), [sample])

    expected = xr.DataArray(
        np.array([[1, 1, 2, 3, 3], [6, 6, 7, 8, 8], [11, 11, 12, 13, 13]]),
        dims=("channel", "x"),
    )
    op(sample)
    xr.testing.assert_equal(expected, sample.members[MemberId("data")].data)


def test_combination_of_op_steps_with_dims_specified(tid: MemberId):
    from bioimageio.core.proc_ops import ZeroMeanUnitVariance

    data = xr.DataArray(np.arange(18).reshape((2, 3, 3)), dims=("channel", "x", "y"))
    sample = Sample(members={tid: Tensor.from_xarray(data)}, stat={}, id=None)
    op = ZeroMeanUnitVariance(
        tid,
        tid,
        SampleMean(
            member_id=tid,
            axes=(AxisId("x"), AxisId("y")),
        ),
        SampleStd(
            member_id=tid,
            axes=(AxisId("x"), AxisId("y")),
        ),
    )
    sample.stat = compute_measures(op.get_required_measures(), [sample])

    expected = xr.DataArray(
        np.array(
            [
                [
                    [-1.54919274, -1.16189455, -0.77459637],
                    [-0.38729818, 0.0, 0.38729818],
                    [0.77459637, 1.16189455, 1.54919274],
                ],
                [
                    [-1.54919274, -1.16189455, -0.77459637],
                    [-0.38729818, 0.0, 0.38729818],
                    [0.77459637, 1.16189455, 1.54919274],
                ],
            ]
        ),
        dims=("channel", "x", "y"),
    )

    op(sample)
    xr.testing.assert_allclose(expected, sample.members[tid].data, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize(
    "axes",
    [
        None,
        tuple(map(AxisId, "cy")),
        tuple(map(AxisId, "cyx")),
        tuple(map(AxisId, "x")),
    ],
)
def test_scale_mean_variance(tid: MemberId, axes: tuple[AxisId, ...] | None):
    from bioimageio.core.proc_ops import ScaleMeanVariance

    shape = (3, 32, 46)
    ipt_axes = ("channel", "y", "x")
    np_data = np.random.rand(*shape)
    ipt_data = xr.DataArray(np_data, dims=ipt_axes)
    ref_data = xr.DataArray((np_data * 2) + 3, dims=ipt_axes)

    op = ScaleMeanVariance(tid, tid, reference_tensor=MemberId("ref_name"), axes=axes)
    sample = Sample(
        members={
            tid: Tensor.from_xarray(ipt_data),
            MemberId("ref_name"): Tensor.from_xarray(ref_data),
        },
        stat={},
        id=None,
    )
    sample.stat = compute_measures(op.get_required_measures(), [sample])
    op(sample)
    xr.testing.assert_allclose(ref_data, sample.members[tid].data, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize(
    "axes_str",
    [None, "cy", "y", "yx"],
)
def test_scale_mean_variance_per_channel(tid: MemberId, axes_str: str | None):
    from bioimageio.core.proc_ops import ScaleMeanVariance

    axes = None if axes_str is None else tuple(map(AxisId, axes_str))

    shape = (3, 32, 46)
    ipt_axes = ("channel", "y", "x")
    np_data = np.random.rand(*shape)
    ipt_data = xr.DataArray(np_data, dims=ipt_axes)

    # set different mean, std per channel
    np_ref_data = np.stack([d * i + i for i, d in enumerate(np_data, start=2)])
    ref_data = xr.DataArray(np_ref_data, dims=ipt_axes)

    op = ScaleMeanVariance(tid, tid, reference_tensor=MemberId("ref_name"), axes=axes)
    sample = Sample(
        members={
            tid: Tensor.from_xarray(ipt_data),
            MemberId("ref_name"): Tensor.from_xarray(ref_data),
        },
        stat={},
        id=None,
    )
    sample.stat = compute_measures(op.get_required_measures(), [sample])
    op(sample)

    if axes is not None and AxisId("channel") not in axes:
        # mean,std per channel should match exactly
        xr.testing.assert_allclose(
            ref_data, sample.members[tid].data, rtol=1e-5, atol=1e-7
        )
    else:
        # mean,std across channels should not match
        with pytest.raises(AssertionError):
            xr.testing.assert_allclose(
                ref_data, sample.members[tid].data, rtol=1e-5, atol=1e-7
            )


def test_scale_range(tid: MemberId):
    from bioimageio.core.proc_ops import ScaleRange

    op = ScaleRange(tid, tid)
    np_data = np.arange(9).reshape(3, 3).astype("float32")
    data = xr.DataArray(np_data, dims=("x", "y"))
    sample = Sample(members={tid: Tensor.from_xarray(data)}, stat={}, id=None)
    sample.stat = compute_measures(op.get_required_measures(), [sample])

    eps = 1.0e-6
    mi, ma = np_data.min(), np_data.max()
    expected = (np_data - mi) / (ma - mi + eps)

    op(sample)
    assert sample.members[tid].dims == ("x", "y")
    assert sample.members[tid].shape == (3, 3)
    np.testing.assert_allclose(
        expected, sample.members[tid].to_numpy(), rtol=1e-5, atol=1e-7
    )


def test_scale_range_axes(tid: MemberId):
    from bioimageio.core.proc_ops import ScaleRange

    eps = 1.0e-6

    lower_quantile = SampleQuantile(
        member_id=tid, q=0.1, axes=(AxisId("x"), AxisId("y")), method="linear"
    )
    upper_quantile = SampleQuantile(
        member_id=tid, q=0.9, axes=(AxisId("x"), AxisId("y")), method="linear"
    )
    op = ScaleRange(tid, tid, lower_quantile, upper_quantile, eps=eps)

    np_data = np.arange(18).reshape((2, 3, 3)).astype("float32")
    data = Tensor.from_xarray(xr.DataArray(np_data, dims=("channel", "x", "y")))
    sample = Sample(members={tid: data}, stat={}, id=None)

    p_low_direct = lower_quantile.compute(sample)
    p_up_direct = upper_quantile.compute(sample)

    p_low_expected = np.quantile(np_data, lower_quantile.q, axis=(1, 2), keepdims=True)
    p_up_expected = np.quantile(np_data, upper_quantile.q, axis=(1, 2), keepdims=True)

    np.testing.assert_allclose(p_low_expected.squeeze(), p_low_direct)
    np.testing.assert_allclose(p_up_expected.squeeze(), p_up_direct)

    sample.stat = compute_measures(op.get_required_measures(), [sample])

    np.testing.assert_allclose(p_low_expected.squeeze(), sample.stat[lower_quantile])
    np.testing.assert_allclose(p_up_expected.squeeze(), sample.stat[upper_quantile])

    expected = (np_data - p_low_expected) / (p_up_expected - p_low_expected + eps)

    op(sample)
    assert sample.members[tid].dims == ("channel", "x", "y")
    np.testing.assert_allclose(
        expected, sample.members[tid].to_numpy(), rtol=1e-5, atol=1e-7
    )


def test_sigmoid(tid: MemberId):
    from bioimageio.core.proc_ops import Sigmoid

    shape = (3, 32, 32)
    axes = ("channel", "y", "x")
    np_data = np.random.rand(*shape)
    data = xr.DataArray(np_data, dims=axes)
    sample = Sample(members={tid: Tensor.from_xarray(data)}, stat={}, id=None)
    sigmoid = Sigmoid(tid, tid)
    sigmoid(sample)

    exp = xr.DataArray(1.0 / (1 + np.exp(-np_data)), dims=axes)
    xr.testing.assert_allclose(exp, sample.members[tid].data, rtol=1e-5, atol=1e-7)


def test_softmax(tid: MemberId):
    from bioimageio.core.proc_ops import Softmax

    shape = (3, 32, 32)
    axes = ("channel", "y", "x")
    np_data = np.random.rand(*shape)
    data = xr.DataArray(np_data, dims=axes)
    sample = Sample(members={tid: Tensor.from_xarray(data)}, stat={}, id=None)
    softmax = Softmax(tid, tid, axis=AxisId("channel"))
    softmax(sample)

    exp = xr.DataArray(
        np.exp(np_data - np.max(np_data, axis=0, keepdims=True))
        / np.sum(np.exp(np_data - np.max(np_data, axis=0, keepdims=True)), axis=0),
        dims=axes,
    )
    xr.testing.assert_allclose(exp, sample.members[tid].data, rtol=1e-5, atol=1e-7)


def test_softmax_with_scipy(tid: MemberId):
    from bioimageio.core.proc_ops import Softmax

    shape = (3, 32, 32)
    axes = ("channel", "y", "x")
    np_data = np.random.rand(*shape)
    data = xr.DataArray(np_data, dims=axes)
    sample = Sample(members={tid: Tensor.from_xarray(data)}, stat={}, id=None)
    softmax = Softmax(tid, tid, axis=AxisId("channel"))
    softmax(sample)

    exp = xr.DataArray(
        scipy.special.softmax(np_data, axis=0),
        dims=axes,
    )
    xr.testing.assert_allclose(exp, sample.members[tid].data, rtol=1e-5, atol=1e-7)


def test_softmax_from_spec_descr(tid: MemberId, tmp_path: Path):
    """Verify the full spec→runtime path for softmax postprocessing.

    SoftmaxDescr (bioimageio.spec v0.5.9+) must be:
      1. Accepted as a valid postprocessing descriptor by the spec.
      2. Correctly dispatched by get_proc() to the Softmax operator.
      3. Numerically identical to scipy.special.softmax over the channel axis.

    This test guards against regressions where softmax is defined in the spec
    but silently dropped or misrouted in the core runtime. It also documents
    that softmax postprocessing IS supported end-to-end without needing to
    embed it inside the model's forward() method.
    """
    from bioimageio.core.proc_ops import Softmax, get_proc
    from bioimageio.spec.model import v0_5

    shape = (3, 16, 16)
    axes = ("channel", "y", "x")
    np_data = np.random.rand(*shape).astype(np.float32)
    data = xr.DataArray(np_data, dims=axes)
    sample = Sample(members={tid: Tensor.from_xarray(data)}, stat={}, id=None)

    # Write a dummy test tensor so FileDescr validates
    test_npy = tmp_path / "test.npy"
    np.save(test_npy, np_data)

    # Build spec descriptor — SoftmaxDescr requires bioimageio.spec >= 0.5.9
    softmax_descr = v0_5.SoftmaxDescr(kwargs=v0_5.SoftmaxKwargs(axis=AxisId("channel")))
    tensor_descr = v0_5.OutputTensorDescr(
        id=v0_5.TensorId(str(tid)),
        axes=[
            v0_5.ChannelAxis(
                channel_names=[
                    v0_5.Identifier("c0"),
                    v0_5.Identifier("c1"),
                    v0_5.Identifier("c2"),
                ]
            ),
            v0_5.SpaceOutputAxis(id=AxisId("y"), size=16),
            v0_5.SpaceOutputAxis(id=AxisId("x"), size=16),
        ],
        test_tensor=v0_5.FileDescr(source=test_npy),
        postprocessing=[softmax_descr],
    )

    # Dispatch through get_proc — must return a Softmax instance
    op = get_proc(softmax_descr, tensor_descr)
    assert isinstance(op, Softmax), f"Expected Softmax, got {type(op)}"

    # Apply and verify numerical correctness
    op(sample)
    expected = scipy.special.softmax(np_data, axis=0)
    xr.testing.assert_allclose(
        xr.DataArray(expected, dims=axes),
        sample.members[tid].data,
        rtol=1e-5,
        atol=1e-7,
    )

    # Output must be a valid probability distribution (sums to 1 over channel axis)
    out_data = sample.members[tid].data
    assert out_data is not None
    channel_sums = cast_and_assert(xr.DataArray, out_data.sum(dim="channel"))
    xr.testing.assert_allclose(
        channel_sums, xr.ones_like(channel_sums), atol=1e-6, rtol=0
    )


def test_custom_postprocessing_callable_class(tid: MemberId) -> None:
    """CustomPostprocessing loads a callable class from source bytes and applies it."""
    from bioimageio.core.proc_ops import CustomProcessingBlockwise

    class DoubleValues:
        def __init__(self, scale: float = 2.0) -> None:
            super().__init__()
            self.scale = scale

        def __call__(self, array: NDArray[Any]) -> NDArray[Any]:
            return (array * self.scale).astype(np.float32)

    data = xr.DataArray(np.ones((2, 3), dtype=np.float32), dims=("y", "x"))
    out_id = MemberId("out")
    sample = Sample(members={out_id: Tensor.from_xarray(data)}, stat={}, id=None)
    scale = {AxisId("y"): 0.25, AxisId("x"): 0.2}
    unit = {AxisId("y"): "um", AxisId("x"): "um"}
    sample.members[out_id].set_physical_scale(scale)
    sample.members[out_id].set_physical_scale_unit(unit)

    op = CustomProcessingBlockwise(
        input=out_id,
        output=out_id,
        custom_factory=DoubleValues,
        kwargs={"scale": 3.0},
    )
    op(sample)
    assert sample.members[out_id].get_physical_scale() == scale
    assert sample.members[out_id].get_physical_scale_unit() == unit

    expected = xr.DataArray(np.full((2, 3), 3.0, dtype=np.float32), dims=("y", "x"))
    xr.testing.assert_allclose(
        expected, sample.members[out_id].data, rtol=1e-5, atol=1e-7
    )


def test_custom_postprocessing_factory_function(tid: MemberId) -> None:
    """CustomPostprocessing also works with a factory-function style callable."""
    from bioimageio.core.proc_ops import CustomProcessingBlockwise

    def threshold_op(threshold: float = 0.5):
        def run(array: NDArray[Any]) -> NDArray[Any]:
            return (array > threshold).astype(np.uint8)

        return run

    np_data = np.array([[0.1, 0.6], [0.4, 0.9]], dtype=np.float32)
    data = xr.DataArray(np_data, dims=("y", "x"))
    out_id = MemberId("out2")
    sample = Sample(members={out_id: Tensor.from_xarray(data)}, stat={}, id=None)
    scale = {AxisId("y"): 0.25, AxisId("x"): 0.2}
    unit = {AxisId("y"): "um", AxisId("x"): "um"}
    sample.members[out_id].set_physical_scale(scale)
    sample.members[out_id].set_physical_scale_unit(unit)

    op = CustomProcessingBlockwise(
        input=out_id,
        output=out_id,
        custom_factory=threshold_op,
        kwargs={"threshold": 0.5},
    )
    op(sample)
    assert sample.members[out_id].get_physical_scale() == scale
    assert sample.members[out_id].get_physical_scale_unit() == unit

    expected = xr.DataArray(np.array([[0, 1], [0, 1]], dtype=np.uint8), dims=("y", "x"))
    xr.testing.assert_equal(expected, sample.members[out_id].data)


@pytest.mark.parametrize("blockwise", [True, False])
def test_custom_processing_blockwise_flag(
    tmp_path: Path, tid: MemberId, blockwise: bool
) -> None:
    """`CustomProcessingDescr.blockwise` selects a blockwise or samplewise operator."""
    from bioimageio.core._op_base import BlockwiseOperator, SamplewiseOperator
    from bioimageio.core.proc_ops import (
        CustomProcessingBlockwise,
        CustomProcessingSamplewise,
        get_proc,
    )
    from bioimageio.spec.model import v0_5

    src = tmp_path / "my_custom_proc.py"
    _ = src.write_text("""
def add_offset(offset=1.0):
    def run(array):
        return array + offset

    return run
""")
    descr = v0_5.CustomProcessingDescr(
        id="custom",
        blockwise=blockwise,
        callable="add_offset",
        source=src,
        kwargs={"offset": 2.0},
    )
    op = get_proc(descr, tid)
    if blockwise:
        assert type(op) is CustomProcessingBlockwise
        assert isinstance(op, BlockwiseOperator)
        assert not isinstance(op, SamplewiseOperator)
    else:
        assert type(op) is CustomProcessingSamplewise
        assert isinstance(op, SamplewiseOperator)
        assert not isinstance(op, BlockwiseOperator)

    assert op.blockwise == blockwise

    data = xr.DataArray(np.zeros((2, 3), dtype=np.float32), dims=("y", "x"))
    sample = Sample(members={tid: Tensor.from_xarray(data)}, stat={}, id=None)
    op(sample)
    xr.testing.assert_equal(
        xr.full_like(data, 2.0), cast_and_assert(xr.DataArray, sample.members[tid].data)
    )
    assert sample.applied_ops == (op,)


def test_samplewise_custom_postprocessing_splits_prediction_pipeline(
    tid: MemberId,
) -> None:
    from unittest.mock import MagicMock

    from bioimageio.core._prediction_pipeline import PredictionPipeline
    from bioimageio.core.proc_ops import (
        CustomProcessingBlockwise,
        CustomProcessingSamplewise,
        Sigmoid,
    )
    from bioimageio.spec.model import v0_4

    def identity():
        def run(array: NDArray[Any]) -> NDArray[Any]:
            return array

        return run

    blockwise_op = CustomProcessingBlockwise(
        tid, tid, custom_factory=identity, kwargs={}
    )
    samplewise_op = CustomProcessingSamplewise(
        tid, tid, custom_factory=identity, kwargs={}
    )
    sigmoid = Sigmoid(tid, tid)

    model_descr = MagicMock(spec=v0_4.ModelDescr)
    model_descr.inputs = []
    model_descr.outputs = []
    model_descr.run_mode = None
    pp = PredictionPipeline(
        name="test",
        model_description=model_descr,
        preprocessing=[],
        postprocessing=[blockwise_op, samplewise_op, sigmoid],
        model_adapter=MagicMock(),
    )
    assert pp.has_samplewise_postprocessing
    with pytest.raises(NotImplementedError, match="CustomProcessingSamplewise"):
        pp.raise_for_non_blockwise_postprocessing()

    data = xr.DataArray(np.zeros((2, 3), dtype=np.float32), dims=("y", "x"))
    sample = Sample(members={tid: Tensor.from_xarray(data)}, stat={}, id=None)
    pp.apply_blockwise_postprocessing(sample)
    assert sample.applied_ops == (blockwise_op,)
    pp.apply_samplewise_postprocessing(sample)
    assert sample.applied_ops == (blockwise_op, samplewise_op, sigmoid)


@pytest.mark.parametrize("blockwise", [True, False])
def test_custom_processing_on_lazy_data(tid: MemberId, blockwise: bool) -> None:
    """Custom processing stays lazy and is applied per chunk or per whole sample."""
    import dask.array as da

    from bioimageio.core.proc_ops import (
        CustomProcessingBlockwise,
        CustomProcessingSamplewise,
    )

    seen_shapes: list[tuple[int, ...]] = []

    def threshold_op(threshold: float = 0.5):
        def run(array: NDArray[Any]) -> NDArray[Any]:
            if array.size > 1:  # ignore dask's dtype inference calls
                seen_shapes.append(array.shape)
            return (array > threshold).astype(np.uint8)

        return run

    np_data = np.linspace(0, 1, 24, dtype=np.float32).reshape(4, 6)
    chunks: Any = (2, 3)
    lazy = xr.DataArray(da.from_array(np_data, chunks=chunks), dims=("y", "x"))
    sample = Sample(members={tid: Tensor.from_xarray(lazy)}, stat={}, id=None)
    op_cls = CustomProcessingBlockwise if blockwise else CustomProcessingSamplewise
    op = op_cls(tid, tid, custom_factory=threshold_op, kwargs={})
    op(sample)

    out = sample.members[tid]
    assert isinstance(out.data.data, da.Array)
    assert not seen_shapes, "custom processing should not be computed eagerly"
    assert out.dtype == "uint8"

    np.testing.assert_array_equal(out.to_numpy(), (np_data > 0.5).astype(np.uint8))
    if blockwise:
        assert seen_shapes == [(2, 3)] * 4
    else:
        assert seen_shapes == [(4, 6)]


def _crop_x(a: NDArray[Any]) -> NDArray[Any]:
    return a[..., 1:-1]


def _drop_x(a: NDArray[Any]) -> NDArray[Any]:
    return a.sum(axis=-1)


def _add_channel(a: NDArray[Any]) -> NDArray[Any]:
    return np.concatenate([a, a], axis=0)


_SHAPE_CHANGING_OPS = {
    "crop_x": _crop_x,
    "drop_x": _drop_x,
    "add_channel": _add_channel,
}


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("blockwise", [True, False])
@pytest.mark.parametrize(
    "factory_name,match",
    [
        ("crop_x", r"'x': 8 -> 6\..*must not change the tensor shape"),
        ("drop_x", r"number of dimensions changed from 3 to 2"),
        ("add_channel", r"'channel': 2 -> 4\. Changing the number of channels"),
    ],
)
def test_custom_processing_rejects_shape_changes(
    tid: MemberId, lazy: bool, blockwise: bool, factory_name: str, match: str
) -> None:
    import dask.array as da

    from bioimageio.core.proc_ops import (
        CustomProcessingBlockwise,
        CustomProcessingSamplewise,
        CustomProcessingShapeError,
    )

    np_data = np.ones((2, 8, 8), dtype=np.float32)
    chunks: Any = -1
    data: Any = (
        cast_and_assert(da.Array, da.from_array(np_data, chunks=chunks))
        if lazy
        else np_data
    )
    sample = Sample(
        members={tid: Tensor(data, dims=("channel", "y", "x"))}, stat={}, id=None
    )
    op_cls = CustomProcessingBlockwise if blockwise else CustomProcessingSamplewise
    func = _SHAPE_CHANGING_OPS[factory_name]
    op = op_cls(tid, tid, custom_factory=lambda: func, kwargs={})
    with pytest.raises(CustomProcessingShapeError, match=match):
        op(sample)
        # lazy data: the shape check runs on computation
        _ = sample.members[tid].to_numpy()


def test_blockwise_custom_processing_uses_halo_on_lazy_data(tid: MemberId) -> None:
    """Overlapping blocks (by `halo`) reproduce whole-sample results of a local filter."""
    import dask.array as da

    from bioimageio.core.common import Halo, PadWidth
    from bioimageio.core.proc_ops import CustomProcessingBlockwise

    def smooth():
        def run(array: NDArray[Any]) -> NDArray[Any]:
            size: Any = (1, 5, 5)
            return cast_and_assert(
                np.ndarray,
                scipy.ndimage.uniform_filter(array, size=size, mode="nearest"),
            )

        return run

    rng = np.random.default_rng(0)
    np_data = rng.random((1, 20, 23)).astype(np.float32)
    expected = smooth()(np_data)
    dims = ("batch", "y", "x")
    padding = {AxisId("y"): PadWidth(2, 2), AxisId("x"): PadWidth(3, 3)}

    def run_op(halo: dict[AxisId, Halo]) -> Tensor:
        chunks: Any = (1, 6, 7)
        t = Tensor(
            cast_and_assert(da.Array, da.from_array(np_data, chunks=chunks)), dims=dims
        )
        t.padding = padding
        sample = Sample(members={tid: t}, stat={}, id=None)
        op = CustomProcessingBlockwise(
            tid, tid, custom_factory=smooth, kwargs={}, halo=halo
        )
        op(sample)
        out = sample.members[tid]
        assert isinstance(out.data.data, da.Array)
        return out

    out = run_op({AxisId("y"): Halo(2, 2), AxisId("x"): Halo(3, 3)})
    assert out.padding == padding
    np.testing.assert_allclose(out.to_numpy(), expected, rtol=1e-6)

    # sanity check: without halo the block boundaries are visible
    out_wo_halo = run_op({})
    assert not np.allclose(out_wo_halo.to_numpy(), expected, rtol=1e-6)


def test_get_proc_passes_output_halo_to_blockwise_custom_processing(
    tmp_path: Path,
) -> None:
    from bioimageio.core.common import Halo
    from bioimageio.core.proc_ops import CustomProcessingBlockwise, get_proc
    from bioimageio.spec.model import v0_5

    src = tmp_path / "my_custom_proc.py"
    _ = src.write_text("def identity():\n    return lambda a: a\n")
    descr = v0_5.CustomProcessingDescr(
        id="custom", blockwise=True, callable="identity", source=src
    )
    output_descr = v0_5.OutputTensorDescr.model_construct(
        id=v0_5.TensorId("out"),
        axes=[
            v0_5.BatchAxis(),
            v0_5.SpaceOutputAxisWithHalo.model_construct(id=v0_5.AxisId("y"), halo=4),
            v0_5.SpaceOutputAxis(id=v0_5.AxisId("x"), size=8),
        ],
    )
    op = get_proc(descr, output_descr)
    assert isinstance(op, CustomProcessingBlockwise)
    assert dict(op.halo) == {AxisId("y"): Halo(4, 4)}


def test_blockwise_custom_processing_with_unknown_axis_size(tid: MemberId) -> None:
    """Lazy data is split into overlapping blocks along known axes only."""
    import dask.array as da
    from dask.delayed import delayed  # pyright: ignore[reportUnknownVariableType]

    from bioimageio.core.common import Halo
    from bioimageio.core.proc_ops import CustomProcessingBlockwise

    seen_shapes: list[tuple[int, ...]] = []

    def smooth():
        def run(array: NDArray[Any]) -> NDArray[Any]:
            if array.size:  # ignore dtype inference calls
                seen_shapes.append(array.shape)
            size: Any = (1, 3, 5)
            return cast_and_assert(
                np.ndarray,
                scipy.ndimage.uniform_filter(array, size=size, mode="nearest"),
            )

        return run

    rng = np.random.default_rng(0)
    np_data = rng.random((1, 10, 30)).astype(np.float32)
    shape: Any = (1, np.nan, 30)
    lazy = cast_and_assert(
        da.Array,
        da.from_delayed(delayed(lambda: np_data)(), shape=shape, dtype=np_data.dtype),
    )
    chunks: Any = {2: 8}
    lazy = cast_and_assert(da.Array, lazy.rechunk(chunks))
    sample = Sample(
        members={tid: Tensor(lazy, dims=("batch", "y", "x"))}, stat={}, id=None
    )
    op = CustomProcessingBlockwise(
        tid,
        tid,
        custom_factory=smooth,
        kwargs={},
        halo={AxisId("y"): Halo(1, 1), AxisId("x"): Halo(2, 2)},
    )
    op(sample)
    out = sample.members[tid]
    assert np.isnan(out.tagged_shape[AxisId("y")])
    assert out.tagged_shape[AxisId("x")] == 30
    actual = out.to_numpy()
    # y is not split (and its halo is unused), x is split into chunks + halo
    assert seen_shapes == [(1, 10, 12)] * 4
    np.testing.assert_allclose(actual, smooth()(np_data), rtol=1e-6)
