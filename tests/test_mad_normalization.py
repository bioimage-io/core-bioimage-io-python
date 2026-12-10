"""`zero_mean_unit_variance` with `measure_of_spread: mad` (median absolute deviation)."""

from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pytest
from numpy.typing import NDArray

from bioimageio.core._utils.statistics import compute_mad
from bioimageio.core.axis import AxisId
from bioimageio.core.common import MemberId
from bioimageio.core.proc_ops import ZeroMeanUnitVariance
from bioimageio.core.proc_setup import setup_pre_and_postprocessing
from bioimageio.core.sample import Sample
from bioimageio.core.stat_calculators import (
    InMemoryDatasetMadCalculator,
    MeanMadCalculator,
    compute_sample_measures,
    get_measure_calculators,
)
from bioimageio.core.stat_measures import (
    DatasetMad,
    DatasetMean,
    DatasetStd,
    Measure,
    MeasureValue,
    SampleMad,
    SampleMean,
)
from bioimageio.core.tensor import Tensor
from bioimageio.spec.model import v0_5

TID = MemberId("input")
DIMS = ("batch", "channel", "y", "x")


def _np_mad(data: NDArray[Any], axis: tuple[int, ...] | None) -> NDArray[Any]:
    median = np.median(data, axis=axis, keepdims=True)
    return np.median(np.abs(data - median), axis=axis)


def _sample(data: NDArray[Any], stat: dict[Any, Any] | None = None) -> Sample:
    return Sample(members={TID: Tensor(data, dims=DIMS)}, stat=stat or {}, id=None)


@pytest.fixture
def data() -> NDArray[np.float64]:
    rng = np.random.default_rng(0)
    data = rng.normal(10.0, 2.0, size=(1, 2, 32, 48))
    data[0, 0, :3, :3] = 1e4  # outliers
    return data


@pytest.mark.parametrize("lazy", [False, True], ids=["numpy", "dask"])
@pytest.mark.parametrize(
    "axes", [None, (AxisId("y"), AxisId("x"))], ids=["all", "per_channel"]
)
def test_compute_mad(
    data: NDArray[np.float64], axes: tuple[AxisId, ...] | None, lazy: bool
):
    tensor = Tensor(data, dims=DIMS)
    if lazy:
        tensor = tensor.as_dask()

    actual = compute_mad(tensor, axes)
    expected = _np_mad(data, None if axes is None else (0, 2, 3))
    np.testing.assert_allclose(np.squeeze(actual.to_numpy()), np.squeeze(expected))


def test_sample_mad_measure(data: NDArray[np.float64]):
    axes = (AxisId("y"), AxisId("x"))
    measure = SampleMad(member_id=TID, axes=axes)
    sample_calcs, dataset_calcs = get_measure_calculators([measure])
    assert len(sample_calcs) == 1 and not dataset_calcs

    actual = compute_sample_measures([measure], _sample(data))[measure]
    assert isinstance(actual, Tensor)
    np.testing.assert_allclose(
        np.squeeze(actual.to_numpy()), _np_mad(data, (0, 2, 3)).squeeze()
    )


def test_dataset_mad_calculators(data: NDArray[np.float64]):
    axes = (AxisId("batch"), AxisId("y"), AxisId("x"))
    samples = [data, data * 3.0 + 1.0]  # in-memory calculators need equal shapes
    exact = _np_mad(
        np.concatenate([s.reshape(2, -1) for s in samples], axis=1), axis=(1,)
    )

    in_memory = InMemoryDatasetMadCalculator(TID, axes)
    estimate = MeanMadCalculator(TID, axes)
    for s in samples:
        in_memory.update(_sample(s))
        estimate.update(_sample(s))

    measure = DatasetMad(member_id=TID, axes=axes)
    actual = in_memory.finalize()[measure]
    assert isinstance(actual, Tensor)
    np.testing.assert_allclose(np.squeeze(actual.to_numpy()), exact)

    with pytest.warns(UserWarning, match="naively"):
        actual_estimate = estimate.finalize()[measure]

    assert isinstance(actual_estimate, Tensor)
    n = np.asarray([s[0].size for s in samples], dtype=np.float64)
    sample_mads = np.stack([_np_mad(s, (0, 2, 3)).squeeze() for s in samples])
    np.testing.assert_allclose(
        np.squeeze(actual_estimate.to_numpy()),
        (n[:, None] * sample_mads).sum(0) / n.sum(),
    )

    _, calcs = get_measure_calculators([measure], datast_fits_in_memory=True)
    assert [type(c) for c in calcs] == [InMemoryDatasetMadCalculator]
    _, calcs = get_measure_calculators([measure])
    assert [type(c) for c in calcs] == [MeanMadCalculator]


@pytest.mark.parametrize(
    ("axes", "Mad"),
    [
        ((AxisId("y"), AxisId("x")), SampleMad),
        ((AxisId("batch"), AxisId("y"), AxisId("x")), DatasetMad),
    ],
    ids=["sample", "dataset"],
)
def test_zero_mean_unit_variance_from_descr(
    axes: tuple[AxisId, ...], Mad: type[SampleMad | DatasetMad]
):
    descr = v0_5.ZeroMeanUnitVarianceDescr(
        kwargs=v0_5.ZeroMeanUnitVarianceKwargs(axes=axes, measure_of_spread="mad")
    )
    op = ZeroMeanUnitVariance.from_proc_descr(descr, TID)
    assert isinstance(op.std, Mad)
    assert op.uses_mad
    assert op.get_descr().kwargs.measure_of_spread == "mad"

    std_descr = v0_5.ZeroMeanUnitVarianceDescr(
        kwargs=v0_5.ZeroMeanUnitVarianceKwargs(axes=axes)
    )
    std_op = ZeroMeanUnitVariance.from_proc_descr(std_descr, TID)
    assert not std_op.uses_mad
    assert std_op.get_descr().kwargs.measure_of_spread == "std"


def test_zero_mean_unit_variance_mad_apply():
    mean = SampleMean(member_id=TID)
    mad = SampleMad(member_id=TID)
    op = ZeroMeanUnitVariance(input=TID, output=TID, mean=mean, std=mad)
    data = np.asarray([0.0, 2.0])
    sample = Sample(
        members={TID: Tensor(data, dims=("x",))}, stat={mean: 1.0, mad: 2.0}, id=None
    )
    op(sample)
    np.testing.assert_allclose(
        sample.members[TID].to_numpy(), (data - 1.0) / (1.4826 * 2.0 + op.eps)
    )


def _model(measure_of_spread: Literal["std", "mad"], axes: tuple[str, ...]):
    input_descr = v0_5.InputTensorDescr.model_construct(
        id=TID,
        preprocessing=[
            v0_5.ZeroMeanUnitVarianceDescr(
                kwargs=v0_5.ZeroMeanUnitVarianceKwargs(
                    axes=[v0_5.AxisId(a) for a in axes],
                    measure_of_spread=measure_of_spread,
                )
            )
        ],
    )
    return SimpleNamespace(inputs=[input_descr], outputs=[])


def test_mad_normalization_computed_on_the_fly(data: NDArray[np.float64]):
    model = _model("mad", ("y", "x"))
    pre, _ = setup_pre_and_postprocessing(
        model=model,  # pyright: ignore[reportArgumentType]
        dataset_for_initial_statistics=[],
    )
    sample = _sample(data)
    for proc in pre:
        proc(sample)

    axis = (0, 2, 3)
    expected = (data - data.mean(axis=axis, keepdims=True)) / (
        1.4826 * _np_mad(data, axis)[None, :, None, None] + 1e-6
    )
    np.testing.assert_allclose(sample.members[TID].to_numpy(), expected)
    # robust to the outliers in channel 0: the inliers keep a spread of about 1
    inliers = sample.members[TID].to_numpy()[0, 0, 3:]
    assert 0.9 < inliers.std() < 1.1


def test_mad_normalization_with_precomputed_sample_stats(data: NDArray[np.float64]):
    """e.g. statistics computed on a center region of the sample"""
    axes = (AxisId("y"), AxisId("x"))
    mean = SampleMean(member_id=TID, axes=axes)
    mad = SampleMad(member_id=TID, axes=axes)
    center = data[..., 8:24, 12:36]
    mean_value = Tensor(center.mean(axis=(0, 2, 3)), dims=("channel",))
    mad_value = Tensor(_np_mad(center, (0, 2, 3)), dims=("channel",))
    fixed: dict[Measure, MeasureValue] = {mean: mean_value, mad: mad_value}

    pre, _ = setup_pre_and_postprocessing(
        model=_model("mad", ("y", "x")),  # pyright: ignore[reportArgumentType]
        dataset_for_initial_statistics=[],
        fixed_dataset_stats=fixed,
    )
    sample = _sample(data, stat=dict(fixed))
    for proc in pre:
        proc(sample)

    expected = (data - center.mean(axis=(0, 2, 3))[None, :, None, None]) / (
        1.4826 * _np_mad(center, (0, 2, 3))[None, :, None, None] + 1e-6
    )
    np.testing.assert_allclose(sample.members[TID].to_numpy(), expected)


def test_mad_normalization_with_precomputed_dataset_stats(data: NDArray[np.float64]):
    axes = (AxisId("batch"), AxisId("y"), AxisId("x"))
    fixed: dict[Measure, MeasureValue] = {
        DatasetMean(member_id=TID, axes=axes): 3.0,
        DatasetMad(member_id=TID, axes=axes): 0.5,
    }
    pre, _ = setup_pre_and_postprocessing(
        model=_model("mad", ("batch", "y", "x")),  # pyright: ignore[reportArgumentType]
        dataset_for_initial_statistics=[],
        fixed_dataset_stats=fixed,
    )
    sample = _sample(data)
    for proc in pre:
        proc(sample)

    np.testing.assert_allclose(
        sample.members[TID].to_numpy(), (data - 3.0) / (1.4826 * 0.5 + 1e-6)
    )


def test_std_normalization_unchanged():
    op = ZeroMeanUnitVariance.from_proc_descr(v0_5.ZeroMeanUnitVarianceDescr(), TID)
    assert isinstance(op.std, DatasetStd)
    assert not op.uses_mad
