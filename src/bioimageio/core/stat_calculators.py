from __future__ import annotations

import warnings
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from copy import copy
from functools import partial
from itertools import product
from typing import (
    Any,
    cast,
)

import dask.array as da
import numpy as np
import xarray as xr
from dask.delayed import Delayed, delayed  # pyright: ignore[reportUnknownVariableType]
from numpy.typing import NDArray
from typing_extensions import assert_never

from bioimageio.spec.model.v0_5 import BATCH_AXIS_ID

from ._op_base import Operator, get_relevant_preceding_ops
from ._utils.statistics import compute_mad, compute_quantiles
from .axis import AxisId
from .common import MemberId, QuantileMethod
from .sample import Sample
from .stat_measures import (
    AppliedOps,
    DatasetMad,
    DatasetMean,
    DatasetMeasure,
    DatasetMeasureBase,
    DatasetQuantile,
    DatasetStd,
    DatasetVar,
    Measure,
    MeasureValue,
    SampleMad,
    SampleMean,
    SampleMeasure,
    SampleMeasureBase,
    SampleQuantile,
    SampleStd,
    SampleVar,
)
from .tensor import Tensor

try:
    import crick  # pyright: ignore[reportMissingTypeStubs]

except Exception:
    crick = None

    class TDigest:
        def update(self, obj: Any):
            pass

        def quantile(self, q: Any) -> Any:
            pass

else:
    TDigest = crick.TDigest  # type: ignore


def _dataset_preceding_ops(
    member_id: MemberId,
    sample: Sample,
    previous: tuple[Operator, ...] | None,
) -> tuple[Operator, ...]:
    _ = sample.members[member_id]
    preceding_ops = get_relevant_preceding_ops(member_id, sample.applied_ops)
    if previous is not None and preceding_ops != previous:
        raise ValueError(
            f"Dataset samples have different applied_ops for member {member_id}"
        )
    return preceding_ops


class MeanCalculator:
    """Build lazy sample and dataset means."""

    def __init__(self, member_id: MemberId, axes: Sequence[AxisId] | None):
        super().__init__()
        self._n: int = 0
        self._mean: Tensor | None = None
        self._axes = None if axes is None else tuple(axes)
        self._member_id = member_id
        self._preceding_ops: tuple[Operator, ...] | None = None

    def compute(self, sample: Sample) -> dict[SampleMean, MeasureValue]:
        return {
            SampleMean(
                member_id=self._member_id,
                axes=self._axes,
                preceding_ops=get_relevant_preceding_ops(
                    self._member_id, sample.applied_ops
                ),
            ): self._compute_impl(sample)
        }

    def _compute_impl(self, sample: Sample) -> Tensor:
        tensor = (
            sample.members[self._member_id]
            .crop_padding(self._axes)
            .as_dask()
            .astype("float64", copy=False)
        )
        return tensor.mean(dim=self._axes)

    def update(self, sample: Sample) -> None:
        _ = self._update(sample)

    def compute_and_update(self, sample: Sample) -> dict[SampleMean, MeasureValue]:
        mean = self._update(sample)
        assert self._preceding_ops is not None
        return {
            SampleMean(
                member_id=self._member_id,
                axes=self._axes,
                preceding_ops=self._preceding_ops,
            ): mean
        }

    def _update(self, sample: Sample) -> Tensor:
        preceding_ops = _dataset_preceding_ops(
            self._member_id, sample, self._preceding_ops
        )
        mean = self._compute_impl(sample)
        self._update_impl(
            sample.members[self._member_id].crop_padding(self._axes), mean
        )
        self._preceding_ops = preceding_ops
        return mean

    def _update_impl(self, tensor: Tensor, tensor_mean: Tensor):
        assert tensor_mean.dtype == "float64"
        # reduced voxel count
        n_b = int(tensor.size / tensor_mean.size)

        if self._mean is None:
            assert self._n == 0
            self._n = n_b
            self._mean = tensor_mean
        else:
            assert self._n != 0
            n_a = self._n
            mean_old = self._mean
            self._n = n_a + n_b
            self._mean = (n_a * mean_old + n_b * tensor_mean) / self._n
            assert self._mean.dtype == "float64"

    def finalize(self) -> dict[DatasetMean, MeasureValue]:
        if self._mean is None:
            return {}
        else:
            assert self._preceding_ops is not None
            return {
                DatasetMean(
                    member_id=self._member_id,
                    axes=self._axes,
                    preceding_ops=self._preceding_ops,
                ): self._mean
            }


class MeanVarStdCalculator:
    """to calculate sample and dataset mean, variance or standard deviation"""

    def __init__(self, member_id: MemberId, axes: Sequence[AxisId] | None):
        super().__init__()
        self._axes = None if axes is None else tuple(map(AxisId, axes))
        self._member_id = member_id
        self._preceding_ops: tuple[Operator, ...] | None = None
        self._n: int = 0
        self._mean: Tensor | None = None
        self._m2: Tensor | None = None

    def compute(
        self, sample: Sample
    ) -> dict[SampleMean | SampleVar | SampleStd, MeasureValue]:
        tensor = sample.members[self._member_id].crop_padding(self._axes).as_dask()
        mean = tensor.mean(dim=self._axes)
        c = (tensor - mean).data
        if self._axes is None:
            n = tensor.size
        else:
            n = int(np.prod([tensor.sizes[d] for d in self._axes]))

        if xr.__version__.startswith("2023"):
            var = xr.dot(c, c, dims=self._axes) / n
        else:
            var = xr.dot(c, c, dim=self._axes) / n

        assert isinstance(var, xr.DataArray)
        std = np.sqrt(var)
        assert isinstance(std, xr.DataArray)
        preceding_ops = get_relevant_preceding_ops(self._member_id, sample.applied_ops)
        return {
            SampleMean(
                axes=self._axes,
                member_id=self._member_id,
                preceding_ops=preceding_ops,
            ): mean,
            SampleVar(
                axes=self._axes,
                member_id=self._member_id,
                preceding_ops=preceding_ops,
            ): Tensor.from_xarray(var),
            SampleStd(
                axes=self._axes,
                member_id=self._member_id,
                preceding_ops=preceding_ops,
            ): Tensor.from_xarray(std),
        }

    def update(self, sample: Sample):
        if self._axes is not None and BATCH_AXIS_ID not in self._axes:
            return

        preceding_ops = _dataset_preceding_ops(
            self._member_id, sample, self._preceding_ops
        )
        tensor = (
            sample.members[self._member_id]
            .crop_padding(self._axes)
            .as_dask()
            .astype("float64", copy=False)
        )
        mean_b = tensor.mean(dim=self._axes)
        assert mean_b.dtype == "float64"
        # reduced voxel count
        n_b = int(tensor.size / mean_b.size)
        m2_b = ((tensor - mean_b) ** 2).sum(dim=self._axes)
        assert m2_b.dtype == "float64"
        if self._mean is None:
            assert self._m2 is None
            self._n = n_b
            self._mean = mean_b
            self._m2 = m2_b
        else:
            assert self._m2 is not None
            n_a = self._n
            mean_a = self._mean
            m2_a = self._m2
            self._n = n = n_a + n_b
            self._mean = (n_a * mean_a + n_b * mean_b) / n
            assert self._mean.dtype == "float64"
            d = mean_b - mean_a
            self._m2 = m2_a + m2_b + d**2 * n_a * n_b / n
            assert self._m2.dtype == "float64"

        self._preceding_ops = preceding_ops

    def finalize(
        self,
    ) -> dict[DatasetMean | DatasetVar | DatasetStd, MeasureValue]:
        if (
            self._axes is not None
            and BATCH_AXIS_ID not in self._axes
            or self._mean is None
        ):
            return {}
        else:
            assert self._m2 is not None
            assert self._preceding_ops is not None
            var = self._m2 / self._n
            sqrt = var**0.5
            if isinstance(sqrt, (int, float)):
                # var and mean are scalar tensors, let's keep it consistent
                sqrt = Tensor.from_xarray(xr.DataArray(sqrt))

            assert isinstance(sqrt, Tensor), type(sqrt)
            return {
                DatasetMean(
                    member_id=self._member_id,
                    axes=self._axes,
                    preceding_ops=self._preceding_ops,
                ): self._mean,
                DatasetVar(
                    member_id=self._member_id,
                    axes=self._axes,
                    preceding_ops=self._preceding_ops,
                ): var,
                DatasetStd(
                    member_id=self._member_id,
                    axes=self._axes,
                    preceding_ops=self._preceding_ops,
                ): sqrt,
            }


class SampleQuantilesCalculator:
    """to calculate sample quantiles"""

    def __init__(
        self,
        member_id: MemberId,
        axes: Sequence[AxisId] | None,
        qs: Collection[float],
        method: QuantileMethod = "linear",
    ):
        super().__init__()
        assert all(0.0 <= q <= 1.0 for q in qs)
        self._qs = sorted(set(qs))
        self._axes = None if axes is None else tuple(axes)
        self._member_id = member_id
        self._method: QuantileMethod = method

    def compute(self, sample: Sample) -> dict[SampleQuantile, MeasureValue]:
        ps = compute_quantiles(
            sample.members[self._member_id].crop_padding(self._axes),
            self._qs,
            self._axes,
            self._method,
        )
        return {
            SampleQuantile(
                q=q,
                axes=self._axes,
                member_id=self._member_id,
                method=self._method,
                preceding_ops=get_relevant_preceding_ops(
                    self._member_id, sample.applied_ops
                ),
            ): p
            for q, p in zip(self._qs, ps)
        }


def _concatenate_samples(samples: Sequence[Tensor]) -> Tensor:
    """Concatenate sample tensors along the batch axis (stacked if they have none)."""
    dims = samples[0].dims
    if BATCH_AXIS_ID in dims:
        combine = cast(
            Callable[[Any], da.Array],
            partial(da.concatenate, axis=dims.index(BATCH_AXIS_ID)),
        )
    else:
        dims = (BATCH_AXIS_ID, *dims)
        combine = cast(Callable[[Any], da.Array], da.stack)

    return Tensor(combine(s.data.data for s in samples), dims=dims)


def _with_batch_axis(axes: tuple[AxisId, ...] | None) -> tuple[AxisId, ...] | None:
    if axes is not None and BATCH_AXIS_ID not in axes:
        return (BATCH_AXIS_ID, *axes)
    else:
        return axes


class InMemoryDatasetQuantilesCalculator:
    """to calculate dataset quantiles in memory for datasets that fit in memory."""

    def __init__(
        self,
        member_id: MemberId,
        axes: Sequence[AxisId] | None,
        qs: Collection[float],
    ):
        super().__init__()
        assert all(0.0 <= q <= 1.0 for q in qs)
        self._qs = sorted(set(qs))
        self._axes = None if axes is None else tuple(axes)
        self._member_id = member_id
        self._preceding_ops: tuple[Operator, ...] | None = None
        self._samples: list[Tensor] = []

    def update(self, sample: Sample):
        preceding_ops = _dataset_preceding_ops(
            self._member_id, sample, self._preceding_ops
        )
        # samples are concatenated along the batch axis, which is always reduced
        axes = None if self._axes is None else {BATCH_AXIS_ID, *self._axes}
        self._samples.append(
            sample.members[self._member_id].crop_padding(axes).as_dask()
        )
        self._preceding_ops = preceding_ops

    def finalize(self) -> dict[DatasetQuantile, MeasureValue]:
        if not self._samples:
            return {}

        assert self._preceding_ops is not None
        dataset = _concatenate_samples(self._samples)
        ps = compute_quantiles(
            dataset, self._qs, _with_batch_axis(self._axes), "linear"
        )
        return {
            DatasetQuantile(
                q=q,
                axes=self._axes,
                member_id=self._member_id,
                preceding_ops=self._preceding_ops,
            ): p
            for q, p in zip(self._qs, ps)
        }


class MeanQuantilesCalculator:
    """to calculate dataset quantiles heuristically by averaging across samples

    Note:
        The returned dataset quantiles are an estiamte and **not mathematically correct**
    """

    def __init__(
        self,
        member_id: MemberId,
        axes: Sequence[AxisId] | None,
        qs: Collection[float],
    ):
        super().__init__()
        assert all(0.0 <= q <= 1.0 for q in qs)
        self._qs = sorted(set(qs))
        self._axes = None if axes is None else tuple(axes)
        self._member_id = member_id
        self._preceding_ops: tuple[Operator, ...] | None = None
        self._n: int = 0
        self._estimates: Tensor | None = None

    def update(self, sample: Sample):
        preceding_ops = _dataset_preceding_ops(
            self._member_id, sample, self._preceding_ops
        )
        tensor = sample.members[self._member_id].crop_padding(self._axes)
        sample_estimates = compute_quantiles(
            tensor, self._qs, self._axes, "linear"
        ).astype("float64", copy=False)

        # reduced voxel count
        n = int(tensor.size / np.prod(sample_estimates.shape_tuple[1:]))

        if self._estimates is None:
            assert self._n == 0
            self._estimates = sample_estimates
        else:
            self._estimates = (self._n * self._estimates + n * sample_estimates) / (
                self._n + n
            )
            assert self._estimates.dtype == "float64"

        self._n += n
        self._preceding_ops = preceding_ops

    def finalize(self) -> dict[DatasetQuantile, MeasureValue]:
        if self._estimates is None:
            return {}
        else:
            assert self._preceding_ops is not None
            warnings.warn(
                "Computed dataset percentiles naively by averaging percentiles of samples."
            )
            return {
                DatasetQuantile(
                    q=q,
                    axes=self._axes,
                    member_id=self._member_id,
                    preceding_ops=self._preceding_ops,
                ): e
                for q, e in zip(self._qs, self._estimates)
            }


class InMemoryDatasetMadCalculator:
    """to calculate the dataset median absolute deviation in memory"""

    def __init__(self, member_id: MemberId, axes: Sequence[AxisId] | None):
        super().__init__()
        self._axes = None if axes is None else tuple(axes)
        self._member_id = member_id
        self._preceding_ops: tuple[Operator, ...] | None = None
        self._samples: list[Tensor] = []

    def update(self, sample: Sample):
        preceding_ops = _dataset_preceding_ops(
            self._member_id, sample, self._preceding_ops
        )
        axes = None if self._axes is None else {BATCH_AXIS_ID, *self._axes}
        self._samples.append(
            sample.members[self._member_id].crop_padding(axes).as_dask()
        )
        self._preceding_ops = preceding_ops

    def finalize(self) -> dict[DatasetMad, MeasureValue]:
        if not self._samples:
            return {}

        assert self._preceding_ops is not None
        dataset = _concatenate_samples(self._samples)
        return {
            DatasetMad(
                axes=self._axes,
                member_id=self._member_id,
                preceding_ops=self._preceding_ops,
            ): compute_mad(dataset, _with_batch_axis(self._axes))
        }


class MeanMadCalculator:
    """to estimate the dataset median absolute deviation by averaging across samples

    Note:
        The returned dataset MAD is an estimate and **not mathematically correct**
    """

    def __init__(self, member_id: MemberId, axes: Sequence[AxisId] | None):
        super().__init__()
        self._axes = None if axes is None else tuple(axes)
        self._member_id = member_id
        self._preceding_ops: tuple[Operator, ...] | None = None
        self._n: int = 0
        self._estimate: Tensor | None = None

    def update(self, sample: Sample):
        preceding_ops = _dataset_preceding_ops(
            self._member_id, sample, self._preceding_ops
        )
        tensor = sample.members[self._member_id].crop_padding(self._axes)
        sample_estimate = compute_mad(tensor, self._axes).astype("float64", copy=False)

        # reduced voxel count
        n = int(tensor.size / max(1, sample_estimate.size))

        if self._estimate is None:
            assert self._n == 0
            self._estimate = sample_estimate
        else:
            self._estimate = (self._n * self._estimate + n * sample_estimate) / (
                self._n + n
            )

        self._n += n
        self._preceding_ops = preceding_ops

    def finalize(self) -> dict[DatasetMad, MeasureValue]:
        if self._estimate is None:
            return {}

        assert self._preceding_ops is not None
        warnings.warn(
            "Computed dataset MAD naively by averaging the MADs of samples."
            + " Set `dataset_fits_in_memory=True` for the exact value."
        )
        return {
            DatasetMad(
                axes=self._axes,
                member_id=self._member_id,
                preceding_ops=self._preceding_ops,
            ): self._estimate
        }


def _update_crick_digests(
    previous: list[TDigest] | None,
    data: NDArray[Any],
    remaining_shape: tuple[int, ...],
) -> list[TDigest]:
    assert crick is not None
    # A new state keeps earlier results stable across updates and repeated computes.
    digests = (
        [copy(d) for d in previous]
        if previous is not None
        else [TDigest() for _ in range(int(np.prod(remaining_shape)))]
    )
    for digest, idx in zip(digests, product(*map(range, remaining_shape))):
        digest.update(data[idx])
    return digests


def _get_crick_quantiles(
    digests: list[TDigest], qs: tuple[float, ...], remaining_shape: tuple[int, ...]
) -> NDArray[Any]:
    return np.asarray([[d.quantile(q) for d in digests] for q in qs]).reshape(
        (len(qs), *remaining_shape)
    )


class CrickQuantilesCalculator:
    """to calculate dataset quantiles with the experimental [crick libray](https://github.com/dask/crick)"""

    def __init__(
        self,
        member_id: MemberId,
        axes: Sequence[AxisId] | None,
        qs: Collection[float],
    ):
        warnings.warn("Computing dataset quantiles with experimental 'crick' library.")
        super().__init__()
        assert all(0.0 <= q <= 1.0 for q in qs)
        assert axes is None or "_quantiles" not in axes
        self._qs = sorted(set(qs))
        self._axes = None if axes is None else tuple(axes)
        self._member_id = member_id
        self._preceding_ops: tuple[Operator, ...] | None = None
        self._digest: Delayed | None = None
        self._dims: tuple[AxisId, ...] | None = None
        self._shape: tuple[int, ...] | None = None

    def update(self, part: Sample):
        preceding_ops = _dataset_preceding_ops(
            self._member_id, part, self._preceding_ops
        )
        tensor = part.members[self._member_id].crop_padding(self._axes).as_dask()
        assert "_quantiles" not in tensor.dims
        dims = tuple(
            d for d in tensor.dims if self._axes is not None and d not in self._axes
        )
        if self._dims is not None and set(dims) == set(self._dims):
            dims = self._dims
        shape = tuple(tensor.sizes[d] for d in dims)
        if self._dims is not None and (dims != self._dims or shape != self._shape):
            raise ValueError("Dataset quantiles require matching unreduced dimensions.")

        self._dims = dims
        self._shape = shape
        array = tensor.transpose((*dims, *(d for d in tensor.dims if d not in dims)))
        data = array.data.data
        assert isinstance(data, da.Array)
        # Preserve upstream keys so statistics and preprocessing share input reads.
        rechunked = cast(da.Array, data.rechunk(data.shape))  # pyright: ignore[reportArgumentType]
        deferred_data = cast(
            Delayed,
            rechunked.to_delayed(optimize_graph=False).item(),  # pyright: ignore[reportAttributeAccessIssue]
        )
        # shortcut: materializes one sample per task; use chunked digests for larger inputs.
        self._digest = delayed(_update_crick_digests, pure=True)(
            self._digest, deferred_data, shape
        )
        self._preceding_ops = preceding_ops

    def finalize(self) -> dict[DatasetQuantile, MeasureValue]:
        if self._digest is None:
            return {}
        else:
            assert self._dims is not None
            assert self._shape is not None
            assert self._preceding_ops is not None

            vs = cast(
                da.Array,
                da.from_delayed(
                    delayed(_get_crick_quantiles, pure=True)(
                        self._digest, tuple(self._qs), self._shape
                    ),
                    shape=(len(self._qs), *self._shape),
                    dtype="float64",
                ),
            )
            return {
                DatasetQuantile(
                    q=q,
                    axes=self._axes,
                    member_id=self._member_id,
                    preceding_ops=self._preceding_ops,
                ): Tensor(cast(da.Array, vs[i]), dims=self._dims)
                for i, q in enumerate(self._qs)
            }


if crick is None:
    DatasetQuantilesCalculator: type[
        MeanQuantilesCalculator | CrickQuantilesCalculator
    ] = MeanQuantilesCalculator
else:
    DatasetQuantilesCalculator = CrickQuantilesCalculator


class NaiveSampleMeasureCalculator:
    """wrapper for measures to match interface of other sample measure calculators"""

    def __init__(self, member_id: MemberId, measure: SampleMeasure):
        super().__init__()
        self.tensor_name = member_id
        self.measure = measure

    def compute(self, sample: Sample) -> dict[SampleMeasure, MeasureValue]:
        measure = self.measure.model_copy(
            update={
                "preceding_ops": get_relevant_preceding_ops(
                    self.measure.member_id, sample.applied_ops
                )
            }
        )
        return {measure: measure.compute(sample.as_dask())}


SampleMeasureCalculator = (
    MeanCalculator
    | MeanVarStdCalculator
    | SampleQuantilesCalculator
    | NaiveSampleMeasureCalculator
)
DatasetMeasureCalculator = (
    MeanCalculator
    | MeanVarStdCalculator
    | DatasetQuantilesCalculator
    | InMemoryDatasetQuantilesCalculator
    | InMemoryDatasetMadCalculator
    | MeanMadCalculator
)


def _compute_measures_with_preprocessing(
    measures: Iterable[Measure],
    dataset: Sequence[Sample],
    initial_dataset_measures: Mapping[DatasetMeasure, MeasureValue] | None = None,
    *,
    dataset_fits_in_memory: bool = False,
) -> dict[Measure, MeasureValue]:
    """Compute measures on the outputs of their preceding processing steps."""
    requested = tuple(measures)
    if not requested:
        return {}
    elif not dataset:
        raise ValueError("empty dataset")

    dataset_measures = dict(initial_dataset_measures or {})
    sample_measures: list[dict[SampleMeasure, MeasureValue]] = [{} for _ in dataset]
    processed_samples: dict[tuple[int, AppliedOps], Sample] = {}
    active: set[tuple[int | None, Measure]] = set()

    def apply_preceding_ops(measure: Measure, sample_index: int) -> Sample:
        cache_key = (sample_index, measure.preceding_ops)
        cached = processed_samples.get(cache_key)
        if cached is not None:
            return cached

        sample = dataset[sample_index].copy(deep=False)
        sample.stat = dict(sample.stat)
        already_applied = get_relevant_preceding_ops(
            measure.member_id, sample.applied_ops
        )
        if measure.preceding_ops[: len(already_applied)] != already_applied:
            raise ValueError(
                f"Sample applied_ops do not match the requested measure: {measure}"
            )
        for proc in measure.preceding_ops[len(already_applied) :]:
            for required in proc.get_required_measures():
                if required in sample.stat:
                    continue
                if isinstance(required, DatasetMeasureBase):
                    sample.stat[required] = get_dataset_value(required)
                else:
                    sample.stat[required] = get_sample_value(required, sample_index)

            proc(sample)

        processed_samples[cache_key] = sample
        return sample

    def get_dataset_value(measure: DatasetMeasure) -> MeasureValue:
        cached = dataset_measures.get(measure)
        if cached is not None:
            return cached

        active_key = (None, measure)
        if active_key in active:
            raise ValueError(f"Cyclic processing dependency for {measure}")

        active.add(active_key)
        try:
            transformed = [apply_preceding_ops(measure, i) for i in range(len(dataset))]
            sample_calculators, dataset_calculators = get_measure_calculators(
                [measure], datast_fits_in_memory=dataset_fits_in_memory
            )
            assert not sample_calculators
            for sample in transformed:
                for calculator in dataset_calculators:
                    calculator.update(sample)

            values: dict[DatasetMeasure, MeasureValue] = {}
            for calculator in dataset_calculators:
                values.update(calculator.finalize().items())

            value = values[measure]
            dataset_measures[measure] = value
            return value
        finally:
            active.remove(active_key)

    def get_sample_value(measure: SampleMeasure, sample_index: int) -> MeasureValue:
        cached = sample_measures[sample_index].get(measure)
        if cached is not None:
            return cached

        active_key = (sample_index, measure)
        if active_key in active:
            raise ValueError(f"Cyclic processing dependency for {measure}")

        active.add(active_key)
        try:
            transformed = apply_preceding_ops(measure, sample_index)
            sample_calculators, dataset_calculators = get_measure_calculators([measure])
            assert not dataset_calculators
            values: dict[SampleMeasure, MeasureValue] = {}
            for calculator in sample_calculators:
                values.update(calculator.compute(transformed).items())
            value = values[measure]
            sample_measures[sample_index][measure] = value
            return value
        finally:
            active.remove(active_key)

    ret: dict[Measure, MeasureValue] = {}
    for measure in requested:
        if isinstance(measure, DatasetMeasureBase):
            ret[measure] = get_dataset_value(measure)
        else:
            ret[measure] = get_sample_value(measure, len(dataset) - 1)

    return ret


def _check_sample_applied_ops(measures: Iterable[Measure], sample: Sample) -> None:
    mismatched = [
        measure
        for measure in measures
        if measure.preceding_ops
        != get_relevant_preceding_ops(measure.member_id, sample.applied_ops)
    ]
    if mismatched:
        raise ValueError(
            "Requested measures do not match the sample's applied_ops: "
            + f"{mismatched}"
        )


class StatsCalculator:
    """Build lazy statistics from samples that have already been processed.

    Measures retain their full preprocessing provenance.
    The calculator does not execute preprocessing. Each measure's operations must
    match the relevant operations recorded on each sample.
    """

    def __init__(
        self,
        measures: Collection[Measure],
        initial_dataset_measures: Mapping[DatasetMeasure, MeasureValue] | None = None,
        *,
        dataset_fits_in_memory: bool = False,
    ):
        """Create a calculator for measures on already-processed samples."""
        super().__init__()
        self._measures = tuple(measures)
        self._dataset_fits_in_memory = dataset_fits_in_memory
        self._sample_measures = {
            measure
            for measure in self._measures
            if isinstance(measure, SampleMeasureBase)
        }
        self._dataset_measures = {
            measure
            for measure in self._measures
            if isinstance(measure, DatasetMeasureBase)
        }
        self._sample_calculators, self._dataset_calculators = get_measure_calculators(
            self._measures, datast_fits_in_memory=dataset_fits_in_memory
        )
        self.sample_count = 0
        self._current_dataset_measures = dict(initial_dataset_measures or {})

    @property
    def measures(self) -> tuple[Measure, ...]:
        """Measures configured for this calculator."""
        return self._measures

    @property
    def dataset_fits_in_memory(self) -> bool:
        """Whether dataset quantiles use the in-memory algorithm."""
        return self._dataset_fits_in_memory

    @property
    def has_dataset_measures(self):
        return bool(self._current_dataset_measures) and all(
            measure in self._current_dataset_measures
            for measure in self._dataset_measures
        )

    def update(
        self,
        sample: Sample | Iterable[Sample],
    ) -> None:
        """Update with samples that have already been processed."""
        _ = self._update(sample)

    def finalize(self) -> dict[DatasetMeasure, MeasureValue]:
        """Return lazy aggregated statistics for the samples registered so far."""
        if not self._dataset_measures.issubset(self._current_dataset_measures):
            for calc in self._dataset_calculators:
                for computed_measure, value in calc.finalize().items():
                    if computed_measure in self._dataset_measures:
                        _ = self._current_dataset_measures.setdefault(
                            computed_measure, value
                        )

        return dict(self._current_dataset_measures)

    def update_and_get_all(
        self,
        sample: Sample | Iterable[Sample],
    ) -> dict[Measure, MeasureValue]:
        """Returns sample as well as updated dataset statistics"""
        last_sample = self._update(sample)
        if last_sample is None:
            raise ValueError("`sample` was not a `Sample`, nor did it yield any.")

        return {**self._compute(last_sample), **self.finalize()}

    def skip_update_and_get_all(self, sample: Sample) -> dict[Measure, MeasureValue]:
        """Returns sample as well as previously computed dataset statistics"""
        _check_sample_applied_ops(self._measures, sample)
        return {**self._compute(sample), **self.finalize()}

    def _compute(self, sample: Sample) -> dict[SampleMeasure, MeasureValue]:
        ret: dict[SampleMeasure, MeasureValue] = {}
        for calc in self._sample_calculators:
            for measure, value in calc.compute(sample).items():
                if measure in self._sample_measures:
                    ret[measure] = value
        return ret

    def _update(self, sample: Sample | Iterable[Sample]) -> Sample | None:
        samples = [sample] if isinstance(sample, Sample) else sample
        last_sample = None
        for el in samples:
            _check_sample_applied_ops(self._measures, el)
            if last_sample is None:
                self.sample_count += 1
            last_sample = el
            for measure in self._dataset_measures:
                _ = self._current_dataset_measures.pop(measure, None)
            for calc in self._dataset_calculators:
                calc.update(el)
        return last_sample


def get_measure_calculators(
    required_measures: Iterable[Measure], *, datast_fits_in_memory: bool = False
) -> tuple[list[SampleMeasureCalculator], list[DatasetMeasureCalculator]]:
    """Create calculators that derive provenance from their input samples."""

    sample_calculators: list[SampleMeasureCalculator] = []
    dataset_calculators: list[DatasetMeasureCalculator] = []

    # split required measures into groups
    required_sample_means: set[tuple[MemberId, tuple[AxisId, ...] | None]] = set()
    required_dataset_means: set[tuple[MemberId, tuple[AxisId, ...] | None]] = set()
    required_sample_mean_var_std: set[tuple[MemberId, tuple[AxisId, ...] | None]] = (
        set()
    )
    required_dataset_mean_var_std: set[tuple[MemberId, tuple[AxisId, ...] | None]] = (
        set()
    )
    required_sample_quantiles: dict[
        tuple[MemberId, tuple[AxisId, ...] | None, QuantileMethod],
        set[float],
    ] = {}
    required_dataset_quantiles: dict[
        tuple[MemberId, tuple[AxisId, ...] | None], set[float]
    ] = {}
    required_sample_mads: set[SampleMad] = set()
    required_dataset_mads: set[tuple[MemberId, tuple[AxisId, ...] | None]] = set()

    for rm in required_measures:
        if isinstance(rm, SampleMean):
            required_sample_means.add((rm.member_id, rm.axes))
        elif isinstance(rm, DatasetMean):
            required_dataset_means.add((rm.member_id, rm.axes))
        elif isinstance(rm, (SampleVar, SampleStd)):
            required_sample_mean_var_std.add((rm.member_id, rm.axes))
        elif isinstance(rm, (DatasetVar, DatasetStd)):
            required_dataset_mean_var_std.add((rm.member_id, rm.axes))
        elif isinstance(rm, SampleQuantile):
            required_sample_quantiles.setdefault(
                (rm.member_id, rm.axes, rm.method), set()
            ).add(rm.q)
        elif isinstance(rm, DatasetQuantile):
            required_dataset_quantiles.setdefault((rm.member_id, rm.axes), set()).add(
                rm.q
            )
        elif isinstance(rm, SampleMad):
            required_sample_mads.add(rm)
        elif isinstance(rm, DatasetMad):
            required_dataset_mads.add((rm.member_id, rm.axes))
        else:
            assert_never(rm)

    for tid, axes in required_sample_means:
        if (tid, axes) in required_sample_mean_var_std:
            # computed togehter with var and std
            continue

        sample_calculators.append(MeanCalculator(member_id=tid, axes=axes))

    for tid, axes in required_sample_mean_var_std:
        sample_calculators.append(MeanVarStdCalculator(member_id=tid, axes=axes))

    for tid, axes in required_dataset_means:
        if (tid, axes) in required_dataset_mean_var_std:
            # computed togehter with var and std
            continue

        dataset_calculators.append(MeanCalculator(member_id=tid, axes=axes))

    for tid, axes in required_dataset_mean_var_std:
        dataset_calculators.append(MeanVarStdCalculator(member_id=tid, axes=axes))

    for (tid, axes, m), qs in required_sample_quantiles.items():
        sample_calculators.append(
            SampleQuantilesCalculator(member_id=tid, axes=axes, qs=qs, method=m)
        )

    DQCalc = (
        InMemoryDatasetQuantilesCalculator
        if datast_fits_in_memory
        else DatasetQuantilesCalculator
    )
    for (tid, axes), qs in required_dataset_quantiles.items():
        dataset_calculators.append(DQCalc(member_id=tid, axes=axes, qs=qs))

    for rm in required_sample_mads:
        sample_calculators.append(
            NaiveSampleMeasureCalculator(member_id=rm.member_id, measure=rm)
        )

    DMCalc = (
        InMemoryDatasetMadCalculator if datast_fits_in_memory else MeanMadCalculator
    )
    for tid, axes in required_dataset_mads:
        dataset_calculators.append(DMCalc(member_id=tid, axes=axes))

    return sample_calculators, dataset_calculators


def compute_dataset_measures(
    measures: Iterable[DatasetMeasure],
    dataset: Iterable[Sample],
    *,
    dataset_fits_in_memory: bool = False,
    initial_dataset_measures: Mapping[DatasetMeasure, MeasureValue] | None = None,
) -> dict[DatasetMeasure, MeasureValue]:
    """Build lazy dataset measures, including any preprocessing dependencies.

    ``initial_dataset_measures`` supplies known statistics used by preprocessing.
    """
    measures = tuple(measures)
    if any(m.preceding_ops for m in measures):
        return cast(
            dict[DatasetMeasure, MeasureValue],
            _compute_measures_with_preprocessing(
                measures,
                list(dataset),
                initial_dataset_measures,
                dataset_fits_in_memory=dataset_fits_in_memory,
            ),
        )

    sample_calculators, calculators = get_measure_calculators(
        measures, datast_fits_in_memory=dataset_fits_in_memory
    )
    assert not sample_calculators

    ret: dict[DatasetMeasure, MeasureValue] = {}

    for sample in dataset:
        _check_sample_applied_ops(measures, sample)
        for calc in calculators:
            calc.update(sample)

    for calc in calculators:
        ret.update(calc.finalize().items())

    return ret


def compute_sample_measures(
    measures: Iterable[SampleMeasure], sample: Sample
) -> dict[SampleMeasure, MeasureValue]:
    """Build lazy sample measures; convert the returned tensors to NumPy to evaluate."""
    measures = tuple(measures)
    if any(m.preceding_ops for m in measures):
        return cast(
            dict[SampleMeasure, MeasureValue],
            _compute_measures_with_preprocessing(measures, [sample]),
        )

    _check_sample_applied_ops(measures, sample)
    calculators, dataset_calculators = get_measure_calculators(measures)
    assert not dataset_calculators
    ret: dict[SampleMeasure, MeasureValue] = {}

    for calc in calculators:
        ret.update(calc.compute(sample).items())

    return ret


def compute_measures(
    measures: Iterable[Measure], dataset: Iterable[Sample]
) -> dict[Measure, MeasureValue]:
    """Build lazy measures for the dataset and its last sample.

    The dataset iterable is consumed without evaluating tensor data.
    """
    measures = tuple(measures)
    if any(m.preceding_ops for m in measures):
        return _compute_measures_with_preprocessing(measures, list(dataset))

    sample_calculators, dataset_calculators = get_measure_calculators(measures)
    ret: dict[Measure, MeasureValue] = {}
    sample = None
    for sample in dataset:
        _check_sample_applied_ops(measures, sample)
        for calc in dataset_calculators:
            calc.update(sample)
    if sample is None:
        raise ValueError("empty dataset")

    for calc in dataset_calculators:
        ret.update(calc.finalize().items())

    for calc in sample_calculators:
        ret.update(calc.compute(sample).items())

    return ret
