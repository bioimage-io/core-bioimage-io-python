"""Statistics exclude padding that was added to a sample (e.g. for a model's halo)."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from bioimageio.core import AxisId, Sample, Tensor, predict
from bioimageio.core._model_adapter import ModelAdapter
from bioimageio.core._prediction_pipeline import PredictionPipeline
from bioimageio.core.common import MemberId, PadWidth, PerMember
from bioimageio.core.digest_spec import get_output_padding
from bioimageio.core.proc_setup import setup_pre_and_postprocessing
from bioimageio.core.stat_calculators import (
    StatsCalculator,
    compute_dataset_measures,
    compute_sample_measures,
)
from bioimageio.core.stat_measures import (
    DatasetMean,
    DatasetStd,
    SampleMean,
    SampleQuantile,
    SampleStd,
)
from bioimageio.core.tensor import Array
from bioimageio.spec.model import v0_5

M = MemberId("m")
Y, X = AxisId("y"), AxisId("x")


def _data(shape: tuple[int, ...] = (6, 10)) -> NDArray[np.float32]:
    rng = np.random.default_rng(0)
    data = rng.random(shape).astype(np.float32)
    # a bright border, which symmetric padding duplicates
    data[..., 0] += 10.0
    return data


def _sample(data: NDArray[np.float32]) -> Sample:
    return Sample(members={M: Tensor(data, dims=(Y, X))}, stat={}, id="s")


def test_pad_records_padding_and_crop_padding_restores_data():
    data = _data()
    sample = _sample(data)
    padded = sample.pad({M: {Y: 2, X: (1, 3)}}, mode="symmetric")
    assert padded.padding == {M: {Y: PadWidth(2, 2), X: PadWidth(1, 3)}}
    padded = padded.pad({M: {X: (0, 1)}}, mode="reflect")
    assert padded.padding == {M: {Y: PadWidth(2, 2), X: PadWidth(1, 4)}}
    assert padded.members[M].tagged_shape == {Y: 10, X: 15}

    cropped = padded.crop_padding()
    assert cropped.padding == {}
    assert cropped.stat is padded.stat
    np.testing.assert_array_equal(cropped.members[M].to_numpy(), data)

    # padding travels with copies and conversions
    for other in (
        padded.copy(),
        padded.copy(deep=True),
        padded.as_numpy(),
        padded.as_dask(),
    ):
        assert other.padding == padded.padding


def test_tensor_padding_is_kept_by_elementwise_ops_and_dropped_by_reductions():
    t = Tensor(_data(), dims=(Y, X)).pad({X: (1, 2)}, mode="symmetric")
    assert t.padding == {X: PadWidth(1, 2)}
    for other in (t + 1, -t, t.astype("float64"), t.clip(0, 1), t.transpose((X, Y))):
        assert other.padding == {X: PadWidth(1, 2)}

    assert t.mean(dim=X).padding == {}
    assert t.mean(dim=Y).padding == {X: PadWidth(1, 2)}
    assert t.crop_padding().padding == {}
    assert t.crop_halo({X: (1, 0)}).padding == {X: PadWidth(0, 2)}


@pytest.mark.parametrize(
    "key, expected",
    [
        ({X: slice(1, 8)}, {X: PadWidth(1, 1)}),
        ({X: slice(2, 7)}, {}),
        ({X: slice(None, 3)}, {X: PadWidth(2, 0)}),
        ({X: slice(-2, None)}, {X: PadWidth(0, 2)}),
        ({X: 0}, {}),
        ({Y: slice(0, 1)}, {X: PadWidth(2, 3)}),
        ({X: slice(None, None, 2)}, {X: PadWidth(1, 1)}),
        ({X: slice(1, None, 3)}, {X: PadWidth(1, 1)}),
        ({X: slice(2, 7, 2)}, {}),
        ({X: slice(None, None, -1)}, {X: PadWidth(3, 2)}),
        ({X: slice(8, 0, -3)}, {X: PadWidth(1, 0)}),
    ],
)
def test_indexing_updates_padding(
    key: dict[AxisId, slice | int], expected: dict[AxisId, PadWidth]
):
    tensor = Tensor(np.zeros((4, 10), dtype=np.float32), dims=(Y, X))
    tensor.padding = {X: PadWidth(2, 3)}
    assert tensor[key].padding == expected
    sample = Sample(members={M: tensor}, stat={}, id=None)
    assert sample[key].padding == ({M: expected} if expected else {})


def test_sample_statistics_exclude_padding():
    data = _data()
    padded = _sample(data).pad({M: {Y: 2, X: 3}}, mode="symmetric")
    measures = [
        SampleMean(member_id=M),
        SampleStd(member_id=M, axes=(Y, X)),
        SampleQuantile(member_id=M, q=0.9),
    ]
    expected = [data.mean(), data.std(), np.quantile(data, 0.9)]
    unpadded_stats = compute_sample_measures(measures, _sample(data))
    padded_stats = compute_sample_measures(measures, padded)
    for measure, exp in zip(measures, expected):
        actual = padded_stats[measure]
        assert isinstance(actual, Tensor)
        np.testing.assert_allclose(actual.to_numpy(), exp, rtol=1e-5)
        unpadded = unpadded_stats[measure]
        assert isinstance(unpadded, Tensor)
        np.testing.assert_allclose(actual.to_numpy(), unpadded.to_numpy())

    # the test is only meaningful if the padding changes the statistics
    padded_data = padded.members[M].to_numpy()
    assert not np.isclose(padded_data.mean(), data.mean())
    assert not np.isclose(np.quantile(padded_data, 0.9), np.quantile(data, 0.9))


def test_statistics_keep_padding_of_non_reduced_axes():
    data = _data()
    padded = _sample(data).pad({M: {Y: (0, 1), X: 2}}, mode="symmetric")
    measure = SampleMean(member_id=M, axes=(X,))
    actual = compute_sample_measures([measure], padded)[measure]
    assert isinstance(actual, Tensor)
    # padding is excluded along the reduced axis x, but kept along y
    padded_y = np.pad(data, ((0, 1), (0, 0)), mode="symmetric")
    np.testing.assert_allclose(actual.to_numpy(), padded_y.mean(axis=1), rtol=1e-5)


def test_dataset_statistics_exclude_padding():
    datasets = [_data((6, 10)), _data((4, 8)) * 2]
    mean = DatasetMean(member_id=M)
    std = DatasetStd(member_id=M)
    expected_mean = np.concatenate([d.ravel() for d in datasets]).mean()
    expected_std = np.concatenate([d.ravel() for d in datasets]).std()

    padded = [_sample(d).pad({M: {X: (1, 2)}}, mode="symmetric") for d in datasets]
    computed = compute_dataset_measures([mean, std], padded)
    calculator = StatsCalculator([mean, std])
    calculator.update(padded)
    for stats in (computed, calculator.finalize()):
        for measure, exp in ((mean, expected_mean), (std, expected_std)):
            value = stats[measure]
            assert isinstance(value, Tensor)
            np.testing.assert_allclose(value.to_numpy(), exp, rtol=1e-5)


def test_get_output_padding_maps_by_scale_and_references():
    ipt, out, out2 = (v0_5.TensorId(n) for n in ("input", "output", "output2"))
    model = v0_5.ModelDescr.model_construct(
        inputs=[
            v0_5.InputTensorDescr(
                id=ipt,
                axes=[
                    v0_5.SpaceInputAxis(
                        id=a, size=v0_5.ParameterizedSize(min=4, step=4)
                    )
                    for a in (Y, X)
                ],
            )
        ],
        outputs=[
            v0_5.OutputTensorDescr(
                id=out,
                axes=[
                    v0_5.SpaceOutputAxis(
                        id=a,
                        scale=2,
                        size=v0_5.SizeReference(tensor_id=ipt, axis_id=a),
                    )
                    for a in (Y, X)
                ],
            ),
            v0_5.OutputTensorDescr(
                id=out2,
                axes=[
                    v0_5.SpaceOutputAxis(
                        id=Y,
                        scale=4,
                        size=v0_5.SizeReference(tensor_id=out, axis_id=Y),
                    ),
                    v0_5.SpaceOutputAxis(id=X, size=5),
                ],
            ),
        ],
    )
    assert get_output_padding(model, {}) == {}
    assert get_output_padding(model, {ipt: {Y: PadWidth(4, 3), X: PadWidth(0, 2)}}) == {
        out: {Y: PadWidth(2, 2), X: PadWidth(0, 1)},  # 3 / 2 is rounded up
        out2: {Y: PadWidth(1, 1)},  # through `out`, 3 / 4 is rounded up
    }


class _DownsamplingAdapter(ModelAdapter):
    """returns every `step`th input pixel, like a model with output `scale: step`"""

    step: int = 1

    def load(self) -> None:
        super().load()

    def unload(self) -> None:
        super().unload()

    def forward(self, inputs: PerMember[Tensor | Array | None]) -> PerMember[Tensor]:
        tensor = inputs[v0_5.TensorId("input")]
        assert isinstance(tensor, Tensor)
        return {
            v0_5.TensorId("output"): tensor[
                {Y: slice(None, None, self.step), X: slice(None, None, self.step)}
            ].as_dask()
        }


def _create_pipeline(output_scale: int, halo: int) -> PredictionPipeline:
    ipt, out = v0_5.TensorId("input"), v0_5.TensorId("output")
    model = v0_5.ModelDescr.model_construct(
        name="Dummy",
        inputs=[
            v0_5.InputTensorDescr(
                id=ipt,
                axes=[v0_5.BatchAxis()]
                + [
                    v0_5.SpaceInputAxis(
                        id=a, size=v0_5.ParameterizedSize(min=8, step=4)
                    )
                    for a in (Y, X)
                ],
                preprocessing=[
                    v0_5.ScaleRangeDescr(
                        kwargs=v0_5.ScaleRangeKwargs(
                            axes=[Y, X], min_percentile=5, max_percentile=95
                        )
                    )
                ],
            )
        ],
        outputs=[
            v0_5.OutputTensorDescr(
                id=out,
                axes=[v0_5.BatchAxis()]
                + [
                    v0_5.SpaceOutputAxisWithHalo(
                        id=a,
                        scale=output_scale,
                        halo=halo,
                        size=v0_5.SizeReference(tensor_id=ipt, axis_id=a),
                    )
                    for a in (Y, X)
                ],
                postprocessing=[
                    v0_5.ZeroMeanUnitVarianceDescr(
                        kwargs=v0_5.ZeroMeanUnitVarianceKwargs(axes=[Y, X])
                    )
                ],
            )
        ],
    )
    pre, post = setup_pre_and_postprocessing(
        model=model, dataset_for_initial_statistics=[]
    )
    adapter = _DownsamplingAdapter(model, devices=None)
    adapter.step = output_scale
    return PredictionPipeline(
        name="dummy",
        model_description=model,
        preprocessing=pre,
        postprocessing=post,
        model_adapter=adapter,
    )


def _expected_output(
    data: NDArray[np.float32], output_scale: int
) -> NDArray[np.float64]:
    """expected output, computed with the statistics of the unpadded sample"""
    lo, hi = np.quantile(data, [0.05, 0.95])
    pre = (data - lo) / (hi - lo + 1e-6)
    out = pre[..., ::output_scale, ::output_scale]
    return (out - out.mean()) / (out.std() + 1e-6)


@pytest.mark.parametrize("output_scale, halo", [(1, 4), (2, 2)])
@pytest.mark.parametrize(
    "execution",
    [
        "pipeline",
        "pipeline_fixed_blocking",
        "predict",
        "predict_blocking",
        "predict_fixed_blocking",
    ],
)
def test_prediction_statistics_exclude_halo_padding(
    output_scale: int, halo: int, execution: str
):
    pipeline = _create_pipeline(output_scale, halo)
    ipt, out = v0_5.TensorId("input"), v0_5.TensorId("output")
    data = _data((1, 12, 20))
    expected = _expected_output(data, output_scale)
    sample = Sample(
        members={ipt: Tensor(data, dims=(AxisId("batch"), Y, X))}, stat={}, id="s"
    )
    with pipeline:
        if execution == "pipeline":
            output = pipeline.predict_without_blocking(sample)
        elif execution == "pipeline_fixed_blocking":
            output = pipeline.predict_with_fixed_blocking(
                sample, input_block_shape={ipt: {Y: 12, X: 12}}
            )
        elif execution == "predict":
            output = predict(model=pipeline, inputs=sample)
        elif execution == "predict_blocking":
            output = predict(model=pipeline, inputs=sample, blocksize_parameter=1)
        elif execution == "predict_fixed_blocking":
            output = predict(
                model=pipeline,
                inputs=sample,
                input_block_shape={ipt: {Y: 12, X: 12}},
            )
        else:
            raise NotImplementedError(execution)

        actual = output.members[out].to_numpy()

    assert output.padding == {}
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)

    # the test is only meaningful if statistics of the padded sample differ
    padded = np.pad(
        data,
        ((0, 0), (halo * output_scale,) * 2, (halo * output_scale,) * 2),
        mode="symmetric",
    )
    assert not np.allclose(
        np.quantile(padded, [0.05, 0.95]), np.quantile(data, [0.05, 0.95])
    )


def test_output_padding_is_kept_without_output_cropping():
    pipeline = _create_pipeline(output_scale=2, halo=2)
    ipt, out = v0_5.TensorId("input"), v0_5.TensorId("output")
    data = _data((1, 12, 20))
    sample = Sample(
        members={ipt: Tensor(data, dims=(AxisId("batch"), Y, X))}, stat={}, id="s"
    )
    with pipeline:
        output = pipeline.predict_without_blocking(sample, skip_output_cropping=True)
        expected = _expected_output(data, output_scale=2)
        assert output.padding == {out: {Y: PadWidth(2, 2), X: PadWidth(2, 2)}}
        np.testing.assert_allclose(
            output.crop_padding().members[out].to_numpy(),
            expected,
            rtol=1e-4,
            atol=1e-5,
        )


def test_get_output_padding_skips_axes_with_size_offset():
    ipt, out = v0_5.TensorId("input"), v0_5.TensorId("output")
    model = v0_5.ModelDescr.model_construct(
        inputs=[
            v0_5.InputTensorDescr(
                id=ipt,
                axes=[
                    v0_5.SpaceInputAxis(
                        id=a, size=v0_5.ParameterizedSize(min=92, step=8)
                    )
                    for a in (Y, X)
                ],
            )
        ],
        outputs=[
            v0_5.OutputTensorDescr(
                id=out,
                axes=[
                    v0_5.SpaceOutputAxis(
                        id=Y,
                        size=v0_5.SizeReference(tensor_id=ipt, axis_id=Y, offset=-88),
                    ),
                    v0_5.SpaceOutputAxis(
                        id=X, size=v0_5.SizeReference(tensor_id=ipt, axis_id=X)
                    ),
                ],
            )
        ],
    )
    padding = {ipt: {Y: PadWidth(4, 4), X: PadWidth(4, 4)}}
    assert get_output_padding(model, padding) == {out: {X: PadWidth(4, 4)}}
