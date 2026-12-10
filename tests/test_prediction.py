from collections.abc import Mapping
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import pytest
import xarray as xr
from typing_extensions import assert_never

from bioimageio.core import (
    AxisId,
    MemberId,
    PredictionPipeline,
    Sample,
    Tensor,
    create_prediction_pipeline,
    load_model,
    predict,
)
from bioimageio.core.digest_spec import (
    get_test_input_sample,
    get_test_output_sample,
    transpose_sample_for_model,
)
from bioimageio.spec import AnyModelDescr
from bioimageio.spec.model import v0_4, v0_5
from tests.utils import model_sha256


def _assert_equal_samples(actual: Sample, expected: Sample) -> None:
    assert expected.id == actual.id
    assert expected.members.keys() == actual.members.keys()
    for member, tensor in expected.members.items():
        assert actual.members[member].dims == tensor.dims
        np.testing.assert_allclose(
            actual.members[member].to_numpy(),
            tensor.to_numpy(),
            rtol=1e-2,
            atol=1e-2,
        )


def _has_output_halo(model: AnyModelDescr) -> bool:
    return not isinstance(model, v0_4.ModelDescr) and any(
        getattr(axis, "halo", 0) for output in model.outputs for axis in output.axes
    )


def _assert_valid_sample(actual: Sample, expected: Sample) -> None:
    assert actual.shape == expected.shape
    for tensor in actual.members.values():
        assert np.isfinite(tensor.to_numpy()).all()


class Prep(NamedTuple):
    model: AnyModelDescr
    prediction_pipeline: PredictionPipeline
    input_sample: Sample
    output_sample: Sample


@pytest.fixture(scope="module")
def prep(any_model: str):
    model = load_model(
        any_model, perform_io_checks=False, sha256=model_sha256(any_model)
    )
    input_sample = get_test_input_sample(model)
    output_sample = get_test_output_sample(model)
    pp = create_prediction_pipeline(
        model, dataset_for_initial_statistics=[input_sample]
    )
    pp.load()
    try:
        yield Prep(model, pp, input_sample, output_sample)
    finally:
        pp.unload()


def test_predict_with_pipeline(prep: Prep):
    input_shape = prep.input_sample.shape
    out = predict(model=prep.prediction_pipeline, inputs=prep.input_sample)
    assert prep.input_sample.shape == input_shape
    if _has_output_halo(prep.model):
        _assert_valid_sample(out, prep.output_sample)
    else:
        _assert_equal_samples(out, prep.output_sample)


@pytest.mark.parametrize("tensor_input", ["numpy", "xarray"])
def test_predict_with_model_description(
    tensor_input: Literal["numpy", "xarray"], prep: Prep
):
    if tensor_input == "xarray":
        ipt = {m: t.data for m, t in prep.input_sample.members.items()}
        assert all(isinstance(v, xr.DataArray) for v in ipt.values())
    elif tensor_input == "numpy":
        ipt = {m: t.to_numpy() for m, t in prep.input_sample.members.items()}
        assert all(isinstance(v, np.ndarray) for v in ipt.values())
    else:
        assert_never(tensor_input)

    out = predict(model=prep.model, inputs=ipt, sample_id=prep.input_sample.id)
    if _has_output_halo(prep.model):
        _assert_valid_sample(out, prep.output_sample)
    else:
        _assert_equal_samples(out, prep.output_sample)


@pytest.mark.parametrize("skip_procs", [True, False])
@pytest.mark.parametrize("skip_halo", [True, False])
def test_predict_with_blocking(skip_procs: bool, skip_halo: bool, prep: Prep):
    try:
        out = prep.prediction_pipeline.predict_with_blocking(
            prep.input_sample,
            ns=3,
            skip_preprocessing=skip_procs,
            skip_postprocessing=skip_procs,
            skip_input_padding=skip_halo,
            skip_output_cropping=skip_halo,
        )
    except NotImplementedError as e:
        pytest.skip(str(e))

    has_nonreproducible_axes = isinstance(prep.model, v0_5.ModelDescr) and any(
        axis.concatenable in (True, "applicable")
        for tensor in prep.model.inputs
        for axis in tensor.axes
    )
    if not skip_procs and skip_halo and not has_nonreproducible_axes:
        _assert_equal_samples(out, prep.output_sample)
    else:
        _assert_valid_sample(out, prep.output_sample)


def test_predict_with_fixed_blocking(prep: Prep):
    block_along = list(prep.input_sample.members)
    if not isinstance(prep.model, v0_5.ModelDescr) or not any(
        axis.concatenable
        for tensor in prep.model.inputs
        for axis in tensor.axes
        if not isinstance(axis, v0_5.BatchAxis)
    ):
        pytest.skip("Model has no concatenable non-batch input axes")

    test_input_size = min(
        prep.input_sample.members[m].tagged_shape[a]
        for m in block_along
        for a in (AxisId("x"), AxisId("y"))
    )

    max_output_halo = max(
        (
            getattr(axis, "halo", 0)
            for output in prep.model.outputs
            for axis in output.axes
        ),
        default=0,
    )
    block_size = max(
        min(256, test_input_size // 2),
        2 * max_output_halo + (16 if max_output_halo else 1),
    )
    assert block_size < test_input_size, (
        "fixed-blocking test requires a block smaller than the test input"
    )

    input_block_shape: dict[MemberId, Mapping[AxisId, int]] = {
        ba: {
            "x": block_size,  # pyright: ignore[reportAssignmentType]
            AxisId("y"): block_size,
        }
        for ba in block_along
    }

    if any(
        s <= input_block_shape[m].get(a, 1)
        for m in block_along
        for a, s in prep.input_sample.members[m].tagged_shape.items()
    ):
        # pad input sample to make input larger than block shape while keeping the same data in the first block
        input_sample = prep.input_sample.pad(
            pad_width={
                m: {
                    a: (0, max(10, input_block_shape[m].get(a, 1) - s))
                    for a, s in prep.input_sample.members[m].tagged_shape.items()
                    if a not in ("batch", "channel")
                }
                for m in block_along
            },
            mode="symmetric",
        )
        did_pad_input = True
    else:
        input_sample = prep.input_sample
        did_pad_input = False

    try:
        out = predict(
            model=prep.prediction_pipeline,
            inputs=input_sample,
            input_block_shape=input_block_shape,
            sample_id=prep.input_sample.id,
        )
    except NotImplementedError as e:
        pytest.skip(str(e))

    if did_pad_input:
        # crop output to match the original input sample shape
        out.members = {
            m: t[
                {
                    a: slice(0, s)
                    for a, s in prep.output_sample.members[m].tagged_shape.items()
                }
            ]
            for m, t in out.members.items()
        }
    _assert_valid_sample(out, prep.output_sample)


def test_predict_save_output(prep: Prep, tmp_path: Path):
    save_path = tmp_path / "{member_id}_{sample_id}.tiff"
    out = predict(
        model=prep.prediction_pipeline,
        inputs=prep.input_sample,
        output_path=save_path,
    )
    out_path = next(iter(out.values()))
    assert out_path.exists()


def test_predict_z_as_batch(unet2d_nuclei_broad_model: str):
    model = load_model(
        unet2d_nuclei_broad_model,
        perform_io_checks=False,
        format_version="latest",
        sha256=model_sha256(unet2d_nuclei_broad_model),
    )
    assert [a.type for a in model.inputs[0].axes] == [
        "batch",
        "channel",
        "space",
        "space",
    ], "expected 2d model"

    input_sample = get_test_input_sample(model)

    data = input_sample.members[MemberId("raw")].to_numpy()[:, :, None]
    data = np.concatenate([data, data], axis=2)  # add a second z-slice
    input_sample = Sample(
        id=input_sample.id,
        members={
            MemberId("raw"): Tensor(data, dims=["batch", "channel", "z", "y", "x"])
        },
        stat=input_sample.stat,
    )
    input_sample = transpose_sample_for_model(input_sample, model)
    out = predict(model=unet2d_nuclei_broad_model, inputs=input_sample)
    out = out.unstack_batch_multi_index()
    pred = out.members[MemberId("probability")]
    assert "z" in pred.dims
    assert pred.tagged_shape[AxisId("batch")] == 1, "expected 1 batch slice in output"
    assert pred.to_numpy().shape[0] == 1, "expected 1 batch slice in output"
    assert pred.tagged_shape[AxisId("z")] == 2, "expected 2 z-slices in output"
    assert pred.to_numpy().shape[1] == 2, "expected 2 z-slices in output"
    assert pred.tagged_shape[AxisId("channel")] == 1, (
        "expected 1 channel slice in output"
    )
    assert pred.to_numpy().shape[2] == 1, "expected 1 channel slice in output"


def test_transpose_sample_for_model_stacks_extra_z_to_batch(
    unet2d_nuclei_broad_model: str,
):
    from bioimageio.core.tensor import MultiIndex

    model = load_model(
        unet2d_nuclei_broad_model,
        perform_io_checks=False,
        format_version="latest",
        sha256=model_sha256(unet2d_nuclei_broad_model),
    )
    input_sample = get_test_input_sample(model)

    data = input_sample.members[MemberId("raw")].to_numpy()[:, :, None]
    data = np.concatenate([data, data], axis=2)
    sample_with_z = Sample(
        id=input_sample.id,
        members={
            MemberId("raw"): Tensor(data, dims=["batch", "channel", "z", "y", "x"])
        },
        stat=input_sample.stat,
    )

    transposed = transpose_sample_for_model(sample_with_z, model)
    raw = transposed.members[MemberId("raw")]
    assert raw.dims == (AxisId("batch"), AxisId("channel"), AxisId("y"), AxisId("x"))
    assert raw.sizes[AxisId("batch")] == 2
    assert isinstance(raw.data.indexes[AxisId("batch")], MultiIndex)
