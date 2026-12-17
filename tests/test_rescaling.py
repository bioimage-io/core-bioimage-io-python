from __future__ import annotations

from fractions import Fraction
from math import ceil
from typing import Any, cast, get_args

import dask.array as da
import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.ndimage import (  # pyright: ignore[reportMissingTypeStubs]
    gaussian_filter,  # pyright: ignore[reportUnknownVariableType]
)

from bioimageio.core import AxisId, MemberId, Sample, Tensor, predict
from bioimageio.core._model_adapter import ModelAdapter
from bioimageio.core._prediction_pipeline import PredictionPipeline
from bioimageio.core.common import PadWidth, PerMember, RescaleMode
from bioimageio.core.rescaling import (
    SPACE_UNIT_IN_METER,
    TIME_UNIT_IN_SECOND,
    get_effective_rescale_factor,
    get_physical_pixel_sizes,
    get_unit,
    plan_input_rescaling,
    rescale_tensor,
)
from bioimageio.core.tensor import Array
from bioimageio.spec.model import v0_5
from bioimageio.spec.model.v0_5 import SpaceUnit, TimeUnit

X = AxisId("x")
Y = AxisId("y")
C = AxisId("channel")
INPUT = MemberId("input")
OUTPUT = MemberId("output")
LABELS = MemberId("labels")


def _smooth_image(shape: tuple[int, ...], seed: int = 0) -> NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    smooth = cast(NDArray[np.float64], gaussian_filter(rng.random(shape), 3))
    return smooth.astype(np.float32)


def _with_pixel_size(
    tensor: Tensor, pixel_size: float, unit: str, axes: tuple[AxisId, ...] = (Y, X)
) -> Tensor:
    tensor.set_physical_scale({a: pixel_size for a in axes})
    tensor.set_physical_scale_unit({a: unit for a in axes})
    return tensor


# region units


def test_unit_tables_cover_all_units():
    assert set(SPACE_UNIT_IN_METER) == set(get_args(SpaceUnit))
    assert set(TIME_UNIT_IN_SECOND) == set(get_args(TimeUnit))


@pytest.mark.parametrize(
    "unit,expected",
    [
        ("micrometer", "micrometer"),
        ("um", "micrometer"),
        ("µm", "micrometer"),  # micro sign
        ("μm", "micrometer"),  # greek small letter mu
        ("micron", "micrometer"),
        ("Micrometres", "micrometer"),
        ("nm", "nanometer"),
        ("mm", "millimeter"),
        ("Mm", "megameter"),
        ("Å", "angstrom"),
        ("Å", "angstrom"),
        ("s", "second"),
        ("ms", "millisecond"),
        ("min", "minute"),
        ("hours", "hour"),
        ("", None),
        (None, None),
        ("pixel", None),
    ],
)
def test_get_unit(unit: str | None, expected: str | None):
    assert get_unit(unit) == expected


def test_get_physical_pixel_sizes():
    t = Tensor(np.zeros((4, 5, 6)), dims=(C, Y, X))
    assert get_physical_pixel_sizes(t) == {}

    t.set_physical_scale({Y: 0.5, X: 0.25})
    assert get_physical_pixel_sizes(t) == {}, "units are required"

    t.set_physical_scale_unit({Y: "µm", X: "pixel"})
    sizes = get_physical_pixel_sizes(t)
    assert set(sizes) == {Y}, "unknown unit 'pixel' is ignored"
    assert sizes[Y].value == 0.5
    assert sizes[Y].unit == "micrometer"
    assert sizes[Y].original_unit == "µm"


# endregion units

# region rescaling factors


@pytest.mark.parametrize(
    "exact,expected",
    [
        (1.0, Fraction(1)),
        (1.03, Fraction(1)),  # within tolerance
        (0.97, Fraction(1)),  # within tolerance
        (0.52, Fraction(1, 2)),  # snapped to integer downscaling
        (0.34, Fraction(1, 3)),
        (2.04, Fraction(2)),  # snapped to integer upscaling
        (0.8125, Fraction(13, 16)),  # exact fraction
        (1.08, Fraction(27, 25)),
        (0.37, Fraction(10, 27)),  # rounded to small denominator
        (7.9, Fraction(8)),
    ],
)
def test_get_effective_rescale_factor(exact: float, expected: Fraction):
    assert get_effective_rescale_factor(exact, 0.05) == expected


@pytest.mark.parametrize("exact", [1.03, 0.52, 3.14159])
def test_get_effective_rescale_factor_without_tolerance(exact: float):
    factor = get_effective_rescale_factor(exact, 0.0)
    assert factor.denominator <= 64
    assert abs(float(factor) / exact - 1) <= 1e-3


def test_get_effective_rescale_factor_falls_back_to_closest_fraction():
    # no fraction with denominator <= 64 within 0.1%
    factor = get_effective_rescale_factor(0.123456, 0.0)
    assert factor == Fraction(0.123456).limit_denominator(64)


@pytest.mark.parametrize("factor", [0.0, -1.0, float("nan"), float("inf")])
def test_get_effective_rescale_factor_invalid(factor: float):
    with pytest.raises(ValueError):
        _ = get_effective_rescale_factor(factor)


# endregion rescaling factors

# region rescale_tensor


@pytest.mark.parametrize(
    "factors",
    [
        {Y: Fraction(13, 16), X: Fraction(27, 25)},
        {Y: Fraction(1, 2), X: Fraction(1, 3)},
        {Y: Fraction(2), X: Fraction(6, 13)},
    ],
)
@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_rescale_tensor_is_independent_of_blocks(
    factors: dict[AxisId, Fraction], order: int
):
    t = Tensor(_smooth_image((2, 101, 87)), dims=(C, Y, X))
    whole = rescale_tensor(t, factors, order=order)
    assert isinstance(whole.data.data, np.ndarray)
    assert whole.dtype == t.dtype
    expected_shape = {a: ceil(t.sizes[a] * f) for a, f in factors.items()}
    assert {a: whole.sizes[a] for a in factors} == expected_shape

    blocks = rescale_tensor(t, factors, order=order, block_shape={Y: 20, X: 16})
    np.testing.assert_allclose(blocks.to_numpy(), whole.to_numpy(), atol=1e-6)

    lazy = rescale_tensor(t.as_dask(), factors, order=order, block_shape={Y: 33})
    assert isinstance(lazy.data.data, da.Array)
    assert not any(np.isnan(s) for s in lazy.shape), "known shape when lazy"
    np.testing.assert_allclose(lazy.to_numpy(), whole.to_numpy(), atol=1e-6)


def test_rescale_tensor_integer_downscaling_is_local_mean():
    from skimage.transform import (
        downscale_local_mean,  # pyright: ignore[reportUnknownVariableType]
    )

    data = _smooth_image((2, 40, 60))
    t = Tensor(data, dims=(C, Y, X))
    rescaled = rescale_tensor(t, {Y: Fraction(1, 2), X: Fraction(1, 3)}, order=2)
    expected = cast(NDArray[Any], downscale_local_mean(data, (1, 2, 3)))
    np.testing.assert_allclose(rescaled.to_numpy(), expected, rtol=1e-6)


def test_rescale_tensor_preserves_labels_with_order_0():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 50, (60, 45)).astype(np.uint16)
    t = Tensor(labels, dims=(Y, X))
    rescaled = rescale_tensor(t, {Y: Fraction(5, 7), X: Fraction(3, 2)}, order=0)
    assert rescaled.dtype == "uint16"
    assert rescaled.tagged_shape == {Y: 43, X: 68}
    assert set(np.unique(rescaled.to_numpy())) <= set(np.unique(labels))


def test_rescale_tensor_clips_to_dtype_and_value_range():
    rng = np.random.default_rng(0)
    data = rng.integers(0, 1000, (50, 40)).astype(np.uint16)
    t = Tensor(data, dims=(Y, X))
    rescaled = rescale_tensor(t, {Y: Fraction(5, 7)}, order=3)
    assert rescaled.dtype == "uint16"
    assert rescaled.to_numpy().max() > 999, "order 3 overshoots"

    clipped = rescale_tensor(t, {Y: Fraction(5, 7)}, order=3, value_range=(0, 999))
    assert clipped.to_numpy().max() == 999


def test_rescale_tensor_bool():
    t = Tensor(np.random.default_rng(0).random((30, 20)) > 0.5, dims=(Y, X))
    rescaled = rescale_tensor(t, {Y: Fraction(3, 2)}, order=2)
    assert rescaled.dtype == "bool"
    assert rescaled.tagged_shape == {Y: 45, X: 20}


def test_rescale_tensor_per_channel_order():
    rng = np.random.default_rng(0)
    data = np.stack(
        [_smooth_image((30, 20)), rng.integers(0, 5, (30, 20)).astype(np.float32)]
    )
    t = Tensor(data, dims=(C, Y, X))
    rescaled = rescale_tensor(t, {Y: Fraction(3, 2)}, order=[2, 0])
    nearest = rescale_tensor(t[{C: slice(1, 2)}], {Y: Fraction(3, 2)}, order=0)
    np.testing.assert_array_equal(
        rescaled[{C: slice(1, 2)}].to_numpy(), nearest.to_numpy()
    )
    assert set(np.unique(rescaled[{C: 1}].to_numpy())) <= set(range(5))


def test_rescale_tensor_metadata():
    t = Tensor(np.zeros((2, 40, 30), dtype=np.float32), dims=(C, Y, X))
    t.set_physical_scale({Y: 0.5, X: 0.3})
    t.set_physical_scale_unit({Y: "µm", X: "µm"})
    t.padding = {Y: PadWidth(4, 2)}
    t.name = "raw"
    rescaled = rescale_tensor(t, {Y: Fraction(1, 2), X: Fraction(3)}, order=1)
    assert rescaled.get_physical_scale() == {C: 1.0, Y: 1.0, X: pytest.approx(0.1)}
    assert rescaled.get_physical_scale_unit() == {C: "", Y: "µm", X: "µm"}
    assert rescaled.padding == {Y: PadWidth(2, 1)}
    assert rescaled.name == "raw"
    assert (
        "physical_scale" not in rescaled.data.attrs
        or C not in (rescaled.data.attrs["physical_scale"])
    ), "unknown scales stay unknown"


def test_rescale_tensor_sizes():
    t = Tensor(np.zeros((41, 30), dtype=np.float32), dims=(Y, X))
    rescaled = rescale_tensor(t, {Y: Fraction(1, 4)}, sizes={Y: 10})
    assert rescaled.tagged_shape == {Y: 10, X: 30}

    with pytest.raises(ValueError):
        _ = rescale_tensor(t, {Y: Fraction(1, 4)}, sizes={Y: 12})


def test_rescale_tensor_identity():
    t = Tensor(np.zeros((4, 3)), dims=(Y, X))
    assert rescale_tensor(t, {Y: 1, X: Fraction(1)}) is t


@pytest.mark.parametrize(
    "factors",
    [{AxisId("z"): Fraction(2)}, {Y: Fraction(0)}, {Y: Fraction(-1, 2)}],
)
def test_rescale_tensor_invalid(factors: dict[AxisId, Fraction]):
    t = Tensor(np.zeros((4, 3)), dims=(Y, X))
    with pytest.raises(ValueError):
        _ = rescale_tensor(t, factors)


# endregion rescale_tensor

# region prediction


class _IdentityAdapter(ModelAdapter):
    """returns the input as output and (if described) `labels` derived from the input"""

    def load(self) -> None:
        super().load()

    def unload(self) -> None:
        super().unload()

    def forward(self, inputs: PerMember[Tensor | Array | None]) -> PerMember[Tensor]:
        assert self.is_loaded
        tensor = inputs[INPUT]
        assert isinstance(tensor, Tensor)
        outputs = {OUTPUT: tensor + 0}
        if len(self._model_descr.outputs) > 1:
            outputs[LABELS] = (tensor * 10).astype("uint16")

        return outputs


def _get_model(*, with_labels: bool = False, step: int = 16) -> v0_5.ModelDescr:
    def output_axes():
        return [
            v0_5.SpaceOutputAxis(
                id=a,
                size=v0_5.SizeReference(tensor_id=INPUT, axis_id=a),
                scale=0.5,
                unit="micrometer",
            )
            for a in (Y, X)
        ]

    outputs = [v0_5.OutputTensorDescr(id=OUTPUT, axes=output_axes())]
    if with_labels:
        outputs.append(
            v0_5.OutputTensorDescr(
                id=LABELS,
                axes=output_axes(),
                data=v0_5.NominalOrOrdinalDataDescr(
                    values="instance_ids", type="uint16"
                ),
            )
        )

    return v0_5.ModelDescr.model_construct(
        name="identity with pixel size",
        inputs=[
            v0_5.InputTensorDescr(
                id=INPUT,
                axes=[
                    v0_5.SpaceInputAxis(
                        id=a,
                        size=v0_5.ParameterizedSize(min=step, step=step),
                        scale=0.5,
                        unit="micrometer",
                    )
                    for a in (Y, X)
                ],
            )
        ],
        outputs=outputs,
    )


def _get_pipeline(
    model: v0_5.ModelDescr | None = None, rescale: RescaleMode = "auto"
) -> PredictionPipeline:
    model = model or _get_model()
    return PredictionPipeline(
        name=model.name,
        model_description=model,
        model_adapter=_IdentityAdapter(model, devices=None),
        preprocessing=[],
        postprocessing=[],
        rescale=rescale,
    )


def _get_sample(
    shape: tuple[int, int] = (50, 60), pixel_size: float | None = 1.0, unit: str = "µm"
) -> Sample:
    t = Tensor(_smooth_image(shape), dims=(Y, X))
    if pixel_size is not None:
        _ = _with_pixel_size(t, pixel_size, unit)

    return Sample(members={INPUT: t}, stat={}, id="sample")


@pytest.mark.parametrize("blocking", [None, "parameterized", "fixed"])
def test_predict_rescales_inputs_and_outputs(blocking: str | None):
    sample = _get_sample()
    original = sample.members[INPUT]
    with _get_pipeline() as pp:
        output = predict(
            model=pp,
            inputs=sample,
            blocksize_parameter=1 if blocking == "parameterized" else None,
            input_block_shape={INPUT: {Y: 32, X: 48}} if blocking == "fixed" else None,
        ).as_numpy()

    out = output.members[OUTPUT]
    assert out.tagged_shape == original.tagged_shape
    assert out.get_physical_scale() == {Y: 1.0, X: 1.0}
    assert out.get_physical_scale_unit() == {Y: "µm", X: "µm"}
    # upscaling by 2 and back by local mean is close to identity for smooth data
    np.testing.assert_allclose(out.to_numpy(), original.to_numpy(), atol=0.01)
    assert sample.members[INPUT] is original, "input sample is not modified"


def test_pipeline_methods_rescale():
    sample = _get_sample()
    with _get_pipeline() as pp:
        whole = pp.predict_without_blocking(sample)
        blocked = pp.predict_with_blocking(sample, ns=1)
        not_rescaled = pp.predict_without_blocking(sample, skip_output_rescaling=True)

    assert whole.members[OUTPUT].tagged_shape == {Y: 50, X: 60}
    np.testing.assert_allclose(
        blocked.members[OUTPUT].to_numpy(), whole.members[OUTPUT].to_numpy()
    )
    # rescaled by 2 and padded to a valid size (multiple of 16)
    assert not_rescaled.members[OUTPUT].tagged_shape == {Y: 112, X: 128}
    assert not_rescaled.members[OUTPUT].padding == {
        Y: PadWidth(0, 12),
        X: PadWidth(0, 8),
    }


def test_rescale_only_inputs():
    sample = _get_sample()
    with _get_pipeline(rescale="only-inputs") as pp:
        output = pp.predict_without_blocking(sample)

    out = output.members[OUTPUT]
    assert out.tagged_shape == {Y: 100, X: 120}, "valid size padding is cropped"
    assert out.get_physical_scale() == {Y: 0.5, X: 0.5}
    assert out.get_physical_scale_unit() == {Y: "micrometer", X: "micrometer"}


def test_rescale_converts_units():
    sample = _get_sample(pixel_size=250.0, unit="nm")
    with _get_pipeline() as pp:
        rescaling = pp.apply_input_rescaling(sample.copy())

    assert rescaling.inputs[INPUT][X].factor == Fraction(1, 2)
    assert rescaling.inputs[INPUT][X].unit == "micrometer"
    assert rescaling.inputs[INPUT][X].original_unit == "nm"


def test_no_rescaling_within_tolerance():
    sample = _get_sample(shape=(64, 48), pixel_size=0.51)
    with _get_pipeline() as pp:
        rescaling = pp.apply_input_rescaling(sample)
        output = pp.predict_without_blocking(sample)

    assert not rescaling.inputs
    np.testing.assert_array_equal(
        output.members[OUTPUT].to_numpy(), sample.members[INPUT].to_numpy()
    )


@pytest.mark.parametrize("mode", ["auto", "none"])
def test_no_rescaling_without_metadata_or_explicitly(mode: RescaleMode):
    sample = _get_sample(shape=(64, 48), pixel_size=None if mode == "auto" else 1.0)
    with _get_pipeline(rescale=mode) as pp:
        output = pp.predict_without_blocking(sample)

    assert output.members[OUTPUT].tagged_shape == {Y: 64, X: 48}


@pytest.mark.parametrize("mode", ["only-inputs", "inputs-and-outputs"])
def test_explicit_rescaling_requires_metadata(mode: RescaleMode):
    sample = _get_sample(pixel_size=None)
    with pytest.raises(ValueError, match="Missing metadata"):
        _ = plan_input_rescaling(_get_model(), sample, mode=mode)

    sample = _get_sample(unit="pixel")
    with pytest.raises(ValueError, match="Missing metadata"):
        _ = plan_input_rescaling(_get_model(), sample, mode=mode)


@pytest.mark.parametrize("mode", ["auto", "only-inputs"])
def test_implausible_pixel_size(mode: RescaleMode):
    # e.g. a default TIFF print resolution of 72 dpi
    sample = _get_sample(pixel_size=1 / 72, unit="inch")
    rescaling = plan_input_rescaling(_get_model(), sample, mode=mode)
    if mode == "auto":
        assert not rescaling.inputs
    else:
        assert rescaling.inputs[INPUT][X].factor > 700


def test_rescale_mode_override():
    sample = _get_sample()
    with _get_pipeline(rescale="none") as pp:
        assert not pp.apply_input_rescaling(sample.copy()).inputs
        output = predict(model=pp, inputs=sample, rescale="auto").as_numpy()

    assert output.members[OUTPUT].tagged_shape == {Y: 50, X: 60}


def test_rescale_outputs_requires_output_cropping():
    sample = _get_sample()
    with _get_pipeline(rescale="inputs-and-outputs") as pp:
        with pytest.raises(ValueError, match="output cropping"):
            _ = pp.predict_without_blocking(sample, skip_output_cropping=True)

        output = pp.predict_without_blocking(
            sample, skip_output_cropping=True, skip_output_rescaling=True
        )
        assert output.members[OUTPUT].tagged_shape == {Y: 112, X: 128}


def test_rescale_labels_with_nearest_neighbor():
    sample = _get_sample(pixel_size=0.25)  # downscaling by 2
    with _get_pipeline(_get_model(with_labels=True, step=8)) as pp:
        rescaling = pp.apply_input_rescaling(sample.copy())
        output = pp.predict_without_blocking(sample)

    assert rescaling.inputs[INPUT][Y].factor == Fraction(1, 2)
    labels = output.members[LABELS]
    assert labels.dtype == "uint16"
    assert labels.tagged_shape == {Y: 50, X: 60}
    expected = (
        rescale_tensor(
            sample.members[INPUT], {Y: Fraction(1, 2), X: Fraction(1, 2)}
        ).to_numpy()
        * 10
    ).astype("uint16")
    assert set(np.unique(labels.to_numpy())) <= set(np.unique(expected))


def test_lazy_prediction_has_known_shapes():
    sample = _get_sample()
    sample.members = {m: t.as_dask() for m, t in sample.members.items()}
    with _get_pipeline() as pp:
        output = pp.predict_without_blocking(sample)
        out = output.members[OUTPUT]
        assert isinstance(out.data.data, da.Array)
        assert out.tagged_shape == {Y: 50, X: 60}
        expected: Any = sample.members[INPUT].to_numpy()
        np.testing.assert_allclose(out.to_numpy(), expected, atol=0.01)


# endregion prediction
