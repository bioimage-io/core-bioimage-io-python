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
    rescale_sample_inputs,
    rescale_sample_outputs,
    rescale_tensor,
)
from bioimageio.core.tensor import Array
from bioimageio.spec.model import v0_4, v0_5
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


@pytest.fixture
def unknown_size_tensor() -> Tensor:
    data = cast(da.Array, da.from_array(np.arange(4), chunks="auto"))
    return Tensor(cast(da.Array, data[data > 0]), dims=(X,))


# region units


def test_unit_tables_cover_all_units():
    assert set(SPACE_UNIT_IN_METER) == set(get_args(SpaceUnit))
    assert set(TIME_UNIT_IN_SECOND) == set(get_args(TimeUnit))


@pytest.mark.parametrize(
    "unit,expected",
    [
        ("micrometer", "micrometer"),
        ("  Micrometre  ", "micrometer"),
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


@pytest.mark.parametrize("invalid_scale", ["unknown", [], 0.0, -0.5, np.nan, np.inf])
def test_get_physical_pixel_sizes_ignores_invalid_scales(invalid_scale: object):
    tensor = _with_pixel_size(Tensor(np.zeros((2, 3)), dims=(Y, X)), 0.5, "µm")
    # Metadata from file readers may contain values that the setter would reject.
    tensor.data.attrs["physical_scale"] = {Y: 0.5, X: invalid_scale}

    sizes = get_physical_pixel_sizes(tensor)

    assert set(sizes) == {Y}
    assert sizes[Y].value == 0.5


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


@pytest.mark.parametrize(
    "exact,expected",
    [(0.123456, Fraction(7, 57)), (0.003, Fraction(1, 64))],
)
def test_get_effective_rescale_factor_fallback(exact: float, expected: Fraction):
    assert get_effective_rescale_factor(exact, 0.0) == expected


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


def test_rescale_tensor_mixes_local_mean_and_interpolation():
    tensor = Tensor(np.arange(9, dtype=np.float32).reshape(3, 3), dims=(Y, X))

    rescaled = rescale_tensor(tensor, {Y: Fraction(1, 2), X: 2}, order=1)

    np.testing.assert_allclose(
        rescaled.to_numpy(),
        [[1.5, 1.75, 2.25, 2.75, 3.25, 3.5], [6.0, 6.25, 6.75, 7.25, 7.75, 8.0]],
    )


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


@pytest.mark.parametrize("orders", [[2, 0], [0, 0]], ids=["mixed", "uniform"])
def test_rescale_tensor_per_channel_order(orders: list[int]):
    rng = np.random.default_rng(0)
    data = np.stack(
        [_smooth_image((30, 20)), rng.integers(0, 5, (30, 20)).astype(np.float32)]
    )
    t = Tensor(data, dims=(C, Y, X))
    factors = {Y: Fraction(3, 2)}
    rescaled = rescale_tensor(t, factors, order=orders)
    expected = np.concatenate(
        [
            rescale_tensor(t[{C: slice(c, c + 1)}], factors, order=order).to_numpy()
            for c, order in enumerate(orders)
        ],
        axis=0,
    )
    np.testing.assert_array_equal(rescaled.to_numpy(), expected)
    assert set(np.unique(rescaled[{C: 1}].to_numpy())) <= set(range(5))


@pytest.mark.parametrize("axis", [C, Y], ids=["wrong-order-count", "no-channel-axis"])
def test_rescale_tensor_rejects_invalid_channel_orders(axis: AxisId):
    tensor = Tensor(np.zeros((2, 4)), dims=(axis, X))
    with pytest.raises(
        ValueError, match="Expected one interpolation order per channel"
    ):
        _ = rescale_tensor(tensor, {X: 2}, order=[0])


def test_rescale_tensor_requires_channel_axis_for_per_channel_ranges():
    tensor = Tensor(np.zeros((2, 4)), dims=(Y, X))
    with pytest.raises(
        ValueError, match="Value range per channel requires a channel axis"
    ):
        _ = rescale_tensor(tensor, {X: 2}, value_range=[(None, 1.0)])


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


def test_rescale_tensor_preserves_batch_multi_index():
    batch = AxisId("batch")
    tensor = Tensor(np.arange(24).reshape(2, 3, 4), dims=(batch, Y, X))
    stacked = tensor.transpose((batch, X), extra_dims="stack", missing_dims="raise")

    rescaled = rescale_tensor(stacked, {X: 2}, order=0)

    index = rescaled.batch_multi_index
    assert index is not None
    assert index.equals(stacked.batch_multi_index)
    np.testing.assert_array_equal(
        rescaled.to_numpy(), np.repeat(stacked.to_numpy(), 2, axis=1)
    )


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


def test_rescale_tensor_rejects_unknown_axis_size(unknown_size_tensor: Tensor):
    with pytest.raises(ValueError, match="Cannot rescale axes .* of unknown size"):
        _ = rescale_tensor(unknown_size_tensor, {X: 2})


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


@pytest.mark.parametrize(
    "tolerance,order,message",
    [
        (-0.01, 2, "Invalid rescale tolerance"),
        (0.05, -1, "Invalid interpolation order"),
        (0.05, 6, "Invalid interpolation order"),
    ],
)
def test_plan_input_rescaling_rejects_invalid_options(
    tolerance: float, order: int, message: str
):
    with pytest.raises(ValueError, match=message):
        _ = plan_input_rescaling(
            _get_model(), _get_sample(), tolerance=tolerance, order=order
        )


def test_rescale_with_legacy_model():
    model = v0_4.ModelDescr.model_construct()
    sample = _get_sample()
    with pytest.raises(
        ValueError, match=r"requires a model description of format version 0\.5"
    ):
        _ = plan_input_rescaling(model, sample, mode="only-inputs")

    plan = plan_input_rescaling(model, sample)
    assert not plan.inputs
    tensor = sample.members[INPUT]
    output = Sample(members={OUTPUT: tensor}, stat={}, id=sample.id)
    rescale_sample_inputs(model, sample, plan)
    rescale_sample_outputs(model, output, plan)
    assert sample.members[INPUT] is tensor
    assert output.members[OUTPUT] is tensor


@pytest.mark.parametrize("include_auxiliary", [True, False], ids=["present", "missing"])
def test_plan_input_rescaling_with_optional_referenced_input(include_auxiliary: bool):
    model = _get_model(step=4)
    auxiliary = MemberId("auxiliary")
    model.inputs = [
        *model.inputs,
        v0_5.InputTensorDescr(
            id=auxiliary,
            optional=True,
            axes=[
                v0_5.ChannelAxis(channel_names=["signal"]),
                v0_5.SpaceInputAxis(
                    id=X,
                    size=v0_5.SizeReference(tensor_id=INPUT, axis_id=X),
                    scale=0.5,
                    unit="micrometer",
                    concatenable=False,
                ),
            ],
        ),
    ]
    sample = _get_sample(shape=(4, 4))
    if include_auxiliary:
        sample.members[auxiliary] = _with_pixel_size(
            Tensor(np.ones((1, 4), dtype=np.float32), dims=(C, X)), 1.0, "µm", axes=(X,)
        )

    plan = plan_input_rescaling(model, sample, mode="only-inputs")

    assert plan.inputs.keys() == sample.members.keys()
    if include_auxiliary:
        assert set(plan.inputs[auxiliary]) == {X}
        assert plan.inputs[auxiliary][X].rescaled_size == 8
        assert plan.inputs[auxiliary][X].valid_size_padding == 0


@pytest.mark.parametrize(
    "model_unit,tensor_unit,message",
    [
        ("micrometer", "ms", "Cannot convert time unit to space unit"),
        (None, "µm", "no unit specified by the model"),
    ],
)
def test_plan_input_rescaling_with_partial_metadata(
    model_unit: SpaceUnit | None, tensor_unit: str, message: str
):
    model = _get_model(step=4)
    y = model.inputs[0].axes[0]
    assert isinstance(y, v0_5.SpaceInputAxis) and y.id == Y
    y.unit = model_unit
    sample = _get_sample(shape=(4, 4), pixel_size=1.02)
    sample.members[INPUT].set_physical_scale_unit({X: "µm", Y: tensor_unit})

    with pytest.raises(ValueError, match=f"'input.y': {message}"):
        _ = plan_input_rescaling(model, sample, mode="only-inputs")

    plan = plan_input_rescaling(model, sample)
    assert set(plan.inputs[INPUT]) == {X}
    assert plan.inputs[INPUT][X].factor == Fraction(2)
    rescale_sample_inputs(model, sample, plan)

    rescaled = sample.members[INPUT]
    assert rescaled.tagged_shape == {Y: 4, X: 8}
    assert rescaled.get_physical_scale() == {Y: 1.02, X: 0.51}
    assert rescaled.get_physical_scale_unit() == {Y: tensor_unit, X: "micrometer"}

    output = Sample(members={OUTPUT: rescaled}, stat={}, id=sample.id)
    rescale_sample_outputs(model, output, plan)
    assert output.members[OUTPUT].tagged_shape == {Y: 4, X: 4}
    assert output.members[OUTPUT].get_physical_scale_unit() == {Y: tensor_unit, X: "µm"}


def test_plan_input_rescaling_with_unknown_axis_size(unknown_size_tensor: Tensor):
    tensor = _with_pixel_size(unknown_size_tensor, 1.0, "µm", axes=(X,))
    sample = Sample(members={INPUT: tensor}, stat={}, id="sample")
    model = _get_model()

    assert not plan_input_rescaling(model, sample).inputs
    with pytest.raises(ValueError, match="'input.x': unknown size"):
        _ = plan_input_rescaling(model, sample, mode="inputs-and-outputs")


def test_rescale_sample_inputs_uses_effective_pixel_size():
    model = _get_model()
    sample = _get_sample(pixel_size=0.185)

    plan = plan_input_rescaling(model, sample)
    rescale_sample_inputs(model, sample, plan)

    assert plan.inputs[INPUT][X].factor == Fraction(10, 27)
    assert sample.members[INPUT].get_physical_scale() == {
        Y: pytest.approx(0.4995),
        X: pytest.approx(0.4995),
    }


def test_rescale_sample_round_trip_for_fixed_time_axis():
    time = AxisId("time")
    model = v0_5.ModelDescr.model_construct(
        inputs=[
            v0_5.InputTensorDescr(
                id=INPUT,
                axes=[v0_5.TimeInputAxis(size=6, scale=0.5, unit="second")],
                pad=v0_5.ConstantPadding(value=99),
            )
        ],
        outputs=[
            v0_5.OutputTensorDescr(
                id=OUTPUT,
                axes=[v0_5.TimeOutputAxis(size=6, scale=0.5, unit="second")],
            )
        ],
    )
    data = np.array([1, 1, 2, 2, 3, 3, 4], dtype=np.float32)
    tensor = _with_pixel_size(Tensor(data, dims=(time,)), 250, "ms", axes=(time,))
    sample = Sample(members={INPUT: tensor}, stat={}, id="sample")
    plan = plan_input_rescaling(model, sample, mode="inputs-and-outputs", order=0)

    rescale_sample_inputs(model, sample, plan)
    rescaled = sample.members[INPUT]
    assert rescaled.padding == {time: PadWidth(0, 2)}
    assert rescaled.get_physical_scale() == {time: 0.5}
    assert rescaled.get_physical_scale_unit() == {time: "second"}
    np.testing.assert_array_equal(rescaled.to_numpy(), [1, 2, 3, 4, 99, 99])

    output = Sample(members={OUTPUT: rescaled}, stat={}, id=sample.id)
    rescale_sample_outputs(model, output, plan)

    restored = output.members[OUTPUT]
    np.testing.assert_array_equal(restored.to_numpy(), data)
    assert restored.get_physical_scale() == {time: pytest.approx(250)}
    assert restored.get_physical_scale_unit() == {time: "ms"}


def test_rescale_sample_outputs_follows_chained_size_references():
    intermediate = MemberId("intermediate")
    outputs = [
        v0_5.OutputTensorDescr(
            id=member,
            axes=[
                v0_5.SpaceOutputAxis(
                    id=X,
                    size=v0_5.SizeReference(tensor_id=reference, axis_id=X),
                    scale=scale,
                    unit="micrometer",
                )
            ],
        )
        for member, reference, scale in [
            (intermediate, INPUT, 1.0),
            (OUTPUT, intermediate, 0.25),
        ]
    ]
    model = _get_model(step=4).model_copy(update={"outputs": outputs})
    sample = _get_sample(shape=(1, 9), pixel_size=250, unit="nm")
    plan = plan_input_rescaling(model, sample, mode="inputs-and-outputs", order=0)

    # Nine input pixels downscale to five, then pad to eight. The output is twice as wide.
    data = np.arange(16, dtype=np.float32)
    output = Sample(members={OUTPUT: Tensor(data, dims=(X,))}, stat={}, id=sample.id)
    rescale_sample_outputs(model, output, plan)

    restored = output.members[OUTPUT]
    np.testing.assert_array_equal(restored.to_numpy(), np.repeat(data[:9], 2))
    assert restored.get_physical_scale() == {X: pytest.approx(125)}
    assert restored.get_physical_scale_unit() == {X: "nm"}


@pytest.mark.parametrize("mode", ["auto", "inputs-and-outputs"])
def test_rescale_sample_outputs_with_unrelated_axis(mode: RescaleMode):
    model = _get_model(step=4)
    descr = model.outputs[0]
    descr.axes = [v0_5.SpaceOutputAxis(id=Y, size=3, unit="micrometer"), descr.axes[1]]
    sample = _get_sample(shape=(4, 4))
    plan = plan_input_rescaling(model, sample, mode=mode)
    tensor = Tensor(np.arange(24, dtype=np.float32).reshape(3, 8), dims=(Y, X))
    tensor.set_physical_scale({Y: 1.0, X: 0.5})
    tensor.set_physical_scale_unit({Y: "micrometer", X: "micrometer"})
    output = Sample(members={OUTPUT: tensor}, stat={}, id=sample.id)

    if mode == "inputs-and-outputs":
        with pytest.raises(
            ValueError, match=r"Output axes 'output\.y'.*does not reference"
        ):
            rescale_sample_outputs(model, output, plan)
    else:
        rescale_sample_outputs(model, output, plan)
        restored = output.members[OUTPUT]
        assert restored.tagged_shape == {Y: 3, X: 4}
        assert restored.get_physical_scale() == {Y: 1.0, X: 1.0}
        assert restored.get_physical_scale_unit() == {Y: "micrometer", X: "µm"}


def test_rescale_sample_outputs_with_unknown_axis_size(unknown_size_tensor: Tensor):
    model = _get_model()
    plan = plan_input_rescaling(model, _get_sample())
    output = Sample(members={OUTPUT: unknown_size_tensor}, stat={}, id="sample")

    rescale_sample_outputs(model, output, plan)

    assert output.members[OUTPUT] is unknown_size_tensor


@pytest.mark.parametrize(
    "has_channels,second_channel,expected",
    [
        (
            True,
            v0_5.NominalOrOrdinalDataDescr(type="uint8", values="instance_ids"),
            [[0, 0, 0, 2, 5, 5, 5, 5], [2, 2, 2, 2, 6, 6, 6, 6]],
        ),
        (
            True,
            v0_5.IntervalOrRatioDataDescr(type="uint8", range=(3, None)),
            [[0, 0, 0, 2, 5, 5, 5, 5], [3, 3, 3, 3, 5, 6, 6, 6]],
        ),
        (
            False,
            v0_5.NominalOrOrdinalDataDescr(type="uint8", values="instance_ids"),
            [0, 0, 0, 0, 8, 8, 8, 8],
        ),
    ],
    ids=["mixed", "continuous", "collapsed"],
)
def test_rescale_sample_outputs_with_per_channel_description(
    has_channels: bool,
    second_channel: v0_5.NominalOrOrdinalDataDescr | v0_5.IntervalOrRatioDataDescr,
    expected: list[list[int]] | list[int],
):
    model = _get_model(step=4)
    descr = model.outputs[0]
    descr.axes = [
        v0_5.ChannelAxis(channel_names=["intensity", "labels"]),
        descr.axes[1],
    ]
    descr.data = [
        v0_5.IntervalOrRatioDataDescr(type="uint8", range=(None, 5)),
        second_channel,
    ]
    sample = _get_sample(shape=(1, 8), pixel_size=0.25)
    plan = plan_input_rescaling(model, sample, order=1)
    data = np.array([[0, 0, 8, 8], [2, 2, 6, 6]], dtype=np.uint8)
    tensor = Tensor(data, dims=(C, X)) if has_channels else Tensor(data[0], dims=(X,))
    output = Sample(members={OUTPUT: tensor}, stat={}, id=sample.id)
    rescale_sample_outputs(model, output, plan)

    restored = output.members[OUTPUT]
    assert restored.dtype == "uint8"
    np.testing.assert_array_equal(restored.to_numpy(), expected)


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


@pytest.mark.parametrize("shape", [(50, 60), (48, 64)], ids=["padded", "aligned"])
def test_rescale_only_inputs(shape: tuple[int, int]):
    sample = _get_sample(shape=shape)
    with _get_pipeline(rescale="only-inputs") as pp:
        output = pp.predict_without_blocking(sample)

    out = output.members[OUTPUT]
    assert out.tagged_shape == {Y: 2 * shape[0], X: 2 * shape[1]}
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
