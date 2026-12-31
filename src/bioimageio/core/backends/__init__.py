from __future__ import annotations

from collections.abc import Sequence

from exceptiongroup import ExceptionGroup
from loguru import logger
from typing_extensions import assert_never

from bioimageio.spec.model import v0_4, v0_5

from .._model_adapter import ArrayModelAdapter, FallbackModelAdapter
from ..common import SupportedWeightsFormat


class TorchscriptUnavailableError(RuntimeError):
    """The installed PyTorch does not provide the requested TorchScript operation."""


# Known weight formats in order of priority
# First match wins
DEFAULT_WEIGHT_FORMAT_PRIORITY_ORDER: tuple[SupportedWeightsFormat, ...] = (
    "pytorch_state_dict",
    "pytorch_export",
    "tensorflow_saved_model_bundle",
    "torchscript",
    "onnx",
    "keras_v3",
    "keras_hdf5",
)


def create_model_adapter(
    model_description: v0_4.ModelDescr | v0_5.ModelDescr,
    *,
    devices: Sequence[str] | None = None,
    weight_format_priority_order: Sequence[SupportedWeightsFormat] | None = None,
) -> ArrayModelAdapter:
    """Creates model adapter for `model_descritption`

    Creates a model adapter for each weight format in **weight_format_priority_order**
    that is present and can be created in this environment.
    If more than one could be created, they are combined in a `FallbackModelAdapter`,
    which uses the first one and falls back to the next one(s) if it fails to load or
    to compute a forward pass.
    """
    if not isinstance(model_description, (v0_4.ModelDescr, v0_5.ModelDescr)):
        raise TypeError(
            f"expected v0_4.ModelDescr or v0_5.ModelDescr, but got {type(model_description)}"
        )

    weights = model_description.weights
    errors: list[Exception] = []
    adapters: dict[str, ArrayModelAdapter] = {}
    weight_format_priority_order = (
        DEFAULT_WEIGHT_FORMAT_PRIORITY_ORDER
        if weight_format_priority_order is None
        else weight_format_priority_order
    )
    # limit weight formats to the ones present
    weight_format_priority_order_present: Sequence[SupportedWeightsFormat] = [
        w for w in weight_format_priority_order if getattr(weights, w, None) is not None
    ]
    if not weight_format_priority_order_present:
        raise ValueError(
            f"None of the specified weight formats ({weight_format_priority_order}) is present ({weight_format_priority_order_present})"
        )

    for wf in weight_format_priority_order_present:
        try:
            adapters[wf] = _create_weight_format_adapter(
                model_description, wf, devices=devices
            )
        except Exception as e:
            errors.append(e)

    if len(adapters) == 1:
        return next(iter(adapters.values()))
    elif adapters:
        if errors:
            logger.info(
                "Could not create model adapters for all present weight formats: {}",
                errors,
            )
        return FallbackModelAdapter(model_description, adapters, devices=devices)

    assert errors
    if len(errors) == 1:
        raise errors[0]

    else:
        msg = (
            "None of the weight format specific model adapters could be created"
            + " in this environment."
        )
        raise ExceptionGroup(msg, errors)


def _create_weight_format_adapter(
    model_description: v0_4.ModelDescr | v0_5.ModelDescr,
    wf: SupportedWeightsFormat,
    *,
    devices: Sequence[str] | None,
) -> ArrayModelAdapter:
    weights = model_description.weights
    if wf == "pytorch_state_dict":
        assert weights.pytorch_state_dict is not None
        from .pytorch_backend import PytorchModelAdapter

        return PytorchModelAdapter(model_description, devices=devices)
    elif wf == "pytorch_export":
        assert isinstance(model_description, v0_5.ModelDescr)
        assert model_description.weights.pytorch_export is not None
        from .pytorch_export_backend import PytorchExportModelAdapter

        return PytorchExportModelAdapter(model_description, devices=devices)
    elif wf == "tensorflow_saved_model_bundle":
        assert weights.tensorflow_saved_model_bundle is not None
        from .tensorflow_backend import create_tf_model_adapter

        return create_tf_model_adapter(model_description, devices=devices)
    elif wf == "onnx":
        assert weights.onnx is not None
        from .onnx_backend import ONNXModelAdapter

        return ONNXModelAdapter(model_description, devices=devices)
    elif wf == "torchscript":
        assert weights.torchscript is not None
        from .torchscript_backend import TorchscriptModelAdapter

        return TorchscriptModelAdapter(model_description, devices=devices)
    elif wf == "keras_hdf5":
        assert weights.keras_hdf5 is not None
        # keras can either be installed as a separate package or used as part of tensorflow
        # we try to first import the keras model adapter using the separate package and,
        # if it is not available, try to load the one using tf
        try:
            from .keras_backend import KerasModelAdapter
        except Exception:
            from .tensorflow_backend import KerasModelAdapter

        return KerasModelAdapter(model_description, devices=devices)
    elif wf == "keras_v3":
        assert not isinstance(weights, v0_4.WeightsDescr), (
            "keras_v3 weights not supported for v0.4 specs"
        )
        assert weights.keras_v3 is not None
        from .keras_backend import KerasModelAdapter

        return KerasModelAdapter(model_description, devices=devices)
    else:
        assert_never(wf)
