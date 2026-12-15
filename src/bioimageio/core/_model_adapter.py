from __future__ import annotations

import gc
import threading
import time
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from math import nan
from queue import LifoQueue
from typing import (
    Any,
    Generic,
    Literal,
    NoReturn,
    cast,
)

import dask.array as da
from dask.delayed import Delayed, delayed  # pyright: ignore[reportUnknownVariableType]
from exceptiongroup import ExceptionGroup
from loguru import logger
from numpy.typing import NDArray
from typing_extensions import TypeVar, assert_never

from bioimageio.spec import ValidationSummary
from bioimageio.spec.model import AnyModelDescr, v0_4

from ._sample_serializer import SampleSerializer, SerializedSampleBlockType
from ._utils.type_hints import NestedList, cast_and_assert
from .axis import AxisId, PerAxis
from .common import MemberId, PerMember
from .digest_spec import (
    get_axes_infos,
    get_block_transform,
    get_member_ids,
    get_unstacked_output_dim_orders_for_model,
)
from .sample import Sample
from .tensor import Array, MultiIndex, Tensor, restore_batch_multi_index


class ModelAdapter(ABC):
    """
    Represents model *without* any preprocessing or postprocessing.

    ```
    from bioimageio.core import load_description

    model = load_description(...)

    # option 1:
    adapter = create_model_adapter(model)
    adapter.forward(...)
    adapter.unload()

    # option 2:
    with create_model_adapter(model) as adapter:
        adapter.forward(...)
    ```
    """

    def __init__(
        self,
        model_description: AnyModelDescr,
        devices: Sequence[str] | None,
        computation_mode: Literal["eager", "lazy"] = "lazy",
    ):
        super().__init__()
        self._model_descr = model_description
        self._input_ids = get_member_ids(model_description.inputs)
        self._output_ids = get_member_ids(model_description.outputs)
        self._input_axes = [
            tuple(a.id for a in get_axes_infos(t)) for t in model_description.inputs
        ]
        self._output_axes = [
            tuple(a.id for a in get_axes_infos(t)) for t in model_description.outputs
        ]
        if isinstance(model_description, v0_4.ModelDescr):
            if computation_mode == "lazy":
                warnings.warn(
                    "'lazy' computation mode is not supported for v0.4 model descriptions. Falling back to 'eager' computation mode."
                )
                computation_mode = "eager"

            self._input_is_optional = [False] * len(model_description.inputs)
        else:
            self._input_is_optional = [ipt.optional for ipt in model_description.inputs]

        self.computation_mode: Literal["eager", "lazy"] = computation_mode

        self._devices = devices
        self._loaded = False

    def get_output_shape(
        self,
        input_shape: PerMember[PerAxis[int]],
    ) -> PerMember[PerAxis[int]]:
        if isinstance(self._model_descr, v0_4.ModelDescr):
            output_shapes = {
                MemberId(m): {
                    AxisId(d): s if isinstance(s, int) else -1
                    for d, s in s_per_a.items()
                }
                for m, s_per_a in self._model_descr.get_output_tensor_sizes(
                    {
                        v0_4.TensorName(m): {str(a)[0]: s for a, s in s_per_a.items()}
                        for m, s_per_a in input_shape.items()
                    }
                ).items()
            }
        else:
            output_shapes = self._model_descr.get_output_tensor_sizes(input_shape)
            for member, axes in get_block_transform(self._model_descr).items():
                if (channel_transform := axes.get(AxisId("channel"))) is not None:
                    output_shapes[member][AxisId("channel")] = (
                        channel_transform
                        if isinstance(channel_transform, int)
                        else channel_transform.compute(
                            input_shape[channel_transform.member][
                                channel_transform.axis
                            ]
                        )
                    )

        return {
            m: {d: s if isinstance(s, int) else -1 for d, s in s_per_a.items()}
            for m, s_per_a in output_shapes.items()
        }

    @property
    def model_descr(self) -> AnyModelDescr:
        return self._model_descr

    @property
    def is_loaded(self) -> bool:
        """`True` if the model adapter is loaded and ready for inference."""
        return self._loaded

    @abstractmethod
    def load(self) -> None:
        """Load the model adapter and prepare it for inference."""
        self._loaded = True

    @abstractmethod
    def forward(
        self, inputs: PerMember[Tensor | Array | None]
    ) -> PerMember[Tensor | None]:
        """
        Run forward pass of model to get model predictions

        Args:
            inputs: input tensors for the model, keyed by member id
        """

    @abstractmethod
    def unload(self):
        """Unload model from any devices, freeing their memory.

        Note:
            The model adapter should be considered unusable afterwards.
        """
        self._loaded = False

    def close(self):
        """Close the model adapter, freeing any resources.

        Note:
            The moder adapter should be considered unusable afterwards.
        """
        self.unload()


DeviceType = TypeVar("DeviceType")
ModelType = TypeVar("ModelType")


@dataclass
class _LocalModelAdapterStats:
    forward_calls: dict[str, int] = field(
        default_factory=cast(Callable[[], dict[str, int]], dict)
    )
    """forward calls per device"""
    forward_time: dict[str, float] = field(
        default_factory=cast(Callable[[], dict[str, float]], dict)
    )
    """total forward time per device"""

    def __str__(self) -> str:
        forward_time = ", ".join(
            f"{device}: {time:.2g}" for device, time in self.forward_time.items()
        )
        forward_time_per_call = ", ".join(
            f"{device}: {time / self.forward_calls[device]:.2g}"
            for device, time in self.forward_time.items()
            if device in self.forward_calls
        )
        return (
            f"forward calls: {self.forward_calls}, "
            f"forward time: {forward_time}, "
            f"forward time per call: {forward_time_per_call}"
        )


class ArrayModelAdapter(ModelAdapter, ABC):
    """Model adapter that runs the model on arrays in the axis order of the model description.

    `forward` transposes the input tensors to the described axis order and wraps the
    outputs of `_forward_arrays` as tensors, eagerly or lazily (`computation_mode`).
    """

    def forward(
        self, inputs: PerMember[Tensor | Array | None]
    ) -> PerMember[Tensor | None]:
        """
        Run forward pass of model to get model predictions

        Args:
            inputs: input tensors for the model, keyed by member id
        """

        if not self._loaded:
            raise RuntimeError("Model must be loaded before calling forward()")

        unexpected = [mid for mid in inputs if mid not in self._input_ids]
        if unexpected:
            warnings.warn(f"Got unexpected input tensor IDs: {unexpected}")

        multi_batch_indices: dict[str, MultiIndex] = {}
        input_arrays: list[Array | None] = []
        for in_id, in_order in zip(self._input_ids, self._input_axes):
            if isinstance((a := inputs.get(in_id)), Tensor):
                a = a.transpose(
                    in_order,
                    extra_dims="stack" if a.batch_multi_index is None else "raise",
                )
                if a.batch_multi_index is not None:
                    multi_batch_indices[in_id] = a.batch_multi_index

                a = a.data.data

            input_arrays.append(a)

        logger.trace(
            "NN input shapes: {}",
            [a.shape if a is not None else None for a in input_arrays],
        )

        if self.computation_mode == "eager":
            output_arrays = self._forward_arrays(*input_arrays)
            logger.trace(
                "NN output shapes: {}",
                [a.shape if a is not None else None for a in output_arrays],
            )
            if len(output_arrays) > len(self._output_ids):
                warnings.warn(
                    f"Model produced more outputs ({len(output_arrays)}) than specified in the model description ({len(self._output_ids)}). Extra outputs will be ignored."
                )
            output_arrays = output_arrays[: len(self._output_ids)]

            output_tensors = [
                None if a is None else Tensor(a, dims=d)
                for a, d in zip(output_arrays, self._output_axes)
            ]
            outputs = {
                tid: out
                for tid, out in zip(
                    self._output_ids,
                    output_tensors,
                )
                if out is not None
            }
        elif self.computation_mode == "lazy":
            deferred_inputs = [
                cast_and_assert(
                    Delayed,
                    delayed(a),
                )
                if isinstance(a, da.Array)
                else a
                for a in input_arrays
            ]

            output_arrays = cast(
                Sequence[Delayed | None],
                delayed(
                    self._forward_arrays,
                    pure=False,
                    nout=len(self._output_ids),
                )(*deferred_inputs),
            )

            in_shape = {
                m: {d: int(s) for d, s in zip(dims, a.shape)}
                for m, a, dims in zip(self._input_ids, input_arrays, self._input_axes)
                if a is not None
            }
            out_shape = self.get_output_shape(in_shape)
            outputs = {
                m: Tensor(
                    da.from_delayed(
                        a,
                        shape=[
                            nan if (size := out_shape[m][d]) == -1 else size
                            for d in dims
                        ],
                        dtype=dtype,
                    ),
                    dims=dims,
                )
                for m, a, dims, dtype in zip(
                    self._output_ids,
                    output_arrays,
                    self._output_axes,
                    [out.dtype for out in self._model_descr.outputs],
                )
                if a is not None
            }
        else:
            assert_never(self.computation_mode)

        if multi_batch_indices:
            outputs = restore_batch_multi_index(multi_batch_indices.values(), outputs)
            # Reorder unstacked output dims to match the order of the unstacked input dims, if possible
            unstacked_output_dim_orders = get_unstacked_output_dim_orders_for_model(
                self._model_descr,
                {
                    m: in_tensor.dims
                    for m, in_tensor in inputs.items()
                    if isinstance(in_tensor, Tensor)
                },
                stacked_output_dims={
                    m: [
                        AxisId(name)
                        for name in out.batch_multi_index.names
                        if name is not None
                    ]
                    for m, out in outputs.items()
                    if out.batch_multi_index is not None
                },
            )
            outputs = {
                m: out.transpose(unstacked_output_dim_orders[m])
                for m, out in outputs.items()
            }

        return outputs

    @abstractmethod
    def _forward_arrays(
        self, *input_arrays: Array | None
    ) -> list[NDArray[Any] | None] | tuple[NDArray[Any] | None, ...]:
        """Run the model on input arrays in the axis order of the model description.

        Note:
            Called at compute time in 'lazy' computation mode.
        """


class LocalModelAdapter(ArrayModelAdapter, Generic[DeviceType, ModelType]):
    def __init__(
        self,
        model_description: AnyModelDescr,
        devices: Sequence[str] | None,
        computation_mode: Literal["eager", "lazy"] = "lazy",
    ):
        super().__init__(model_description, devices, computation_mode)
        self._stats = _LocalModelAdapterStats()

    def load(self) -> None:
        devices = self._devices
        self._model_queue: LifoQueue[tuple[DeviceType, ModelType]] = LifoQueue()
        parsed_devices = self._parse_devices(devices)
        assert parsed_devices
        # prioritize devices by order specified by user
        device_exceptions: dict[str, Exception] = {}
        self._initialized_devices: list[str] = []
        for d in parsed_devices[::-1]:
            try:
                model = self._init_model_on_device(d)
            except Exception as e:
                device_exceptions[str(d)] = e
            else:
                self._model_queue.put((d, model))
                self._initialized_devices.insert(0, str(d))

        if self._model_queue.empty():
            if len(device_exceptions) == 1:
                raise next(iter(device_exceptions.values()))
            else:
                raise ExceptionGroup(
                    "Failed to initialize model on any of the requested devices.",
                    list(device_exceptions.values())[::-1],
                )

        if device_exceptions:
            logger.warning(
                "Failed to initialize model on some of the requested devices. Successfully initialized on {}, but got the following errors for other devices: {}",
                self._initialized_devices,
                device_exceptions,
            )

        super().load()

    @abstractmethod
    def _parse_devices(self, devices: Sequence[str] | None) -> Sequence[DeviceType]:
        """Parse devices

        Note:
            - May not return an empty sequence.
            - The order of devices in the returned sequence determines the priority of device usage in the forward pass.
              First devices has highgest priority, last device has lowest priority.
        """

    @abstractmethod
    def _init_model_on_device(self, device: DeviceType) -> ModelType: ...

    def _forward_arrays(self, *input_arrays: Array | None):
        if not self._loaded:
            raise RuntimeError(
                "Cannot compute model outputs because the model adapter is unloaded. "
                + "Compute lazy outputs inside the prediction pipeline context "
                + "(`with pred_pipe as pp:`), before the model is unloaded."
            )
        device, model = self._model_queue.get()
        self._stats.forward_calls[str(device)] = (
            self._stats.forward_calls.get(str(device), 0) + 1
        )
        start = time.perf_counter()
        try:
            return self._forward_impl(
                device,
                model,
                [
                    cast(NDArray[Any], a.compute()) if isinstance(a, da.Array) else a
                    for a in input_arrays
                ],
            )
        finally:
            self._stats.forward_time[str(device)] = self._stats.forward_time.get(
                str(device), 0.0
            ) + (time.perf_counter() - start)
            self._model_queue.put((device, model))

    @abstractmethod
    def _forward_impl(
        self,
        device: DeviceType,
        model: ModelType,
        input_arrays: Sequence[NDArray[Any] | None],
    ) -> list[NDArray[Any] | None] | tuple[NDArray[Any] | None, ...]:
        """framework specific forward implementation"""

    def unload(self):
        if not self.is_loaded:
            return

        logger.info("model adapter stats: {}", self._stats)
        for _ in range(len(self._initialized_devices)):
            device, model = self._model_queue.get()
            try:
                self._cleanup_pre_model_deletion(device, model)
            except Exception as e:
                logger.warning(
                    "Got error during pre-deletion cleanup on device {}: {}", device, e
                )
            finally:
                del model
            try:
                self._cleanup_post_model_deletion(device)
            except Exception as e:
                logger.warning(
                    "Got error during post-deletion cleanup on device {}: {}", device, e
                )

        # TODO: Investigate consolidating this collection with the per-device calls
        # in PyTorch and TorchScript. Verify memory release and CUDA cache ordering.
        _ = gc.collect()  # deallocate memory
        super().unload()

    @abstractmethod
    def _cleanup_pre_model_deletion(self, device: DeviceType, model: ModelType) -> None:
        """Clean up before model reference deletion"""

    @abstractmethod
    def _cleanup_post_model_deletion(self, device: DeviceType) -> None:
        """Clean up after model reference deletion"""


class FallbackModelAdapter(ArrayModelAdapter):
    """Model adapter that falls back to other weight formats if one fails.

    Holds one model adapter per weight format in a list, in order of priority.
    The first adapter in the list is used. If it fails to load or to compute a
    forward pass, it is moved to the end of the list and the forward pass is retried
    with the next one. Only if all adapters fail, an `ExceptionGroup` with all errors
    is raised. A failing adapter is unloaded to free its resources.

    Note:
        - Errors are caught at compute time, so in 'lazy' computation mode a failing
          weight format is only detected when the outputs are computed.
        - An error that is not specific to a weight format (e.g. invalid inputs)
          is retried with every weight format before it is raised.
    """

    def __init__(
        self,
        model_description: AnyModelDescr,
        adapters: Mapping[str, ArrayModelAdapter],
        *,
        devices: Sequence[str] | None = None,
        computation_mode: Literal["eager", "lazy"] = "lazy",
    ):
        """
        Args:
            model_description: The model description all **adapters** were created for.
            adapters: Model adapters per weight format, in order of priority.
            devices: The devices the **adapters** were created for (informative only).
            computation_mode: Computation mode of this fallback adapter (the
                computation mode of the **adapters** is ignored).
        """
        if not adapters:
            raise ValueError("Expected at least one model adapter.")

        super().__init__(model_description, devices, computation_mode)
        self._adapters: list[tuple[str, ArrayModelAdapter]] = list(adapters.items())
        self._in_flight: dict[int, int] = {}  # forward calls per adapter (by id)
        self._lock = threading.Lock()

    @property
    def weight_formats(self) -> tuple[str, ...]:
        """The weight formats in their current order of priority."""
        return tuple(wf for wf, _ in self._adapters)

    @property
    def adapters(self) -> tuple[ArrayModelAdapter, ...]:
        """The model adapters in their current order of priority."""
        return tuple(a for _, a in self._adapters)

    def load(self) -> None:
        with self._lock:
            errors: list[Exception] = []
            for _ in range(len(self._adapters)):
                try:
                    _ = self._get_loaded_first_adapter()
                except Exception as e:
                    errors.append(e)
                else:
                    break
            else:
                self._raise_all_failed(errors, "load")

        super().load()

    def _get_loaded_first_adapter(self) -> tuple[str, ArrayModelAdapter]:
        """Load the first adapter if needed; demote it if loading fails.

        Note: Call while holding `self._lock`."""
        wf, adapter = self._adapters[0]
        if not adapter.is_loaded:
            try:
                adapter.load()
            except Exception as e:
                self._demote(adapter, wf, e, "load")
                raise

        return wf, adapter

    def _demote(
        self,
        adapter: ArrayModelAdapter,
        weight_format: str,
        error: Exception,
        action: Literal["load", "forward"],
    ) -> None:
        """Move **adapter** to the end of the list (if it is still the first) and unload it
        (if no other forward pass is using it).

        Note: Call while holding `self._lock`."""
        if self._adapters[0][1] is adapter:
            _ = self._adapters.pop(0)
            self._adapters.append((weight_format, adapter))
            if len(self._adapters) > 1:
                logger.warning(
                    "Model adapter for '{}' weights failed to {} ({}: {}). Falling back to '{}' weights.",
                    weight_format,
                    action,
                    type(error).__name__,
                    error,
                    self._adapters[0][0],
                )

        self._unload_if_unused(adapter)

    def _unload_if_unused(self, adapter: ArrayModelAdapter) -> None:
        """Unload **adapter** if it is loaded, not first and not in use.

        Note: Call while holding `self._lock`."""
        if (
            adapter.is_loaded
            and self._adapters[0][1] is not adapter
            and not self._in_flight.get(id(adapter))
        ):
            try:
                adapter.unload()
            except Exception as e:
                logger.warning("Failed to unload model adapter: {}", e)

    def _forward_arrays(self, *input_arrays: Array | None):
        if not self._loaded:
            raise RuntimeError(
                "Cannot compute model outputs because the model adapter is unloaded. "
                + "Compute lazy outputs inside the prediction pipeline context "
                + "(`with pred_pipe as pp:`), before the model is unloaded."
            )

        # compute (lazy) inputs once, so that errors upstream are not attributed to any adapter
        input_arrays = tuple(
            cast(NDArray[Any], a.compute()) if isinstance(a, da.Array) else a
            for a in input_arrays
        )

        errors: list[Exception] = []
        for _ in range(len(self._adapters)):
            with self._lock:
                try:
                    wf, adapter = self._get_loaded_first_adapter()
                except Exception as e:
                    errors.append(e)
                    continue

                self._in_flight[id(adapter)] = self._in_flight.get(id(adapter), 0) + 1

            try:
                return adapter._forward_arrays(*input_arrays)
            except Exception as e:
                errors.append(e)
                with self._lock:
                    self._demote(adapter, wf, e, "forward")
            finally:
                with self._lock:
                    self._in_flight[id(adapter)] -= 1
                    self._unload_if_unused(adapter)

        self._raise_all_failed(errors, "forward")

    def _raise_all_failed(
        self, errors: list[Exception], action: Literal["load", "forward"]
    ) -> NoReturn:
        if len(errors) == 1:
            raise errors[0]

        raise ExceptionGroup(
            f"Model adapters for all weight formats ({', '.join(self.weight_formats)}) failed to {action}.",
            errors,
        )

    def unload(self):
        with self._lock:
            for _, adapter in self._adapters:
                if adapter.is_loaded:
                    adapter.unload()

        super().unload()


class RemoteModelAdapter(ModelAdapter, ABC, Generic[SerializedSampleBlockType]):
    """Model adapter to use a remote service for model inference."""

    def __init__(
        self,
        model_description: AnyModelDescr,
        server: str,
        sample_serializer: SampleSerializer[SerializedSampleBlockType],
    ):
        super().__init__(model_description, devices=None)
        self._server = server
        self._serializer = sample_serializer

    @property
    def server(self) -> str:
        return self._server

    def forward(
        self, inputs: PerMember[Tensor | Array | None]
    ) -> PerMember[Tensor | None]:
        input_dims = dict(zip(self._input_ids, self._input_axes))
        serialized_input = self._serializer.serialize_sample(
            Sample(
                members={
                    k: v if isinstance(v, Tensor) else Tensor(v, dims=input_dims[k])
                    for k, v in inputs.items()
                    if v is not None
                },
                stat={},
                id=None,
            )
        )
        serialized_output = self._forward_impl(serialized_input)
        output = self._serializer.deserialize_sample(serialized_output).members
        return output

    @abstractmethod
    def _forward_impl(
        self, serialized_input_sample: NestedList[SerializedSampleBlockType]
    ) -> NestedList[SerializedSampleBlockType]: ...

    @abstractmethod
    def test(self) -> ValidationSummary | None:
        """Run the bioimageio model test."""
