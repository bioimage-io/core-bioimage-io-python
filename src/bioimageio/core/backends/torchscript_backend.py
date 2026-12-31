# pyright: reportUnknownVariableType=false
from __future__ import annotations

import gc
from collections.abc import Callable, Sequence
from typing import Any, Literal

import torch
from loguru import logger
from numpy.typing import NDArray

from bioimageio.spec.model import v0_4, v0_5

from .._model_adapter import LocalModelAdapter
from .._utils.type_guards import is_list, is_tuple
from . import TorchscriptUnavailableError
from .pytorch_backend import get_devices


def get_torchscript_api(
    name: Literal["load", "save", "script", "trace"],
) -> Callable[..., Any]:
    api = getattr(getattr(torch, "jit", None), name, None)
    if not callable(api):
        raise TorchscriptUnavailableError(
            f"TorchScript requires torch.jit.{name}, which is unavailable in PyTorch "
            + f"{torch.__version__}. Use PyTorch <2.16 for TorchScript weights, "
            + "or use PyTorch Export or ONNX weights."
        )

    return api


class TorchscriptModelAdapter(LocalModelAdapter[torch.device, Any]):
    def __init__(
        self,
        model_description: v0_4.ModelDescr | v0_5.ModelDescr,
        devices: Sequence[str] | None = None,
    ):
        if model_description.weights.torchscript is None:
            raise ValueError(
                f"No torchscript weights found for model {model_description.name}"
            )

        self._weight_descr = model_description.weights.torchscript
        self._load_torchscript = get_torchscript_api("load")
        super().__init__(model_description=model_description, devices=devices)

    def _parse_devices(self, devices: Sequence[str] | None) -> Sequence[torch.device]:
        return get_devices(devices)

    def _init_model_on_device(self, device: torch.device) -> Any:
        reader = self._weight_descr.get_reader()
        try:
            model = self._load_torchscript(reader, map_location=device)
        except TypeError as e:
            if (
                device.type != "mps"
                or "MPS framework doesn't support float64" not in str(e)
            ):
                raise

            # Direct loading also moves graph constants. Loading on CPU first lets
            # scalar constants stay on CPU when the parameters and buffers move to MPS.
            _ = reader.seek(0)
            model = self._load_torchscript(reader, map_location="cpu").to(device)

        try:
            model.eval()
        except Exception as e:
            logger.warning(
                f"Failed to set model to evaluation mode for torchscript model on {device}: {e}"
            )
        return model

    def _forward_impl(
        self,
        device: torch.device,
        model: Any,
        input_arrays: Sequence[NDArray[Any] | None],
    ) -> list[NDArray[Any] | None]:
        with torch.no_grad():
            torch_tensor = [
                None if a is None else torch.from_numpy(a).to(device)
                for a in input_arrays
            ]
            output: Any = model.forward(*torch_tensor)
            if is_list(output) or is_tuple(output):
                output_seq: Sequence[Any] = output
            else:
                output_seq = [output]

            return [
                (
                    None
                    if r is None
                    else r.cpu().numpy()
                    if isinstance(r, torch.Tensor)
                    else r
                )
                for r in output_seq
            ]

    def _cleanup_pre_model_deletion(self, device: torch.device, model: Any) -> None:
        return

    def _cleanup_post_model_deletion(self, device: torch.device) -> None:
        _ = gc.collect()  # deallocate memory
        if device.type == "cuda":
            torch.cuda.empty_cache()  # release reserved memory
