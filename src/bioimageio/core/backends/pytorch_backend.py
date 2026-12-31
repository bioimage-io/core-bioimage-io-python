from __future__ import annotations

import gc
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from io import BytesIO, TextIOWrapper
from pathlib import Path
from typing import Any, Literal

import torch
from loguru import logger
from numpy.typing import NDArray
from torch import nn
from typing_extensions import Protocol, Self, assert_never, runtime_checkable

from bioimageio.spec._internal.version_type import Version
from bioimageio.spec.common import BytesReader, ZipPath
from bioimageio.spec.model import AnyModelDescr, v0_4, v0_5
from bioimageio.spec.utils import download

from .._model_adapter import LocalModelAdapter
from .._utils.type_guards import is_list, is_ndarray, is_tuple
from .._utils.type_hints import cast_and_assert
from ..digest_spec import import_callable


@runtime_checkable
class TorchNNModuleLike(Protocol):
    @abstractmethod
    def load_state_dict(
        self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False
    ) -> Self: ...

    @abstractmethod
    def to(
        self,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        non_blocking: bool = False,
    ) -> Self: ...

    @abstractmethod
    def forward(
        self, *input: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor]: ...

    def eval(self) -> Self:
        """Set model to eval mode"""
        return self


class TorchModelAdapter(LocalModelAdapter[torch.device, nn.Module]):
    def __init__(
        self,
        model_description: AnyModelDescr,
        mode: Literal["eval", "train"] = "eval",
        devices: Sequence[str] | None = None,
    ):
        self._mode: Literal["eval", "train"] = mode
        super().__init__(model_description=model_description, devices=devices)

    def _parse_devices(self, devices: Sequence[str] | None) -> Sequence[torch.device]:
        return get_devices(devices)

    def _forward_impl(
        self,
        device: torch.device,
        model: nn.Module,
        input_arrays: Sequence[NDArray[Any] | None],
    ) -> list[NDArray[Any] | None]:
        tensors = [
            None if a is None else torch.from_numpy(a).to(device) for a in input_arrays
        ]

        if self._mode == "eval":
            ctxt = torch.no_grad
        elif self._mode == "train":
            ctxt = nullcontext
        else:
            assert_never(self._mode)

        with ctxt():
            model_out = model(*tensors)

        if is_tuple(model_out) or is_list(model_out):
            model_out_seq = model_out
        else:
            model_out_seq = model_out = [model_out]

        result: list[NDArray[Any] | None] = []
        for i, r in enumerate(model_out_seq):
            if r is None:
                result.append(None)
            elif isinstance(r, torch.Tensor):
                r_np: NDArray[Any] = r.detach().cpu().numpy()
                result.append(r_np)
            elif is_ndarray(r):
                result.append(r)
            else:
                raise TypeError(f"Model output[{i}] has unexpected type {type(r)}.")

        return result

    def _cleanup_pre_model_deletion(
        self, device: torch.device, model: nn.Module
    ) -> None:
        return

    def _cleanup_post_model_deletion(self, device: torch.device) -> None:
        _ = gc.collect()  # deallocate memory
        if device.type == "cuda":
            torch.cuda.empty_cache()  # release reserved memory


class PytorchModelAdapter(TorchModelAdapter):
    def __init__(
        self,
        model_description: AnyModelDescr,
        mode: Literal["eval", "train"] = "eval",
        devices: Sequence[str] | None = None,
    ):
        weights = model_description.weights.pytorch_state_dict
        if weights is None:
            raise ValueError("No `pytorch_state_dict` weights found")

        self._weights = weights
        super().__init__(model_description, mode=mode, devices=devices)

    def _init_model_on_device(self, device: torch.device) -> nn.Module:
        model = load_torch_model(self._weights, load_state=True, devices=[device])

        if self._mode == "eval":
            model = model.eval()
        elif self._mode == "train":
            model = model.train()
        else:
            assert_never(self._mode)

        return model


def load_torch_model(
    weight_spec: v0_4.PytorchStateDictWeightsDescr | v0_5.PytorchStateDictWeightsDescr,
    *,
    load_state: bool = True,
    devices: Sequence[str | torch.device] | None = None,
) -> nn.Module:
    custom_callable = import_callable(
        weight_spec.architecture,
        sha256=(
            weight_spec.architecture_sha256
            if isinstance(weight_spec, v0_4.PytorchStateDictWeightsDescr)
            else weight_spec.sha256
        ),
    )
    model_kwargs = (
        weight_spec.kwargs
        if isinstance(weight_spec, v0_4.PytorchStateDictWeightsDescr)
        else weight_spec.architecture.kwargs
    )
    torch_model = custom_callable(**model_kwargs)

    if not isinstance(torch_model, nn.Module):
        if isinstance(
            weight_spec.architecture,
            (v0_4.CallableFromFile, v0_4.CallableFromDepencency),
        ):
            callable_name = weight_spec.architecture.callable_name
        else:
            callable_name = weight_spec.architecture.callable

        raise TypeError(f"Calling {callable_name} did not return a torch.nn.Module.")

    if load_state or devices:
        use_devices = get_devices(devices)
        torch_model = torch_model.to(use_devices[0])
        if load_state:
            torch_model = load_torch_state_dict(
                torch_model,
                path=download(weight_spec),
                devices=use_devices,
                strict=weight_spec.strict
                if isinstance(weight_spec, v0_5.PytorchStateDictWeightsDescr)
                else True,
            )
    return torch_model


def load_torch_state_dict(
    model: nn.Module,
    path: Path | ZipPath | BytesReader,
    devices: Sequence[torch.device],
    strict: bool = True,
) -> nn.Module:
    model = model.to(devices[0])
    if path.suffix == ".safetensors":
        if isinstance(path, Path):
            from safetensors.torch import load_file  # pyright: ignore[reportUnknownVariableType]

            state = load_file(path, device=str(devices[0]))
        elif isinstance(path, (ZipPath, BytesReader)):
            from safetensors.torch import load

            if isinstance(path, ZipPath):
                data = cast_and_assert(bytes, path.read_bytes())
            else:
                data = path.read()

            state = {k: v.to(devices[0]) for k, v in load(data).items()}
        else:
            assert_never(path)

    else:
        if isinstance(path, (Path, ZipPath)):
            ctxt = path.open("rb")
        elif isinstance(path, BytesReader):
            ctxt = nullcontext(BytesIO(path.read()))
        else:
            assert_never(path)

        with ctxt as f:
            assert not isinstance(f, TextIOWrapper)
            if Version(str(torch.__version__)) < Version("1.13"):
                state = torch.load(f, map_location=devices[0])
            else:
                try:
                    state = torch.load(f, map_location=devices[0], weights_only=True)
                except Exception as e:
                    msg = (
                        f"Failed to load weights with `weights_only=True`: {e}\n\n"
                        + "This usually means the weights file contains non-tensor objects"
                        + " (e.g. numpy arrays, custom classes, or nested dicts with"
                        + " metadata). The BioImage.IO spec requires a pure state dict —"
                        + " an OrderedDict mapping parameter names to tensors only.\n\n"
                        + "To fix this, extract only the state dict from your checkpoint:\n\n"
                        + "    import torch\n"
                        + "    checkpoint = torch.load('original.pth', weights_only=False)\n"
                        + "    # Inspect keys, e.g.: checkpoint.keys()"
                        + " -> dict_keys(['model', 'optimizer', ...])\n"
                        + "    torch.save(checkpoint['model'], 'weights.pt')\n\n"
                        + "Then reference 'weights.pt' in your bioimageio.yaml."
                    )
                    raise ValueError(msg) from e

    incompatible = model.load_state_dict(state, strict=strict)
    if (
        isinstance(incompatible, tuple)
        and hasattr(incompatible, "missing_keys")
        and hasattr(incompatible, "unexpected_keys")
    ):
        if incompatible.missing_keys:
            logger.warning("Missing state dict keys: {}", incompatible.missing_keys)

        if hasattr(incompatible, "unexpected_keys") and incompatible.unexpected_keys:
            logger.warning(
                "Unexpected state dict keys: {}", incompatible.unexpected_keys
            )
    else:
        logger.warning(
            "`model.load_state_dict()` unexpectedly returned: {} "
            + "(expected named tuple with `missing_keys` and `unexpected_keys` attributes)",
            (s[:20] + "..." if len(s := str(incompatible)) > 20 else s),
        )

    return model


def get_devices(
    devices: Sequence[torch.device | str] | None = None,
) -> list[torch.device]:
    if not devices:
        if torch.cuda.is_available():
            torch_devices = [
                torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())
            ]
        elif torch.backends.mps.is_available():
            torch_devices = [torch.device("mps")]
        else:
            try:
                if (
                    torch.accelerator.is_available()
                    and (current_accelerator := torch.accelerator.current_accelerator())
                    is not None
                ):
                    torch_devices = [current_accelerator]
                else:
                    torch_devices = [torch.device("cpu")]
            except Exception:
                torch_devices = [torch.device("cpu")]
    else:
        torch_devices = [torch.device(d) for d in devices]

    return torch_devices
