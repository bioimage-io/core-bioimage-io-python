from __future__ import annotations

from collections.abc import Sequence
from io import BufferedIOBase
from typing import IO, TYPE_CHECKING, cast

import torch

from bioimageio.spec.common import BytesReader
from bioimageio.spec.model.v0_5 import ModelDescr, PytorchExportWeightsDescr

from .pytorch_backend import TorchModelAdapter

if TYPE_CHECKING:
    from torch.export import ExportedProgram


class _ArchiveReader(BufferedIOBase):
    # torch.export.load requires an IOBase even for readable, seekable sources.
    def __init__(self, reader: BytesReader):
        super().__init__()
        self._reader = reader

    def read(self, size: int | None = -1, /) -> bytes:
        return self._reader.read(-1 if size is None else size)

    def seek(self, offset: int, whence: int = 0, /) -> int:
        return self._reader.seek(offset, whence)

    def tell(self) -> int:
        return self._reader.tell()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True


def load_pytorch_export(
    weights: PytorchExportWeightsDescr, device: torch.device
) -> ExportedProgram:
    from torch.export import load

    with _ArchiveReader(weights.get_reader()) as reader:
        try:
            program = load(cast(IO[bytes], reader))
        except Exception as exc:
            raise RuntimeError(
                f"Could not load {weights.source} (exported with PyTorch "
                + f"{weights.pytorch_version}, installed {torch.__version__}). "
                + f"Use the exporter version to reproduce the model. {exc}"
            ) from exc

    if device.type != "cpu":
        from torch.export.passes import move_to_device_pass

        program = move_to_device_pass(program, device)

    return program


class PytorchExportModelAdapter(TorchModelAdapter):
    def __init__(
        self, model_description: ModelDescr, devices: Sequence[str] | None = None
    ):
        if model_description.weights.pytorch_export is None:
            raise ValueError("No `pytorch_export` weights found")

        if not hasattr(torch, "export") or not hasattr(torch.export, "load"):
            raise RuntimeError("PyTorch Export weights require torch.export.load.")

        self._weights = model_description.weights.pytorch_export
        super().__init__(model_description, devices=devices)

    def _init_model_on_device(self, device: torch.device) -> torch.nn.Module:
        return load_pytorch_export(self._weights, device).module()
