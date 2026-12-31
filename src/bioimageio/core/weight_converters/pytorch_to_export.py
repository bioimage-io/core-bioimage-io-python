from __future__ import annotations

from fractions import Fraction
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.export import Dim, ShapesCollection

from bioimageio.spec.model.v0_5 import (
    AxisId,
    BatchAxis,
    InputAxis,
    ModelDescr,
    ParameterizedSize,
    PytorchExportWeightsDescr,
    SizeReference,
    TensorId,
    Version,
)

from .. import __version__
from ..backends.pytorch_backend import load_torch_model
from ._utils_torch_onnx import get_torch_sample_inputs


def _export_inputs(model_descr: ModelDescr, examples: tuple[torch.Tensor, ...]):
    batch = Dim("batch", min=1)
    batch_size = 2
    axes: dict[tuple[TensorId, AxisId], InputAxis] = {
        (spec.id, axis.id): axis for spec in model_descr.inputs for axis in spec.axes
    }
    dimensions: dict[tuple[TensorId, AxisId], tuple[Dim, int, int]] = {}
    parameterized_axes: dict[Dim, tuple[TensorId, AxisId]] = {}
    ns: dict[tuple[TensorId, AxisId], int] = {}
    for arg_index, (spec, example) in enumerate(zip(model_descr.inputs, examples)):
        for i, axis in enumerate(spec.axes):
            key = (spec.id, axis.id)
            if isinstance(axis, BatchAxis) and axis.size is None:
                dimensions[key] = (batch, 1, 0)
                batch_size = max(batch_size, example.shape[i])
            elif isinstance(axis.size, ParameterizedSize):
                size = axis.size
                minimum, offset = divmod(size.min, size.step)
                dim = Dim(f"{spec.id}_{axis.id}_{arg_index}", min=minimum)
                dimensions[key] = (dim, size.step, offset)
                parameterized_axes[dim] = key
                # Export specializes example dimensions of 0 or 1, including
                # the symbol underlying a derived dimension.
                ns[key] = max(size.get_n(example.shape[i]), 2 - minimum)

    for index, (key, axis) in enumerate(axes.items()):
        if not isinstance(axis.size, SizeReference):
            continue
        ref_key = (axis.size.tensor_id, axis.size.axis_id)
        if ref_key not in dimensions:
            continue

        dim, step, offset = dimensions[ref_key]
        ratio = Fraction(axes[ref_key].scale) / Fraction(axis.scale)
        scaled_step = ratio * step
        if scaled_step.denominator != 1:
            # A rounded scale is not affine over all allowed sizes.
            dimensions[key] = (Dim(f"{key[0]}_{key[1]}_ref_{index}", min=1), 1, 0)
        else:
            step = int(scaled_step)
            offset = floor(ratio * offset) + axis.size.offset
            dimensions[key] = (dim, step, offset)
            if dim in parameterized_axes:
                root = parameterized_axes[dim]
                min_root = ceil(Fraction(2 - offset, step))
                ns[root] = max(ns[root], min_root - dim.min)

    sizes = model_descr.get_axis_sizes(ns, batch_size=batch_size).inputs
    inputs: list[torch.Tensor] = []
    dynamic_shapes = ShapesCollection()
    for spec, example in zip(model_descr.inputs, examples):
        dynamic_dims: dict[int, Dim] = {}
        right_padding: list[int] = []
        for i, axis in enumerate(spec.axes):
            key = (spec.id, axis.id)
            if key not in dimensions:
                right_padding.append(0)
                continue

            dim, step, offset = dimensions[key]
            if step != 1:
                dim = step * dim
            if offset:
                dim = dim + offset
            dynamic_dims[i] = dim
            right_padding.append(sizes[key] - example.shape[i])

        # torch.nn.functional.pad takes the last axis first.
        padding = [n for size in reversed(right_padding) for n in (0, size)]
        if any(padding):
            example = torch.nn.functional.pad(example, padding)
        inputs.append(example)
        dynamic_shapes[example] = dynamic_dims

    return tuple(inputs), dynamic_shapes


def convert(model_descr: ModelDescr, output_path: Path) -> PytorchExportWeightsDescr:
    """Export a PyTorch state dict and its architecture to a portable .pt2 archive."""
    weights = model_descr.weights.pytorch_state_dict
    if weights is None:
        raise ValueError("No `pytorch_state_dict` weights found")
    if output_path.suffix != ".pt2":
        raise ValueError("PyTorch Export weights require a .pt2 output path.")
    if any(inp.optional for inp in model_descr.inputs):
        raise ValueError(
            "PyTorch Export captures a fixed input signature. "
            + "Use PyTorch state dict weights for optional-input inference."
        )

    model = load_torch_model(weights, devices=["cpu"]).eval()
    examples = get_torch_sample_inputs(model_descr)
    inputs, dynamic_shapes = _export_inputs(model_descr, examples)
    with torch.no_grad():
        program = torch.export.export(model, inputs, dynamic_shapes=dynamic_shapes)

    with TemporaryDirectory(dir=output_path.parent) as tmp:
        archive = Path(tmp) / output_path.name
        torch.export.save(program, archive)
        del program
        # Check the serialized graph on the test inputs before publishing it.
        # The capture inputs may have been padded to keep dimensions dynamic.
        try:
            with torch.no_grad():
                _ = torch.export.load(archive).module()(*examples)
        except (RuntimeError, ValueError, AssertionError) as exc:
            raise ValueError(
                f"The exported program could not run the model's test inputs. {exc}"
            ) from exc

        _ = archive.replace(output_path)

    return PytorchExportWeightsDescr(
        source=output_path.absolute(),
        pytorch_version=Version(str(torch.__version__)),
        parent="pytorch_state_dict",
        comment=f"Converted with bioimageio.core {__version__}.",
    )
