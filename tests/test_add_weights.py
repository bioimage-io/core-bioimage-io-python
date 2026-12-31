from pathlib import Path

import pytest

from bioimageio.core import add_weights, load_model_description
from bioimageio.spec import InvalidDescr, save_bioimageio_package
from bioimageio.spec.model.v0_5 import PytorchExportWeightsDescr, WeightsFormat
from tests.conftest import torchscript_available

requires_torchscript = pytest.mark.skipif(
    not torchscript_available, reason="TorchScript requires PyTorch <2.16"
)


@pytest.mark.parametrize(
    ("source_format", "target_format", "fixture"),
    [
        pytest.param(
            "pytorch_state_dict",
            "torchscript",
            "tiny_conv_model",
            marks=requires_torchscript,
        ),
        ("pytorch_state_dict", "onnx", "tiny_conv_model"),
        pytest.param(
            "torchscript",
            "onnx",
            "tiny_conv_model_with_torchscript",
            marks=requires_torchscript,
        ),
        ("pytorch_state_dict", "pytorch_export", "tiny_conv_model"),
    ],
)
def test_add_weights(
    source_format: WeightsFormat,
    target_format: WeightsFormat,
    fixture: str,
    request: pytest.FixtureRequest,
    tmp_path: Path,
):
    model = load_model_description(
        request.getfixturevalue(fixture), format_version="latest"
    )
    assert source_format in model.weights.available_formats, (
        "source format not found in model"
    )
    if target_format in model.weights.available_formats:
        setattr(model.weights, target_format, None)

    out_path = tmp_path / "converted.zip"
    converted = add_weights(
        model,
        output_path=out_path,
        source_format=source_format,
        target_format=target_format,
    )
    assert not isinstance(converted, InvalidDescr), (
        "conversion resulted in invalid descr",
        converted.validation_summary.display(),
    )
    assert target_format in converted.weights.available_formats
    assert converted.validation_summary.status == "passed", (
        converted.validation_summary.display()
    )


def test_pytorch_export_package(tiny_conv_model_with_export: str, tmp_path: Path):
    from bioimageio.core import test_model

    model = load_model_description(tiny_conv_model_with_export, format_version="latest")
    archive = save_bioimageio_package(
        model,
        output_path=tmp_path / "model.zip",
        weights_priority_order=("pytorch_export",),
    )
    packaged = load_model_description(archive, format_version="latest")
    assert set(packaged.weights.available_formats) == {"pytorch_export"}
    assert isinstance(packaged.weights.pytorch_export, PytorchExportWeightsDescr)
    assert packaged.weights.pytorch_export.parent is None
    summary = test_model(packaged, weight_format="pytorch_export", devices=["cpu"])
    assert summary.status == "passed", summary.display()


@pytest.mark.skipif(
    torchscript_available, reason="Requires PyTorch without TorchScript"
)
def test_add_weights_without_torchscript(tiny_conv_model: str, tmp_path: Path):
    model = load_model_description(tiny_conv_model, format_version="latest")
    converted = add_weights(model, output_path=tmp_path / "converted")

    assert not isinstance(converted, InvalidDescr)
    assert set(converted.weights.available_formats) == {
        "pytorch_state_dict",
        "pytorch_export",
        "onnx",
    }
    assert converted.validation_summary.status == "passed", (
        converted.validation_summary.display()
    )


@pytest.mark.skipif(
    torchscript_available, reason="Requires PyTorch without TorchScript"
)
def test_torchscript_upgrade(tiny_conv_model_with_export: str, tmp_path: Path):
    from bioimageio.core.backends import create_model_adapter
    from bioimageio.core.backends.pytorch_export_backend import (
        PytorchExportModelAdapter,
    )
    from bioimageio.spec.model.v0_5 import TorchscriptWeightsDescr, Version

    model = load_model_description(tiny_conv_model_with_export, format_version="latest")
    legacy = Path(__file__).parent / "fixtures/collection/ambitious-sloth/weights.pt"
    model.weights.torchscript = TorchscriptWeightsDescr(
        source=legacy, pytorch_version=Version("2.15.0"), parent="pytorch_state_dict"
    )
    with pytest.raises(RuntimeError, match="Use PyTorch <2.16"):
        _ = create_model_adapter(model, weight_format_priority_order=("torchscript",))

    adapter = create_model_adapter(
        model, weight_format_priority_order=("torchscript", "pytorch_export")
    )
    assert isinstance(adapter, PytorchExportModelAdapter)

    output = tmp_path / "converted"
    with pytest.raises(RuntimeError, match="Use PyTorch <2.16"):
        _ = add_weights(model, output_path=output, target_format="torchscript")
    assert not output.exists()

    converted = add_weights(
        model,
        output_path=output,
        source_format="pytorch_state_dict",
        target_format="onnx",
    )
    assert not isinstance(converted, InvalidDescr)
    assert converted.weights.torchscript is not None
    assert converted.weights.onnx is not None
    assert converted.validation_summary.status == "passed", (
        converted.validation_summary.display()
    )
