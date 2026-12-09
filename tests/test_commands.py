from __future__ import annotations

from pathlib import Path
from typing import Literal

import pytest

from bioimageio.core import load_model
from bioimageio.core.commands import package, validate_format
from bioimageio.core.commands import test as command_tst
from bioimageio.spec import AnyModelDescr
from tests.utils import model_sha256, reproduced_weight_formats


@pytest.fixture(scope="module")
def model(unet2d_nuclei_broad_model: str):
    return load_model(
        unet2d_nuclei_broad_model,
        perform_io_checks=False,
        sha256=model_sha256(unet2d_nuclei_broad_model),
    )


@pytest.mark.parametrize(
    "weight_format",
    [
        "all",
        "pytorch_state_dict",
    ],
)
def test_package(
    weight_format: Literal["all", "pytorch_state_dict"],
    model: AnyModelDescr,
    tmp_path: Path,
):
    assert package(model, weight_format=weight_format, path=tmp_path / "out.zip") == 0


def test_validate_format(model: AnyModelDescr):
    assert validate_format(model) == 0


@pytest.mark.parametrize(
    "weight_format,devices,expected_formats",
    [
        pytest.param(
            "all", None, {"onnx", "pytorch_state_dict", "torchscript"}, id="all-None"
        ),
        pytest.param(
            "pytorch_state_dict",
            "cpu",
            {"pytorch_state_dict"},
            id="pytorch_state_dict-cpu",
        ),
    ],
)
def test_test(
    weight_format: Literal["all", "pytorch_state_dict"],
    devices: str | None,
    expected_formats: set[str],
    tiny_conv_model_with_onnx: str,
    tmp_path: Path,
):
    model = load_model(tiny_conv_model_with_onnx, perform_io_checks=False)
    summary = tmp_path / "summary.json"
    assert (
        command_tst(
            model,
            weight_format=weight_format,
            devices=devices,
            summary=["display", summary],
        )
        == 0
    )
    assert reproduced_weight_formats(summary) == expected_formats
