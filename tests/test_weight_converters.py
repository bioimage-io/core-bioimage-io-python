# type: ignore  # TODO enable type checking
import os
import zipfile
from pathlib import Path

import pytest

from bioimageio.spec import load_model_description
from bioimageio.spec.model import v0_5
from tests.conftest import torchscript_available
from tests.utils import model_sha256


@pytest.mark.skipif(
    not torchscript_available, reason="TorchScript requires PyTorch <2.16"
)
def test_pytorch_to_torchscript(any_torch_model, tmp_path):
    from bioimageio.core import test_model
    from bioimageio.core.weight_converters.pytorch_to_torchscript import convert

    model_descr = load_model_description(
        any_torch_model, perform_io_checks=False, sha256=model_sha256(any_torch_model)
    )
    if model_descr.implemented_format_version_tuple[:2] == (0, 4):
        pytest.skip("cannot convert to old 0.4 format")

    out_path = tmp_path / "weights.pt"
    ret_val = convert(model_descr, out_path, devices=["cpu"])
    assert out_path.exists()
    assert isinstance(ret_val, v0_5.TorchscriptWeightsDescr)
    assert ret_val.source == out_path
    model_descr.weights.torchscript = ret_val
    summary = test_model(model_descr, weight_format="torchscript")
    assert summary.status == "passed", summary.display()


def test_pytorch_to_onnx(convert_to_onnx, tmp_path):
    import torch

    if tuple(map(int, torch.__version__.split(".")[:2])) < (2, 8):
        pytest.skip("torch>=2.8 is required for sufficient torch dynamo support")

    from bioimageio.core import test_model
    from bioimageio.core.weight_converters.pytorch_to_onnx import convert

    model_descr = load_model_description(
        convert_to_onnx, format_version="latest", sha256=model_sha256(convert_to_onnx)
    )
    out_path = tmp_path / "weights.onnx"
    opset_version = 18
    ret_val = convert(
        model_descr=model_descr,
        output_path=out_path,
        opset_version=opset_version,
    )
    assert os.path.exists(out_path)
    assert isinstance(ret_val, v0_5.OnnxWeightsDescr)
    assert ret_val.opset_version == opset_version
    assert ret_val.source == out_path

    model_descr.weights.onnx = ret_val
    summary = test_model(model_descr, weight_format="onnx")
    assert summary.status == "passed", summary.display()


@pytest.mark.skipif(
    not torchscript_available, reason="TorchScript requires PyTorch <2.16"
)
def test_torchscript_to_onnx(unet2d_nuclei_broad_model, tmp_path):
    from bioimageio.core import test_model
    from bioimageio.core.weight_converters.torchscript_to_onnx import convert

    model_descr = load_model_description(
        unet2d_nuclei_broad_model,
        format_version="latest",
        sha256=model_sha256(unet2d_nuclei_broad_model),
    )
    out_path = tmp_path / "weights.onnx"
    opset_version = 18
    ret_val = convert(
        model_descr=model_descr,
        output_path=out_path,
        opset_version=opset_version,
    )
    assert os.path.exists(out_path)
    assert isinstance(ret_val, v0_5.OnnxWeightsDescr)
    assert ret_val.opset_version == opset_version
    assert ret_val.source == out_path
    assert ret_val.external_data is None

    model_descr.weights.onnx = ret_val
    summary = test_model(model_descr, weight_format="onnx")
    assert summary.status == "passed", summary.display()


@pytest.mark.skip()
def test_keras_to_tensorflow(any_keras_model: Path, tmp_path: Path):
    from bioimageio.core import test_model
    from bioimageio.core.weight_converters.keras_to_tensorflow import convert

    out_path = tmp_path / "weights.zip"
    model_descr = load_model_description(
        any_keras_model, sha256=model_sha256(any_keras_model)
    )
    ret_val = convert(model_descr, out_path)

    assert out_path.exists()
    assert isinstance(ret_val, v0_5.TensorflowSavedModelBundleWeightsDescr)

    expected_names = {"saved_model.pb", "variables/variables.index"}
    with zipfile.ZipFile(out_path, "r") as f:
        names = {name for name in f.namelist()}
    assert len(expected_names - names) == 0

    model_descr.weights.keras = ret_val
    summary = test_model(model_descr, weight_format="keras_hdf5")
    assert summary.status == "passed", summary.display()


# TODO: add tensorflow_to_keras converter
# def test_tensorflow_to_keras(any_tensorflow_model: Path, tmp_path: Path):
#     from bioimageio.core.weight_converters.tensorflow_to_keras import convert

#     model_descr = load_model_description(any_tensorflow_model)
#     out_path = tmp_path / "weights.h5"
#     ret_val = convert(model_descr, output_path=out_path)
#     assert out_path.exists()
#     assert isinstance(ret_val, v0_5.TensorflowSavedModelBundleWeightsDescr)
#     assert ret_val.source == out_path

#     model_descr.weights.keras = ret_val
#     summary = test_model(model_descr, weight_format="keras_hdf5")
#     assert summary.status == "passed", summary.display()


# @pytest.mark.skip()
# def test_tensorflow_to_keras_zipped(any_tensorflow_model: Path, tmp_path: Path):
#     from bioimageio.core.weight_converters.tensorflow_to_keras import convert

#     out_path = tmp_path / "weights.zip"
#     model_descr = load_model_description(any_tensorflow_model)
#     ret_val = convert(model_descr, out_path)

#     assert out_path.exists()
#     assert isinstance(ret_val, v0_5.TensorflowSavedModelBundleWeightsDescr)

#     expected_names = {"saved_model.pb", "variables/variables.index"}
#     with zipfile.ZipFile(out_path, "r") as f:
#         names = set([name for name in f.namelist()])
#     assert len(expected_names - names) == 0

#     model_descr.weights.keras = ret_val
#     summary = test_model(model_descr, weight_format="keras_hdf5")
#     assert summary.status == "passed", summary.display()
