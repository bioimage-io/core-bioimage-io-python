from pathlib import Path

import pytest
from xarray.testing import assert_allclose  # pyright: ignore[reportUnknownVariableType]

from bioimageio.core.common import SupportedWeightsFormat
from bioimageio.spec.model.v0_4 import ModelDescr as ModelDescr04
from bioimageio.spec.model.v0_5 import ModelDescr
from tests.conftest import torchscript_available
from tests.utils import model_sha256


def _test_device_management(
    model_package: Path, weight_format: SupportedWeightsFormat, device: str
):
    import torch

    from bioimageio.core import load_description
    from bioimageio.core._prediction_pipeline import create_prediction_pipeline
    from bioimageio.core.digest_spec import (
        get_test_input_sample,
        get_test_output_sample,
    )

    if device == "cuda" and (
        not hasattr(torch, "cuda") or torch.cuda.device_count() == 0
    ):
        pytest.skip("Need at least one cuda device for this test")

    if device == "mps" and (not hasattr(torch, "mps") or torch.mps.device_count() == 0):
        pytest.skip("Need at least one mps device for this test")

    bio_model = load_description(model_package, sha256=model_sha256(model_package))
    assert isinstance(bio_model, (ModelDescr, ModelDescr04))
    inputs = get_test_input_sample(bio_model)
    pred_pipe = create_prediction_pipeline(
        bioimageio_model=bio_model,
        weight_format=weight_format,
        devices=[device],
        dataset_for_initial_statistics=[inputs],
    )

    with pred_pipe as pp:
        outputs = pp.predict_without_blocking(
            inputs, skip_input_padding=True, skip_output_cropping=True
        )

        expected_outputs = get_test_output_sample(bio_model)

        assert len(outputs.shape) == len(expected_outputs.shape)
        for m in expected_outputs.members:
            out = outputs.members[m].as_numpy().data
            exp = expected_outputs.members[m].as_numpy().data
            assert_allclose(out, exp, rtol=1e-2, atol=1e-2)

    # repeat inference with context manager to test load/predict/unload/load/predict
    with pred_pipe as pp:
        outputs = pp.predict_without_blocking(
            inputs, skip_input_padding=True, skip_output_cropping=True
        )

        assert len(outputs.shape) == len(expected_outputs.shape)
        for m in expected_outputs.members:
            out = outputs.members[m].as_numpy().data
            exp = expected_outputs.members[m].as_numpy().data
            assert_allclose(out, exp, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_device_management_torch(any_torch_model: Path, device: str):
    _test_device_management(any_torch_model, "pytorch_state_dict", device=device)


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_device_management_torchscript(any_torchscript_model: Path, device: str):
    _test_device_management(any_torchscript_model, "torchscript", device=device)


@pytest.mark.skipif(
    not torchscript_available, reason="TorchScript requires PyTorch <2.16"
)
def test_torchscript_mps_with_float64_constant(tiny_conv_model: str, tmp_path: Path):
    _ = pytest.importorskip("torch")
    import torch

    from bioimageio.core import load_description
    from bioimageio.core._resource_tests import test_model
    from bioimageio.spec.model.v0_5 import (
        TorchscriptWeightsDescr,
        Version,
        WeightsDescr,
    )

    if not torch.backends.mps.is_available():
        pytest.skip("Need at least one MPS device for this test")

    def affine(x: torch.Tensor) -> torch.Tensor:
        return x * 2.0 + 1.0

    # Tracing embeds the Python floats as float64 scalar tensors in the graph.
    weights = tmp_path / "weights.pt"
    from bioimageio.core.backends.torchscript_backend import get_torchscript_api

    traced = get_torchscript_api("trace")(affine, torch.ones((1, 1, 8, 8)))
    get_torchscript_api("save")(traced, str(weights))
    model = load_description(tiny_conv_model)
    assert isinstance(model, ModelDescr)
    model.weights = WeightsDescr(
        torchscript=TorchscriptWeightsDescr(
            source=weights, pytorch_version=Version(torch.__version__.split("+")[0])
        )
    )

    summary = test_model(model, weight_format="torchscript", devices=["mps"])
    assert summary.status == "passed", summary.display()


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_device_management_onnx(any_onnx_model: Path, device: str):
    _test_device_management(any_onnx_model, "onnx", device=device)


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_device_management_tensorflow(any_tensorflow_model: Path, device: str):
    _test_device_management(
        any_tensorflow_model, "tensorflow_saved_model_bundle", device=device
    )


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_device_management_keras(any_keras_model: Path, device: str):
    _test_device_management(any_keras_model, "keras_hdf5", device=device)
