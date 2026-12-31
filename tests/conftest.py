from __future__ import annotations

import subprocess
from itertools import chain
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from loguru import logger
from pytest import FixtureRequest, MonkeyPatch, TempPathFactory, fixture, importorskip

from bioimageio.core import enable_determinism
from bioimageio.spec import __version__ as bioimageio_spec_version
from bioimageio.spec import load_model_description, save_bioimageio_package_as_folder
from bioimageio.spec.model import v0_5
from tests.utils import EXAMPLE_DESCRIPTIONS_URL

collect_ignore = ["fixtures"]

logger.enable("bioimageio")

enable_determinism()
_ = load_dotenv()


try:
    import torch

    torch_version = tuple(map(int, torch.__version__.split(".")[:2]))
    logger.warning("detected torch version {}", torch.__version__)
except ImportError:
    torch = None
    torch_version = None
skip_torch = torch is None
torchscript_available = callable(getattr(getattr(torch, "jit", None), "load", None))

try:
    import onnxruntime  # type: ignore
except ImportError:
    onnxruntime = None
else:
    onnxruntime.disable_telemetry_events()

skip_onnx = onnxruntime is None


@fixture
def use_cpu_onnx_provider(monkeypatch: MonkeyPatch) -> None:
    if onnxruntime is not None:
        monkeypatch.setattr(
            onnxruntime, "get_available_providers", lambda: ["CPUExecutionProvider"]
        )


try:
    import tensorflow

    tf_major_version = int(tensorflow.__version__.split(".")[0])  # pyright: ignore[reportUnknownArgumentType]
except ImportError:
    tensorflow = None
    tf_major_version = None

try:
    import keras  # type: ignore
except ImportError:
    keras = None

skip_tensorflow = tensorflow is None

logger.warning("testing with bioimageio.spec {}", bioimageio_spec_version)


@fixture(scope="session")
def tiny_conv_model(tmp_path_factory: TempPathFactory) -> str:
    _ = importorskip("torch")
    import torch

    path = tmp_path_factory.mktemp("tiny-conv")
    conv = torch.nn.Conv2d(1, 1, kernel_size=1).eval()
    with torch.no_grad():
        _ = conv.weight.fill_(2)
        assert conv.bias is not None
        _ = conv.bias.fill_(1)
    data = np.arange(64, dtype=np.float32).reshape(1, 1, 8, 8)
    np.save(path / "input.npy", data)
    np.save(path / "output.npy", 2 * data + 1)
    torch.save(conv.state_dict(), path / "weights.pth")
    _ = (path / "README.md").write_text("# Validation\n", encoding="utf-8")

    input_id = v0_5.TensorId("input")
    spatial_axes = (v0_5.AxisId("y"), v0_5.AxisId("x"))
    version = v0_5.Version(torch.__version__.split("+")[0])
    model = v0_5.ModelDescr(
        name="Tiny convolution 1",
        description="A single convolution with deterministic weights.",
        authors=[v0_5.Author(name="BioImage.IO")],
        license=v0_5.LicenseId("MIT"),
        documentation=v0_5.FileDescr(source=path / "README.md"),
        inputs=[
            v0_5.InputTensorDescr(
                id=input_id,
                axes=[
                    v0_5.BatchAxis(),
                    v0_5.ChannelAxis(channel_names=["intensity"]),
                    *[
                        v0_5.SpaceInputAxis(
                            id=axis,
                            size=v0_5.ParameterizedSize(min=4, step=4),
                            concatenable="reproducible",
                        )
                        for axis in spatial_axes
                    ],
                ],
                test_tensor=v0_5.FileDescr(source=path / "input.npy"),
            )
        ],
        outputs=[
            v0_5.OutputTensorDescr(
                id=v0_5.TensorId("output"),
                axes=[
                    v0_5.BatchAxis(),
                    v0_5.ChannelAxis(channel_names=["intensity"]),
                    *[
                        v0_5.SpaceOutputAxis(
                            id=axis,
                            size=v0_5.SizeReference(tensor_id=input_id, axis_id=axis),
                        )
                        for axis in spatial_axes
                    ],
                ],
                test_tensor=v0_5.FileDescr(source=path / "output.npy"),
            )
        ],
        weights=v0_5.WeightsDescr(
            pytorch_state_dict=v0_5.PytorchStateDictWeightsDescr(
                source=path / "weights.pth",
                architecture=v0_5.ArchitectureFromLibraryDescr(
                    callable=v0_5.Identifier("Conv2d"),
                    import_from="torch.nn",
                    kwargs={"in_channels": 1, "out_channels": 1, "kernel_size": 1},
                ),
                pytorch_version=version,
            ),
        ),
    )
    _ = save_bioimageio_package_as_folder(model, output_path=path)
    return str(path / "bioimageio.yaml")


@fixture(scope="session")
def tiny_conv_model_with_torchscript(
    tiny_conv_model: str, tmp_path_factory: TempPathFactory
) -> str:
    from bioimageio.core.weight_converters.pytorch_to_torchscript import convert

    path = tmp_path_factory.mktemp("tiny-conv-torchscript")
    model = load_model_description(tiny_conv_model, format_version="latest")
    model.weights.torchscript = convert(
        model, path / "weights.pt", devices=["cpu"], use_tracing=False
    )
    _ = save_bioimageio_package_as_folder(model, output_path=path)
    return str(path / "bioimageio.yaml")


@fixture(scope="session")
def tiny_conv_model_with_export(
    tiny_conv_model: str, tmp_path_factory: TempPathFactory
) -> str:
    from bioimageio.core.weight_converters.pytorch_to_export import convert

    path = tmp_path_factory.mktemp("tiny-conv-export")
    model = load_model_description(tiny_conv_model, format_version="latest")
    model.weights.pytorch_export = convert(model, path / "weights.pt2")
    _ = save_bioimageio_package_as_folder(model, output_path=path)
    return str(path / "bioimageio.yaml")


@fixture(scope="session")
def tiny_conv_model_with_onnx(
    tiny_conv_model: str, tmp_path_factory: TempPathFactory
) -> str:
    from onnx import (
        TensorProto,
        helper,
        numpy_helper,
        save_model,  # pyright: ignore[reportUnknownVariableType]
    )

    path = tmp_path_factory.mktemp("tiny-conv-onnx")
    weights = path / "weights.onnx"
    external_data = path / "weights.onnx.data"
    shape = ["batch", 1, "y", "x"]
    opset_version = 17
    graph = helper.make_graph(
        [helper.make_node("Conv", ["input", "kernel", "bias"], ["output"])],
        "tiny-conv",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, shape)],
        [
            numpy_helper.from_array(
                np.full((1, 1, 1, 1), 2, dtype=np.float32), "kernel"
            ),
            numpy_helper.from_array(np.ones(1, dtype=np.float32), "bias"),
        ],
    )
    save_model(
        helper.make_model(
            graph, ir_version=8, opset_imports=[helper.make_opsetid("", opset_version)]
        ),
        weights,
        save_as_external_data=True,
        location=external_data.name,
        size_threshold=0,
    )
    model = load_model_description(tiny_conv_model, format_version="latest")
    model.weights.onnx = v0_5.OnnxWeightsDescr(
        source=weights,
        external_data=v0_5.FileDescr(source=external_data),
        parent="pytorch_state_dict",
        opset_version=opset_version,
    )
    _ = save_bioimageio_package_as_folder(model, output_path=path)
    return str(path / "bioimageio.yaml")


EXAMPLE_DESCRIPTIONS = (
    LOCAL_EXAMPLE_DESCRIPTIONS.as_posix() + "/"
    if (
        LOCAL_EXAMPLE_DESCRIPTIONS := Path(__file__).parent
        / "../../spec-bioimage-io/example_descriptions/"
    ).exists()
    else EXAMPLE_DESCRIPTIONS_URL
)

# TODO: use models from new collection on S3
MODEL_SOURCES: dict[str, str] = {
    "hpa_densenet": "polite-pig",
    "stardist": (
        EXAMPLE_DESCRIPTIONS + "models/stardist_example_model/v0_4.bioimageio.yaml"
    ),
    "shape_change": (
        EXAMPLE_DESCRIPTIONS + "models/upsample_test_model/v0_4.bioimageio.yaml"
    ),
    "stardist_wrong_shape": (
        EXAMPLE_DESCRIPTIONS + "models/stardist_example_model/rdf_wrong_shape_v0_4.yaml"
    ),
    "stardist_wrong_shape2": (
        EXAMPLE_DESCRIPTIONS
        + "models/stardist_example_model/rdf_wrong_shape2_v0_4.yaml"
    ),
    "unet2d_diff_output_shape": (
        EXAMPLE_DESCRIPTIONS + "models/unet2d_diff_output_shape/bioimageio.yaml"
    ),
    "unet2d_expand_output_shape": (
        EXAMPLE_DESCRIPTIONS
        + "models/unet2d_nuclei_broad/expand_output_shape.bioimageio.yaml"
    ),
    "unet2d_fixed_shape": (
        EXAMPLE_DESCRIPTIONS + "models/unet2d_fixed_shape/v0_4.bioimageio.yaml"
    ),
    "unet2d_keras_tf2": (
        EXAMPLE_DESCRIPTIONS + "models/unet2d_keras_tf2/v0_4.bioimageio.yaml"
    ),
    "unet2d_keras": (
        EXAMPLE_DESCRIPTIONS + "models/unet2d_keras_tf/v0_4.bioimageio.yaml"
    ),
    "unet2d_multi_tensor": (
        EXAMPLE_DESCRIPTIONS + "models/unet2d_multi_tensor/bioimageio.yaml"
    ),
    "unet2d_nuclei_broad_model_old": (
        EXAMPLE_DESCRIPTIONS + "models/unet2d_nuclei_broad/v0_4_9.bioimageio.yaml"
    ),
    "unet2d_nuclei_broad_model": (
        EXAMPLE_DESCRIPTIONS + "models/unet2d_nuclei_broad/bioimageio.yaml"
    ),
}

# test models for various frameworks
TORCH_MODELS = (
    []
    if torch is None
    else [
        "shape_change",
        "unet2d_diff_output_shape",
        "unet2d_expand_output_shape",
        "unet2d_fixed_shape",
        "unet2d_multi_tensor",
        "unet2d_nuclei_broad_model",
    ]
)
TORCHSCRIPT_MODELS = (
    []
    if not torchscript_available
    else [
        "unet2d_multi_tensor",
        "unet2d_nuclei_broad_model",
    ]
)
ONNX_MODELS = [] if onnxruntime is None else ["unet2d_nuclei_broad_model"]
TENSORFLOW_MODELS = (
    []
    if tensorflow is None
    else (
        ["stardist"]
        if tf_major_version == 1
        else [
            "unet2d_keras_tf2",
        ]
    )
)
KERAS_MODELS = (
    []
    if keras is None
    else ["unet2d_keras"]
    if tf_major_version == 1
    else ["unet2d_keras_tf2"]
)
TENSORFLOW_JS_MODELS: list[str] = []  # TODO: add a tensorflow_js example model

ALL_MODELS = sorted(
    set(
        chain(
            TORCH_MODELS,
            TORCHSCRIPT_MODELS,
            ONNX_MODELS,
            TENSORFLOW_MODELS,
            KERAS_MODELS,
            TENSORFLOW_JS_MODELS,
        )
    )
)


@fixture(scope="session")
def conda_cmd():
    conda_cmd = "conda"
    try:
        _ = subprocess.run(["which", conda_cmd], check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        conda_cmd = None

    return conda_cmd


#
# model groups of the form any_<weight format>_model that include all models providing a specific weight format
#


@fixture(scope="session", params=TORCH_MODELS)
def any_torch_model(request: FixtureRequest):
    return MODEL_SOURCES[request.param]


@fixture(scope="session", params=TORCHSCRIPT_MODELS)
def any_torchscript_model(request: FixtureRequest):
    return MODEL_SOURCES[request.param]


@fixture(scope="session", params=ONNX_MODELS)
def any_onnx_model(request: FixtureRequest):
    return MODEL_SOURCES[request.param]


@fixture(scope="session", params=TENSORFLOW_MODELS)
def any_tensorflow_model(request: FixtureRequest):
    return MODEL_SOURCES[request.param]


@fixture(scope="session", params=KERAS_MODELS)
def any_keras_model(request: FixtureRequest):
    return MODEL_SOURCES[request.param]


@fixture(scope="session", params=TENSORFLOW_JS_MODELS)
def any_tensorflow_js_model(request: FixtureRequest):
    return MODEL_SOURCES[request.param]


# fixture to test with all models that should run in the current environment
# we exclude any 'wrong' model here
@fixture(scope="session", params=sorted({m for m in ALL_MODELS if "wrong" not in m}))
def any_model(request: FixtureRequest):
    return MODEL_SOURCES[request.param]


# TODO it would be nice to just generate fixtures for all the individual models dynamically
#
# temporary fixtures to test not with all, but only a manual selection of models
# (models/functionality should be improved to get rid of this specific model group)
#


@fixture(
    params=[] if skip_torch else ["unet2d_nuclei_broad_model", "unet2d_fixed_shape"]
)
def unet2d_fixed_shape_or_not(request: FixtureRequest):
    return MODEL_SOURCES[request.param]


@fixture(
    params=(
        []
        if skip_onnx or skip_torch
        else ["unet2d_nuclei_broad_model", "unet2d_multi_tensor"]
    )
)
def convert_to_onnx(request: FixtureRequest):
    return MODEL_SOURCES[request.param]


@fixture(
    params=(
        []
        if tf_major_version is None
        else ["unet2d_keras"]
        if tf_major_version == 1
        else ["unet2d_keras_tf2"]
    )
)
def unet2d_keras(request: FixtureRequest):
    return MODEL_SOURCES[request.param]


# written as model group to automatically skip on missing torch
@fixture(scope="session", params=[] if skip_torch else ["unet2d_nuclei_broad_model"])
def unet2d_nuclei_broad_model(request: FixtureRequest):
    return MODEL_SOURCES[request.param]


# written as model group to automatically skip on missing torch
@fixture(
    scope="session", params=[] if skip_torch else ["unet2d_nuclei_broad_model_old"]
)
def unet2d_nuclei_broad_model_old(request: FixtureRequest):
    return MODEL_SOURCES[request.param]


# written as model group to automatically skip on missing torch
@fixture(scope="session", params=[] if skip_torch else ["unet2d_diff_output_shape"])
def unet2d_diff_output_shape(request: FixtureRequest):
    return MODEL_SOURCES[request.param]


# written as model group to automatically skip on missing torch
@fixture(scope="session", params=[] if skip_torch else ["unet2d_expand_output_shape"])
def unet2d_expand_output_shape(request: FixtureRequest):
    return MODEL_SOURCES[request.param]


# written as model group to automatically skip on missing torch
@fixture(scope="session", params=[] if skip_torch else ["unet2d_multi_tensor"])
def unet2d_multi_tensor(request: FixtureRequest):
    return MODEL_SOURCES[request.param]


# written as model group to automatically skip on missing torch
@fixture(scope="session", params=[] if skip_torch else ["unet2d_fixed_shape"])
def unet2d_fixed_shape(request: FixtureRequest):
    return MODEL_SOURCES[request.param]


# written as model group to automatically skip on missing torch
@fixture(scope="session", params=[] if skip_torch else ["shape_change"])
def shape_change_model(request: FixtureRequest):
    return MODEL_SOURCES[request.param]


# written as model group to automatically skip on missing tensorflow 1
@fixture(
    scope="session", params=["stardist_wrong_shape"] if tf_major_version == 1 else []
)
def stardist_wrong_shape(request: FixtureRequest):
    return MODEL_SOURCES[request.param]


# written as model group to automatically skip on missing tensorflow 1
@fixture(
    scope="session", params=["stardist_wrong_shape2"] if tf_major_version == 1 else []
)
def stardist_wrong_shape2(request: FixtureRequest):
    return MODEL_SOURCES[request.param]


# written as model group to automatically skip on missing tensorflow 1
@fixture(scope="session", params=["stardist"] if tf_major_version == 1 else [])
def stardist(request: FixtureRequest):
    return MODEL_SOURCES[request.param]
