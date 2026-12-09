from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
from numpy.typing import NDArray

_ = pytest.importorskip("stardist")
_ = pytest.importorskip("tensorflow")
_ = pytest.importorskip("keras", minversion="3")

from keras.models import Model  # pyright: ignore[reportMissingTypeStubs]
from stardist.data import test_image_he_2d as _test_image_2d_rgb  # pyright: ignore[reportMissingTypeStubs]
from stardist.data import test_image_nuclei_2d as _test_image_2d  # pyright: ignore[reportMissingTypeStubs]
from stardist.data import test_image_nuclei_3d as _test_image_3d  # pyright: ignore[reportMissingTypeStubs]
from stardist.models import Config2D, Config3D, StarDist2D, StarDist3D  # pyright: ignore[reportMissingTypeStubs]

from bioimageio.core import create_model_adapter, create_prediction_pipeline
from bioimageio.core.digest_spec import get_test_input_sample, get_test_output_sample
from bioimageio.core.stardist_utils import (
    _prepare_test_input,  # pyright: ignore[reportPrivateUsage]
    export_bioimageio,
    import_bioimageio,
)
from bioimageio.spec import load_model_description
from bioimageio.spec.model import v0_4
from bioimageio.spec.model.v0_5 import AxisId, Config, FileDescr, ModelDescr


@pytest.fixture(scope="module")
def small_stardist_2d(tmp_path_factory: pytest.TempPathFactory) -> StarDist2D:
    return StarDist2D(
        Config2D(unet_n_depth=1, unet_n_filter_base=4, n_rays=8),
        name="small-stardist",
        basedir=str(tmp_path_factory.mktemp("stardist")),
    )


def test_prepare_test_input_pads_crops_and_reorders_axes():
    image = np.arange(19 * 3, dtype=np.float32).reshape(1, 19, 3)
    minimum = {AxisId("y"): 4, AxisId("x"): 4, AxisId("channel"): 1}
    step = {AxisId("y"): 2, AxisId("x"): 2, AxisId("channel"): 1}

    with pytest.warns(UserWarning) as recorded:
        prepared, axes, tensor = _prepare_test_input(image, "XY", "YXC", minimum, step)

    assert [str(w.message).split()[0] for w in recorded] == ["padding", "cropping"]
    expected: NDArray[np.float32] = image[0, :16, :][:, [0, 1, 2, 1]]
    assert axes == "cxy"
    np.testing.assert_array_equal(prepared, expected[np.newaxis])
    assert tensor.dims == ("batch", "y", "x", "channel")
    np.testing.assert_array_equal(
        tensor.to_numpy(), np.expand_dims(np.transpose(expected), (0, -1))
    )


def test_prepare_test_input_preserves_explicit_batch_axis():
    image = np.arange(24, dtype=np.float32).reshape(1, 4, 6)
    minimum = {AxisId("batch"): 1, AxisId("y"): 4, AxisId("x"): 4}
    step = {AxisId("batch"): 1, AxisId("y"): 2, AxisId("x"): 2}

    prepared, axes, tensor = _prepare_test_input(image, "BYX", "BYX", minimum, step)

    assert axes == "byx"
    assert tensor.dims == ("batch", "y", "x")
    np.testing.assert_array_equal(prepared, image)
    np.testing.assert_array_equal(tensor.to_numpy(), image)


@pytest.mark.parametrize(
    ("axes", "match"),
    [("Y", "does not match test_input.ndim"), ("YXZ", "axes not in model.config.axes")],
    ids=["wrong-rank", "extra-axis"],
)
def test_prepare_test_input_rejects_invalid_axes(axes: str, match: str):
    with pytest.raises(ValueError, match=match):
        _ = _prepare_test_input(np.zeros((2, 3, 4)), axes, "YXC", {}, {})


@pytest.mark.parametrize(
    ("filename", "options", "error", "match"),
    [
        ("model.zip", {"min_percentile": 100}, ValueError, "invalid percentile values"),
        ("model.tar", {}, ValueError, "outpath has to be a folder or zip file"),
        (
            "model.zip",
            {"test_input": np.zeros((2, 8, 8)), "test_input_axes": "BYX"},
            ValueError,
            "singleton sample",
        ),
        (
            "model.zip",
            {"test_input": np.zeros((8, 8, 2)), "test_input_axes": "YXC"},
            ValueError,
            "test_input has 2 channels",
        ),
        (
            "model.zip",
            {"input_channel_names": ()},
            ValueError,
            "input_channel_names has length 0",
        ),
        (
            "model.zip",
            {"overlap_label": -1},
            NotImplementedError,
            "Overlap label for 2D",
        ),
    ],
    ids=[
        "percentiles",
        "suffix",
        "batch",
        "channels",
        "channel-names",
        "overlap-label",
    ],
)
def test_export_rejects_invalid_arguments(
    tmp_path: Path,
    small_stardist_2d: StarDist2D,
    filename: str,
    options: dict[str, Any],
    error: type[Exception],
    match: str,
):
    outpath = tmp_path / filename
    kwargs: dict[str, Any] = {
        "test_input": np.zeros((8, 8)),
        "test_input_axes": "YX",
        **options,
    }
    with pytest.raises(error, match=match):
        _ = export_bioimageio(small_stardist_2d, outpath, **kwargs)

    assert not outpath.exists()


def test_import_legacy_attachments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, small_stardist_2d: StarDist2D
):
    weights = tmp_path / "original.h5"
    network = small_stardist_2d.keras_model
    assert isinstance(network, Model)
    network.save_weights(str(weights))
    thresholds = {"prob": 0.62, "nms": 0.3}
    description = v0_4.ModelDescr.model_construct(
        config={
            "stardist": {
                "config": vars(small_stardist_2d.config),
                "thresholds": thresholds,
                "weights": weights.name,
            }
        },
        attachments=v0_4.AttachmentsDescr.model_construct(
            files=[tmp_path / "unrelated.txt", weights]
        ),
    )
    monkeypatch.setattr(
        "bioimageio.spec.load_model_description", Mock(return_value=description)
    )

    outpath = tmp_path / "nested" / "imported"
    imported = import_bioimageio(tmp_path / "rdf.yaml", outpath)

    assert isinstance(imported, StarDist2D)
    assert imported.thresholds._asdict() == thresholds
    assert (outpath / "weights_bioimageio.h5").read_bytes() == weights.read_bytes()
    assert isinstance(imported.keras_model, Model)
    original_weights = cast(list[NDArray[Any]], network.get_weights())
    restored_weights = cast(list[NDArray[Any]], imported.keras_model.get_weights())
    for original, restored in zip(original_weights, restored_weights, strict=True):
        np.testing.assert_array_equal(original, restored)


def test_import_rejects_existing_output(tmp_path: Path):
    outpath = tmp_path / "existing"
    outpath.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        _ = import_bioimageio(tmp_path / "rdf.yaml", outpath)


@pytest.mark.parametrize(
    ("config", "error", "match"),
    [
        (Config(), RuntimeError, "no stardist config found"),
        (
            Config(stardist={"config": {}, "thresholds": {}, "weights": "original.h5"}),
            FileNotFoundError,
            r"couldn't find weights file 'original\.h5'",
        ),
    ],
    ids=["missing-config", "missing-weights"],
)
def test_import_rejects_incomplete_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config: Config,
    error: type[Exception],
    match: str,
):
    unrelated = tmp_path / "unrelated.h5"
    _ = unrelated.write_bytes(b"unrelated weights")
    description = ModelDescr.model_construct(
        config=config, attachments=[FileDescr(source=unrelated)]
    )
    monkeypatch.setattr(
        "bioimageio.spec.load_model_description", Mock(return_value=description)
    )

    outpath = tmp_path / "imported"
    with pytest.raises(error, match=match):
        _ = import_bioimageio(tmp_path / "rdf.yaml", outpath)

    assert not outpath.exists()


def _test_pretrained(
    tmp_path: Path,
    model_name: str,
    test_image: NDArray[Any],
    test_image_axes: str,
    model_type: type[StarDist2D | StarDist3D],
    jointly_normalize_channels: bool,
    upsample_grid: bool,
    input_channel_names: Sequence[str],
):
    model = model_type.from_pretrained(model_name)
    assert model is not None
    # export model
    export_path = export_bioimageio(
        model,
        tmp_path / f"{model_name}.zip",
        test_input=test_image,
        test_input_axes=test_image_axes,
        jointly_normalize_channels=jointly_normalize_channels,
        upsample_grid=upsample_grid,
        input_channel_names=input_channel_names,
    )
    assert export_path.exists()
    # import exported model
    import_path = tmp_path / f"{model_name}_imported"
    model_imported = import_bioimageio(export_path, import_path)

    # test that model and imported exported model are equal
    def _n(d: dict[str, Any]):
        # normalize dict (especially tuples -> lists)
        return json.loads(json.dumps(d))

    assert _n(vars(model.config)) == _n(vars(model_imported.config))
    assert _n(model.thresholds._asdict()) == _n(model_imported.thresholds._asdict())
    assert isinstance(model.keras_model, Model)
    assert isinstance(model_imported.keras_model, Model)
    original_weights = cast(list[NDArray[Any]], model.keras_model.get_weights())
    imported_weights = cast(
        list[NDArray[Any]], model_imported.keras_model.get_weights()
    )
    assert len(original_weights) == len(imported_weights)
    for original, imported in zip(original_weights, imported_weights):
        np.testing.assert_array_equal(original, imported)

    description = load_model_description(export_path)
    assert isinstance(description, ModelDescr), description.validation_summary.format()
    test_input = get_test_input_sample(description)
    expected = get_test_output_sample(description)
    adapter = create_model_adapter(description)
    # StarDist postprocessing expands the raw prediction grid to the label shape.
    adapter.computation_mode = "eager"
    with create_prediction_pipeline(description, model_adapter=adapter) as pipeline:
        actual = pipeline.predict_without_blocking(
            test_input, skip_input_padding=True, skip_output_cropping=True
        )
        assert actual.members.keys() == expected.members.keys()
        for member, labels in expected.members.items():
            np.testing.assert_array_equal(
                actual.members[member].to_numpy(), labels.to_numpy()
            )


@pytest.mark.parametrize("upsample_grid", [False, True])
def test_pretrained_fluo(tmp_path: Path, upsample_grid: bool):
    test_image = _test_image_2d()
    assert isinstance(test_image, np.ndarray)
    model_name = "2D_versatile_fluo"
    _test_pretrained(
        tmp_path,
        model_name,
        test_image,
        test_image_axes="YX",
        model_type=StarDist2D,
        jointly_normalize_channels=False,
        upsample_grid=upsample_grid,
        input_channel_names=["intensity"],
    )


@pytest.mark.parametrize("jointly_normalize_channels", [True, False])
@pytest.mark.parametrize("upsample_grid", [False, True])
def test_pretrained_he(
    tmp_path: Path, jointly_normalize_channels: bool, upsample_grid: bool
):
    test_image = _test_image_2d_rgb()
    model_name = "2D_versatile_he"
    _test_pretrained(
        tmp_path,
        model_name,
        test_image,
        test_image_axes="YXC",
        model_type=StarDist2D,
        jointly_normalize_channels=jointly_normalize_channels,
        upsample_grid=upsample_grid,
        input_channel_names="rgb",
    )


@pytest.mark.parametrize("upsample_grid", [False, True])
def test_pretrained_3d(tmp_path: Path, upsample_grid: bool):
    test_image = _test_image_3d()
    assert isinstance(test_image, np.ndarray)
    model_name = "3D_demo"
    _test_pretrained(
        tmp_path,
        model_name,
        test_image,
        test_image_axes="ZYX",
        model_type=StarDist3D,
        jointly_normalize_channels=False,
        upsample_grid=upsample_grid,
        input_channel_names=["intensity"],
    )


@pytest.mark.parametrize("axes", ["YX", "ZYX"], ids=["2d", "3d"])
def test_export_no_objects(tmp_path: Path, axes: str):
    if axes == "YX":
        model = StarDist2D(
            Config2D(unet_n_depth=1, unet_n_filter_base=4, n_rays=8),
            name="empty",
            basedir=str(tmp_path),
        )
    else:
        model = StarDist3D(
            Config3D(unet_n_depth=1, unet_n_filter_base=4, rays=8),
            name="empty",
            basedir=str(tmp_path),
        )
    network = model.keras_model
    assert isinstance(network, Model)
    network.set_weights(
        [np.zeros_like(w) for w in cast(list[NDArray[Any]], network.get_weights())]
    )
    model.thresholds = {"prob": 0.75, "nms": 0.4}

    export_path = tmp_path / "empty.zip"
    with pytest.raises(ValueError, match="test_input produced no detected objects"):
        _ = export_bioimageio(
            model,
            export_path,
            test_input=np.zeros((32,) * len(axes), dtype=np.float32),
            test_input_axes=axes,
            name="Empty StarDist model",
        )
    assert not export_path.exists()
