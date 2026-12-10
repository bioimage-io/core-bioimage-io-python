from unittest.mock import patch

import dask.config
import numpy as np
import pytest

from bioimageio.core import (
    AxisId,
    PredictionPipeline,
    Sample,
    Tensor,
    load_model,
    predict,
)
from bioimageio.core._settings import settings
from bioimageio.spec.model import v0_5


@pytest.mark.parametrize("depth", [2, 8, 10])
def test_predict_2d_network_on_volume(
    tiny_conv_model: str, monkeypatch: pytest.MonkeyPatch, depth: int
):
    input_id, output_id = v0_5.TensorId("input"), v0_5.TensorId("output")
    # Four full-resolution slices per chunk, so depth=10 leaves two slices.
    monkeypatch.setattr(settings, "processing_chunk_min_bytes", 4 * 8 * 8 * 4)
    data = np.arange(depth * 8 * 8, dtype=np.float32).reshape(depth, 8, 8)
    model = load_model(tiny_conv_model, format_version="latest")
    torchscript = model.weights.torchscript
    assert torchscript is not None
    model.weights = v0_5.WeightsDescr(
        torchscript=torchscript.model_copy(update={"parent": None})
    )
    with (
        dask.config.set(scheduler="synchronous"),
        patch.object(
            PredictionPipeline,
            "unload",
            autospec=True,
            side_effect=PredictionPipeline.unload,
        ) as unload,
    ):
        result = predict(
            model=model,
            inputs={
                input_id: Tensor(
                    data[None, None], dims=["batch", "channel", "z", "y", "x"]
                )
            },
            blocksize_parameter=1,
            devices=["cpu"],
        )
        unload.assert_called_once()
        assert isinstance(result, Sample)
        output = result.members[output_id]
        assert isinstance(output.data.data, np.ndarray)
        assert output.tagged_shape[AxisId("z")] == depth
        actual = output.transpose(["z", "y", "x"], extra_dims="squeeze").to_numpy()
    np.testing.assert_array_equal(actual, 2 * data + 1)
