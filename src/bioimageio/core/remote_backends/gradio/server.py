from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Literal

import gradio as gr
from loguru import logger
from pydantic import TypeAdapter

import bioimageio.core
from bioimageio.core import Stat
from bioimageio.core._description_serializer import (
    DescriptionSerializer,
    description_load_lock,
)
from bioimageio.core._utils.type_hints import NestedList
from bioimageio.core.axis import AxisSize, PerAxis
from bioimageio.core.backends import create_model_adapter
from bioimageio.core.common import PerMember
from bioimageio.core.remote_backends.gradio.serializer import (
    GradioSampleSerializer,
    SerializedSampleBlock,
)
from bioimageio.spec import load_model_description
from bioimageio.spec.common import Sha256
from bioimageio.spec.model import AnyModelDescr, v0_4, v0_5

try:
    import spaces  # pyright: ignore
except ImportError:
    logger.warning("Failed to import 'spaces' package")

    class spaces:
        @staticmethod
        def GPU(func: Any):
            return func


logger.enable("bioimageio")


def predict(
    model: str,
    sha256: str,
    input_sample: NestedList[SerializedSampleBlock],
    blocksize: int | PerMember[PerAxis[int | AxisSize]] | None = None,
    skip_preprocessing: bool = False,
    skip_postprocessing: bool = False,
    skip_input_padding: bool = False,
    skip_output_cropping: bool = False,
    batch_size: int | None = None,
    *,
    devices: Sequence[str] | None = None,
) -> NestedList[SerializedSampleBlock]:
    """Run prediction on a sample

    Args:
        input_sample: Serialized sample or nested block grid created with GradioSampleSerializer.
        model: A model source: URL, nickname or base64 encoded model package (if len(model) > 2083).
        sha256: Sha256 hash of the model's bioimageio.yaml file at the model source or of the encoded model package.
        blocksize:
            - None (default): run non-blockwise, full-sample prediction.
            - integer: run blockwise prediction with a block size derived from the model and this blocksize parameter.
            - PerMember[PerAxis[int | AxisSize]]: run blockwise prediction with a fixed block shape given for each sample member.
        skip_preprocessing: If True, skip preprocessing steps defined in the model.
        skip_postprocessing: If True, skip postprocessing steps defined in the model.
        skip_input_padding: If True, skip input padding for non-blockwise prediction.
            Set this flag when predicting an (overlapping) sample block rather than a full sample.
        skip_output_cropping: If True, skip output cropping for non-blockwise prediction.
            Set this flag when predicting an (overlapping) sample block rather than a full sample.
        batch_size: Optional batch size only applicable to predicting input samples with batch dimension.
    """

    logger.info(
        "Received prediction request for model {}",
        model[:10] + "..." if len(model) > 10 else model,
    )

    def setup(stat: Stat):
        model_adapter = _get_model_adapter(model, sha256=sha256, devices=devices)
        return bioimageio.core.create_prediction_pipeline(
            model_adapter.model_descr,
            model_adapter=model_adapter,
            fixed_dataset_statistics=stat,
            rescale="none",  # clients rescale inputs and outputs
        )

    sample = GradioSampleSerializer.deserialize_sample(input_sample)
    pp = setup(sample.stat)
    kwargs = {
        "skip_preprocessing": skip_preprocessing,
        "skip_postprocessing": skip_postprocessing,
        "skip_input_padding": skip_input_padding,
        "skip_output_cropping": skip_output_cropping,
    }
    if isinstance(blocksize, int):
        output = pp.predict_with_blocking(
            sample, ns=blocksize, batch_size=batch_size, **kwargs
        )
    elif isinstance(blocksize, dict):
        block_shape = TypeAdapter(PerMember[PerAxis[int | AxisSize]]).validate_python(
            blocksize
        )
        output = pp.predict_with_fixed_blocking(sample, block_shape, **kwargs)
    else:
        output = pp.predict_without_blocking(sample, **kwargs)
    return GradioSampleSerializer.serialize_sample(output)


def load_model(
    model: str,
    sha256: str,
    *,
    devices: Sequence[str] | None = None,
) -> dict[Literal["message"], str]:
    """Load a model into the server's model cache. This can be used to pre-load a model before running predictions to avoid the overhead of loading the model during the first prediction request."""
    _ = _get_model_adapter(model, sha256=sha256, devices=devices)
    return {"message": "Model loaded successfully"}


def get_status() -> dict[Literal["message"], str]:
    """Check the status of the server."""
    logger.info("Received status request")
    return {"message": "alive"}


def test_model(
    model: str,
    sha256: str,
    *,
    devices: Sequence[str] | None = None,
) -> str:
    """Run the bioimageio model test and return the validation summary as JSON.

    The test creates its own model adapter per weight format, so a weight format
    that fails to load is reported in the summary instead of failing the request.
    An empty `model` uses the description of a model cached for `sha256`.
    """
    if model:
        model_descr = _get_model(model, sha256=sha256)
    else:
        model_descr = _get_model_adapter(
            model, sha256=sha256, devices=devices
        ).model_descr

    summary = bioimageio.core.test_model(
        model_descr,
        devices=None if devices is None else list(devices),
    )
    return summary.model_dump_json()


def _cache_key(kwargs: dict[str, Any]) -> str:
    return json.dumps([kwargs["sha256"], kwargs["devices"]])


def _get_model_adapter(
    model: str,
    *,
    sha256: str,
    devices: Sequence[str] | None,
):
    return _get_cached_model_adapter(
        model,
        sha256=sha256,
        devices=None if devices is None else tuple(devices),
    )


@gr.cache(  # pyright: ignore[reportUntypedFunctionDecorator]
    key=_cache_key,
    max_size=bioimageio.core.settings.gradio_server_model_cache_max_size,
    max_memory=bioimageio.core.settings.gradio_server_model_cache_max_memory,
    per_session=False,
)
def _get_cached_model_adapter(
    model: str,
    *,
    sha256: str,
    devices: tuple[str, ...] | None,
):
    """Get a model adapter for the given model

    Args:
        model: A model source: URL (len(model) <= 2083)) or model base64 encoded package bytes (len(model) > 2083).
        sha256: Sha256 hash of the model source at model URL or of the encoded model package bytes.
    """
    if not model:
        raise ValueError("Model source cannot be empty")

    model_descr = _get_model(model, sha256=sha256)
    adapter = create_model_adapter(model_description=model_descr, devices=devices)
    adapter.load()
    return adapter


def _get_model(
    model: str,
    *,
    sha256: str,
) -> AnyModelDescr:
    if len(model) > 2083:
        ret = DescriptionSerializer.deserialize_from_string(model)
        if not isinstance(ret, (v0_4.ModelDescr, v0_5.ModelDescr)):
            raise ValueError(
                f"Deserialized model description is not a valid model description: got {ret.type} {ret.format_version}"
            )
        return ret
    else:
        with description_load_lock:
            return load_model_description(
                model, sha256=Sha256(sha256) if sha256 else None
            )


def root():
    return {
        "message": f"Running bioimageio.core {bioimageio.core.__version__} gradio server."
    }


def _create_app(*, devices: Sequence[str] | None = None) -> gr.Server:
    server_devices = None if devices is None else tuple(devices)
    app = gr.Server(version="0.1")

    @app.api(name="predict")  # pyright: ignore[reportUntypedFunctionDecorator]
    @spaces.GPU
    def predict_api(
        model: str,
        sha256: str,
        input_sample: NestedList[SerializedSampleBlock],
        blocksize: int | PerMember[PerAxis[int | AxisSize]] | None = None,
        skip_preprocessing: bool = False,
        skip_postprocessing: bool = False,
        skip_input_padding: bool = False,
        skip_output_cropping: bool = False,
        batch_size: int | None = None,
    ) -> NestedList[SerializedSampleBlock]:
        return predict(
            model,
            sha256,
            input_sample,
            blocksize,
            skip_preprocessing,
            skip_postprocessing,
            skip_input_padding,
            skip_output_cropping,
            batch_size,
            devices=server_devices,
        )

    @app.api(name="load_model")  # pyright: ignore[reportUntypedFunctionDecorator]
    def load_model_api(model: str, sha256: str) -> dict[Literal["message"], str]:
        return load_model(model, sha256, devices=server_devices)

    @app.api(name="get_status")  # pyright: ignore[reportUntypedFunctionDecorator]
    def get_status_api() -> dict[Literal["message"], str]:
        return get_status()

    @app.api(name="test_model")  # pyright: ignore[reportUntypedFunctionDecorator]
    def test_model_api(model: str, sha256: str) -> str:
        return test_model(model, sha256, devices=server_devices)

    @app.get("/")
    def root_api():
        return root()

    return app


app = _create_app()


def main(port: int | None = None, *, devices: Sequence[str] | None = None) -> str:
    """Start the server using the specified devices, or automatic selection by default."""
    logger.info(
        "Starting bioimageio.core gradio server on port {} with devices {}",
        port,
        devices,
    )
    app = _create_app(devices=devices)
    _app, local_url, _share_url = app.launch(
        debug=True,
        mcp_server=True,
        server_name="0.0.0.0",
        server_port=port,
        show_error=True,
    )
    return local_url


if __name__ == "__main__":
    _ = main()
