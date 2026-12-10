from __future__ import annotations

import multiprocessing
import socket
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread

import pytest
from loguru import logger

from bioimageio.core import Sample, Stat, create_prediction_pipeline, load_model
from bioimageio.core._description_serializer import DescriptionSerializer
from bioimageio.core.axis import AxisId, AxisInfo, AxisSize, PerAxis
from bioimageio.core.common import PerMember
from bioimageio.core.digest_spec import get_test_input_sample, get_test_output_sample
from bioimageio.spec import AnyModelDescr
from bioimageio.spec import settings as spec_settings
from bioimageio.spec.common import HttpUrl
from bioimageio.spec.model import v0_5
from tests.utils import model_sha256


def test_gradio_sample_serializer(unet2d_diff_output_shape: str):
    from bioimageio.core.remote_backends.gradio.serializer import (
        GradioSampleSerializer,
    )

    model = load_model(
        unet2d_diff_output_shape,
        format_version="latest",
        perform_io_checks=False,
        sha256=model_sha256(unet2d_diff_output_shape),
    )
    sample = get_test_input_sample(model)
    serialized = GradioSampleSerializer.serialize_sample(sample)
    deserialized = GradioSampleSerializer.deserialize_sample(serialized)
    assert deserialized.members == sample.members
    assert deserialized == sample

    serialized_blockwise = GradioSampleSerializer.serialize_sample_blockwise(
        sample, model=model, blocksize_parameter=10
    )
    deserialized_blockwise = GradioSampleSerializer.deserialize_sample(
        serialized_blockwise
    )
    assert deserialized_blockwise.members == sample.members
    assert deserialized_blockwise == sample


def _is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("localhost", port)) == 0


@pytest.fixture
def fixed_volume_model() -> v0_5.ModelDescr:
    source = (
        Path(__file__).resolve().parents[1]
        / "fixtures/collection/ambitious-sloth/bioimageio.yaml"
    )
    model = load_model(source, format_version="latest", perform_io_checks=False)
    assert isinstance(model, v0_5.ModelDescr)
    return model


@pytest.fixture
def onnx_weights_downloaded(
    fixed_volume_model: v0_5.ModelDescr,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Event]:
    weights = fixed_volume_model.weights.onnx
    assert weights is not None
    source = weights.source.absolute()
    assert isinstance(source, Path)
    cache_path = tmp_path / "download-cache"
    monkeypatch.setattr(spec_settings, "cache_path", cache_path)
    monkeypatch.setenv("BIOIMAGEIO_CACHE_PATH", str(cache_path))

    fetched = Event()

    class WeightsHandler(SimpleHTTPRequestHandler):
        def do_GET(self) -> None:
            super().do_GET()
            if self.path == f"/{source.name}":
                fetched.set()

    handler = partial(WeightsHandler, directory=source.parent)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            weights.source = HttpUrl(
                f"http://127.0.0.1:{server.server_port}/{source.name}"
            )
            yield fetched
        finally:
            server.shutdown()
            thread.join()


def test_gradio_adapter(
    tiny_conv_model: str,
    fixed_volume_model: v0_5.ModelDescr,
    onnx_weights_downloaded: Event,
):
    from bioimageio.core.remote_backends.gradio.client import GradioModelAdapter
    from bioimageio.core.remote_backends.gradio.server import main as gradio_server_main

    port = 7860
    if _is_port_in_use(port):
        with socket.socket() as sock:
            sock.bind(("", 0))
            _host, port = sock.getsockname()

    # The weights server already has a running thread in this process.
    server_process = multiprocessing.get_context("spawn").Process(
        target=gradio_server_main, kwargs={"port": port}
    )
    server_process.start()

    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(("localhost", port), timeout=1):
                    break
            except OSError:
                pass
            time.sleep(0.2)
        else:
            raise TimeoutError(f"gradio server did not become ready on port {port}")

        server_url = f"http://localhost:{port}/"
        prepared: list[tuple[GradioModelAdapter, Sample, Sample]] = []
        conv_model = load_model(
            tiny_conv_model, format_version="latest", perform_io_checks=False
        )
        for model in (conv_model, fixed_volume_model):
            sample = get_test_input_sample(model)
            # The adapter accepts inputs that are already preprocessed.
            create_prediction_pipeline(model).apply_preprocessing(sample)
            adapter = GradioModelAdapter(model, server=server_url)
            prepared.append((adapter, sample, get_test_output_sample(model)))

        # Exercise concurrent requests pooled across both loaded models.
        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_expected = {
                executor.submit(adapter.forward, sample.members): expected
                for adapter, sample, expected in prepared
                for _ in range(2)
            }

        for future, expected in future_to_expected.items():
            assert future.result() == expected.members

        for adapter, _, _ in prepared:
            summary = adapter.test()
            assert summary is not None
            assert summary.status == "passed", summary.display()
            if adapter.model_descr.weights.onnx is not None:
                assert any(
                    detail.status == "passed"
                    and detail.name == "Reproduce test outputs from test inputs (onnx)"
                    for detail in summary.details
                ), "Gradio did not validate the ONNX outputs"
        assert onnx_weights_downloaded.is_set(), "Gradio did not fetch ONNX weights"
    finally:
        server_process.terminate()
        server_process.join()


# def test_gradio_pipeline():
#     from bioimageio.core import Sample, load_model
#     from bioimageio.core.axis import AxisId, AxisInfo, AxisSize
#     from bioimageio.core.digest_spec import (
#         get_test_input_sample,
#         get_test_output_sample,
#     )
#     from bioimageio.core.remote_backends.gradio.client import GradioPredictionPipeline
#     from bioimageio.core.remote_backends.gradio.server import main as gradio_server_main

#     port = 7860
#     if _is_port_in_use(port):
#         sock = socket.socket()
#         sock.bind(("", 0))
#         _host, port = sock.getsockname()

#     server_process = Process(target=gradio_server_main, kwargs={"port": port})
#     server_process.start()

#     try:
#         deadline = time.monotonic() + 30
#         while time.monotonic() < deadline:
#             try:
#                 with socket.create_connection(("localhost", port), timeout=1):
#                     break
#             except OSError:
#                 pass
#             time.sleep(0.2)
#         else:
#             raise TimeoutError(f"gradio server did not become ready on port {port}")

#         server_url = f"http://localhost:{port}/"
#         prepared: list[tuple[str, GradioPredictionPipeline, Sample, Sample]] = []
#         for model_id in ("affable-shark", "ambitious-sloth"):
#             model = load_model(
#                 model_id, format_version="latest", perform_io_checks=False
#             )
#             sample = get_test_input_sample(
#                 model,
#                 repetitions=[
#                     (
#                         2,
#                         AxisInfo(
#                             id=AxisId("extra_dim"),
#                             type="index",
#                             size=AxisSize(min=2, max=2),
#                         ),
#                         [1.0, 0.8],
#                     )
#                 ],
#             )

#             logger.debug(
#                 "connecting prediction pipeline to {} for {}", server_url, model_id
#             )
#             pipeline = GradioPredictionPipeline(model, server=server_url)
#             prepared.append((model_id, pipeline, sample, get_test_output_sample(model)))

#         # Exercise concurrent requests pooled across both loaded models.
#         with ThreadPoolExecutor(max_workers=4) as executor:
#             futures = [
#                 (
#                     model_id,
#                     executor.submit(pp.predict_sample_with_blocking, sample_in),
#                     expected_out,
#                 )
#                 for model_id, pp, sample_in, expected_out in prepared
#             ]
#             for model_id, future, expected_out in futures:
#                 actual_out = future.result(timeout=20)[{AxisId("extra_dim"): 0}]
#                 assert actual_out == expected_out  # refine sample comparison

#         pipeline.close()
#     finally:
#         server_process.terminate()
#         server_process.join(timeout=20)


@pytest.mark.parametrize("with_blocking", [False, True])
def test_gradio_pipeline_direct(
    with_blocking: bool,
    tiny_conv_model: str,
    fixed_volume_model: v0_5.ModelDescr,
):
    from bioimageio.core.remote_backends.gradio.serializer import (
        GradioSampleSerializer,
    )
    from bioimageio.core.remote_backends.gradio.server import predict as server_predict

    def predict_direct(
        model_descr: AnyModelDescr,
        sample: Sample,
        *,
        blocksize: int | PerMember[PerAxis[int]] | None = None,
        skip_preprocessing: bool = False,
        skip_postprocessing: bool = False,
        skip_input_padding: bool = False,
        skip_output_cropping: bool = False,
        batch_size: int | None = None,
    ) -> Sample:
        """helper to use server predict function directly without going through the gradio server process"""
        serialized_model, sha256 = DescriptionSerializer.serialize_to_string_and_hash(
            model_descr
        )
        serialized_input_sample = GradioSampleSerializer.serialize_sample(sample)
        return GradioSampleSerializer.deserialize_sample(
            server_predict(
                model=serialized_model,
                sha256=str(sha256),
                input_sample=serialized_input_sample,
                blocksize=blocksize,
                skip_preprocessing=skip_preprocessing,
                skip_postprocessing=skip_postprocessing,
                skip_input_padding=skip_input_padding,
                skip_output_cropping=skip_output_cropping,
                batch_size=batch_size,
            )
        )

    conv_model = load_model(
        tiny_conv_model, format_version="latest", perform_io_checks=False
    )
    for model in (conv_model, fixed_volume_model):
        sample = get_test_input_sample(
            model,
            repetitions=[
                (
                    2,
                    AxisInfo(
                        id=AxisId("extra_dim"),
                        type="index",
                        size=AxisSize(min=2, max=2),
                    ),
                    [1.0, 0.8],
                )
            ],
        )
        expected_out = get_test_output_sample(model)

        direct_out = predict_direct(
            model,
            sample,
            blocksize=0 if with_blocking else None,
            batch_size=1 if with_blocking else None,
        )
        direct_out = direct_out.unstack_batch_multi_index(errors="ignore")[
            {AxisId("extra_dim"): 0}
        ]
        logger.info("direct prediction check for model {}", model.name)
        assert direct_out.members == expected_out.members, (
            direct_out.members,
            expected_out.members,
        )


@pytest.mark.parametrize("with_blocking", [False, True])
@pytest.mark.parametrize("with_server", [False, True])
def test_gradio_pipeline(
    with_blocking: bool,
    with_server: bool,
    shape_change_model: str,
    unet2d_expand_output_shape: str,
    unet2d_multi_tensor: str,
):
    from bioimageio.core.proc_setup import get_required_dataset_measures
    from bioimageio.core.remote_backends.gradio import server
    from bioimageio.core.remote_backends.gradio.client import (
        GradioPredictionPipeline,
    )
    from bioimageio.core.stat_calculators import compute_dataset_measures

    port = 7860

    if with_server:
        if _is_port_in_use(port):
            with socket.socket() as s:
                s.bind(("", 0))
                _host, port = s.getsockname()

        server_process = multiprocessing.Process(
            target=server.main, kwargs={"port": port, "devices": ["cpu"]}
        )
        server_process.start()
    else:
        server_process = None

    prepared: list[tuple[str, GradioPredictionPipeline, Sample, Sample]] = []
    try:
        if with_server:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                try:
                    with socket.create_connection(("localhost", port), timeout=1):
                        break
                except OSError:
                    pass
                time.sleep(0.2)
            else:
                raise TimeoutError(f"gradio server did not become ready on port {port}")

            server_url = f"http://localhost:{port}/"
        else:
            server_url = "run_in_client_process"

        for model_source in (
            shape_change_model,
            unet2d_expand_output_shape,
            unet2d_multi_tensor,
        ):
            model = load_model(
                model_source,
                format_version="latest",
                perform_io_checks=False,
                sha256=model_sha256(model_source),
            )
            statistics_sample = get_test_input_sample(model)
            input_sample = get_test_input_sample(
                model,
                repetitions=[
                    (
                        2,
                        AxisInfo(
                            id=AxisId("extra_dim"),
                            type="index",
                            size=AxisSize(min=2, max=2),
                        ),
                        [1.0, 0.8],
                    )
                ],
            )
            expected_out = get_test_output_sample(model)
            precomputed_statistics: Stat = {
                **compute_dataset_measures(
                    get_required_dataset_measures(model).pre, [statistics_sample]
                )
            }
            logger.debug(
                "connecting prediction pipeline to {} for {}", server_url, model_source
            )
            pipeline = GradioPredictionPipeline(
                model,
                server=server_url,
                precomputed_statistics=precomputed_statistics,
            )
            pipeline.load()
            server_status = pipeline.get_status()
            logger.info("Server status for model {}: {}", model_source, server_status)
            prepared.append((model_source, pipeline, input_sample, expected_out))

        executor = ThreadPoolExecutor(max_workers=4)
        try:
            futures = [
                (
                    model_source,
                    (
                        executor.submit(pp.predict_with_blocking, sample_in)
                        if with_blocking
                        else executor.submit(pp.predict_without_blocking, sample_in)
                    ),
                    expected_out_loop,
                )
                for model_source, pp, sample_in, expected_out_loop in prepared
            ]
            for _model_source, future, expected_out_loop in futures:
                actual_out = future.result(timeout=20).unstack_batch_multi_index(
                    errors="ignore"
                )[{AxisId("extra_dim"): 0}]
                assert actual_out.members == expected_out_loop.members

        finally:
            executor.shutdown(wait=True, cancel_futures=True)
    finally:
        logger.info("Closing prediction pipelines before shutting down gradio server")
        for model_source, pp, _, _ in prepared:
            try:
                pp.unload()
            except Exception:
                logger.exception(
                    "Failed to unload prediction pipeline for {}", model_source
                )

        logger.info("Terminating gradio server process on port {}", port)
        if server_process is not None and server_process.is_alive():
            server_process.terminate()
            server_process.join(timeout=10)

        if server_process is not None and server_process.is_alive():
            logger.warning(
                "Gradio server on port {} did not exit cleanly; force killing.", port
            )
            server_process.kill()
            server_process.join(timeout=10)

        assert server_process is None or not server_process.is_alive(), (
            "gradio server still alive after shutdown"
        )
        if server_process is not None:
            logger.info("gradio server exited with code {}", server_process.exitcode)
