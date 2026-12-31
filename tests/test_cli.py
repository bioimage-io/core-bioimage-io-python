import hashlib
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from pydantic import FilePath

from bioimageio.spec import settings
from tests.utils import model_sha256, reproduced_weight_formats


def test_server_cli_devices(monkeypatch: pytest.MonkeyPatch):
    from pydantic_settings import CliApp

    from bioimageio.core.cli import Bioimageio
    from bioimageio.core.remote_backends.gradio import server

    calls: list[tuple[int | None, list[str] | None]] = []

    def main(port: int | None = None, *, devices: list[str] | None = None) -> str:
        calls.append((port, devices))
        return "http://localhost:7861/"

    monkeypatch.setattr(server, "main", main)
    monkeypatch.setattr(
        "sys.argv", ["bioimageio", "server", "--port", "7861", "--devices", "cpu"]
    )
    _ = CliApp.run(Bioimageio)
    assert calls == [(7861, ["cpu"])]


def test_get_stat_calculates_measures_after_preprocessing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from bioimageio.core import cli
    from bioimageio.core.common import MemberId
    from bioimageio.core.proc_ops import Clip
    from bioimageio.core.sample import Sample
    from bioimageio.core.stat_measures import DatasetMean, DatasetMeasure
    from bioimageio.core.tensor import Tensor

    member = MemberId("input")
    clip = Clip(input=member, output=member, min=0.0, max=1.0)
    measure = DatasetMean(member_id=member, preceding_ops=(clip,))

    def required_measures(_: object) -> tuple[set[DatasetMeasure], set[DatasetMeasure]]:
        return {measure}, set()

    monkeypatch.setattr(cli, "get_required_dataset_measures", required_measures)
    sample = Sample(
        id=None,
        members={member: Tensor(np.asarray([[0.0, 10.0]]), dims=("batch", "x"))},
        stat={},
    )
    stat = cli._get_stat(  # pyright: ignore[reportPrivateUsage]
        None,  # pyright: ignore[reportArgumentType]
        [sample],
        dataset_length=1,
        stats_path=tmp_path / "stats.yaml",
        dataset_fits_in_memory=False,
    )
    value = stat[measure]
    assert isinstance(value, Tensor)
    np.testing.assert_allclose(value.to_numpy(), 0.5)


def run_subprocess(
    commands: Sequence[str], **kwargs: Any
) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(
        commands,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        check=False,
        **kwargs,
    )


def source_sha_args(source: str) -> list[str]:
    sha: str | None = model_sha256(source)
    if sha is None and (path := Path(source)).is_file():
        sha = hashlib.sha256(path.read_bytes()).hexdigest()

    return ["--sha256", str(sha)] if sha is not None else []


@pytest.mark.parametrize(
    "command",
    ["validate-format", "update-format", "update-hashes"],
)
def test_cli_source_sha256(
    command: str,
    unet2d_nuclei_broad_model_old: str,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("BIOIMAGEIO_COLLECTION_HTTP_PATTERN", "[]")
    source = unet2d_nuclei_broad_model_old
    extra_args = ["--no-perform-io-checks"] if command == "validate-format" else []
    valid = run_subprocess(
        ["bioimageio", command, source, *source_sha_args(source), *extra_args]
    )
    assert valid.returncode == 0, valid.stdout

    invalid = run_subprocess(["bioimageio", command, source, "--sha256", "0" * 64])
    assert invalid.returncode != 0
    assert "sha256" in invalid.stdout.lower(), invalid.stdout


@pytest.mark.parametrize("source", ["model.yaml", "example-model"])
@pytest.mark.parametrize(
    "command",
    ["ValidateFormatCmd", "TestCmd", "PackageCmd", "PredictCmd", "AddWeightsCmd"],
)
def test_cli_source_sha256_forwarded(
    command: str, source: str, monkeypatch: pytest.MonkeyPatch
):
    from bioimageio.core import cli
    from bioimageio.spec.common import Sha256

    load = Mock()
    monkeypatch.setattr(cli, "load_description", load)
    options: dict[str, Any] = {"source": source, "sha256": "a" * 64}
    if command == "PackageCmd":
        options["path"] = Path("output.zip")
    elif command == "AddWeightsCmd":
        options["output"] = Path("output.zip")

    cmd = getattr(cli, command)(**options)
    _ = cmd.descr
    assert load.call_args.args == (source,)
    assert load.call_args.kwargs["sha256"] == Sha256("a" * 64)


def test_cli_source_sha256_collection_id_rejects_mismatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from genericache import DigestMismatch

    from bioimageio.core import cli
    from bioimageio.spec._internal import io, io_utils
    from bioimageio.spec._internal._settings import Settings

    settings = Settings(
        cache_path=tmp_path,
        collection_http_pattern=(
            "https://example.org/{bioimageio_id}/bioimageio.yaml",
        ),
    )
    monkeypatch.setattr(io_utils, "settings", settings)
    monkeypatch.setattr(io, "settings", settings)

    def fetch_model(*args: Any, **kwargs: Any):
        return iter([b"model"])

    fetch = Mock(side_effect=fetch_model)
    monkeypatch.setattr(io, "_fetch_url", fetch)
    cmd = cli.ValidateFormatCmd.model_validate(
        {"source": "example-model", "sha256": "a" * 64, "perform-io-checks": False}
    )
    with pytest.raises(DigestMismatch):
        _ = cmd.descr

    assert str(fetch.call_args.args[0]) == (
        "https://example.org/example-model/bioimageio.yaml"
    )


def test_cli_source_sha256_uses_remote_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from bioimageio.core import cli
    from bioimageio.spec._internal import io
    from bioimageio.spec._internal._settings import Settings

    content = b"type: model\nformat_version: 0.5.0\n"
    fetch = Mock(return_value=iter([content]))
    monkeypatch.setattr(io, "settings", Settings(cache_path=tmp_path))
    monkeypatch.setattr(io, "_fetch_url", fetch)
    options = {
        "source": "https://example.org/model.yaml",
        "sha256": hashlib.sha256(content).hexdigest(),
        "perform-io-checks": False,
    }
    for _ in range(2):
        _ = cli.ValidateFormatCmd.model_validate(options).descr

    fetch.assert_called_once()


@pytest.mark.parametrize("command", ["UpdateFormatCmd", "UpdateHashesCmd"])
def test_cli_update_sha256_preserves_output(
    command: str, unet2d_nuclei_broad_model_old: str
):
    from bioimageio.core import cli
    from bioimageio.spec import dump_description

    source = unet2d_nuclei_broad_model_old
    sha = source_sha_args(source)[1]
    cmd = getattr(cli, command)
    original = cmd(source=source).updated
    checked = cmd(source=source, sha256=sha).updated
    assert dump_description(checked) == dump_description(original)
    assert checked.root == original.root


def test_cli_predict_example_sha256(unet2d_nuclei_broad_model: str, tmp_path: Path):
    source = unet2d_nuclei_broad_model
    result = run_subprocess(
        ["bioimageio", "predict", source, "--example", *source_sha_args(source)],
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stdout
    assert result.stdout.count("--sha256=") >= 2, result.stdout


@pytest.mark.parametrize(
    "weight_args,expected_formats",
    [
        pytest.param([], {"onnx", "pytorch_state_dict"}, id="all"),
        pytest.param(
            ["--weight_format", "pytorch_state_dict"],
            {"pytorch_state_dict"},
            id="pytorch_state_dict",
        ),
    ],
)
def test_cli_test_weight_formats(
    weight_args: list[str],
    expected_formats: set[str],
    tiny_conv_model_with_onnx: str,
    tmp_path: Path,
):
    source = tiny_conv_model_with_onnx
    summary = tmp_path / "summary.json"
    ret = run_subprocess(
        [
            "bioimageio",
            "test",
            source,
            *weight_args,
            "--summary",
            "display",
            "--summary",
            str(summary),
            *source_sha_args(source),
        ],
        cwd=tmp_path,
    )
    assert ret.returncode == 0, ret.stdout
    assert reproduced_weight_formats(summary) == expected_formats


def test_cli_pytorch_export(tiny_conv_model: str, tmp_path: Path):
    exported = tmp_path / "exported"
    conversion = run_subprocess(
        [
            "bioimageio",
            "add-weights",
            tiny_conv_model,
            str(exported),
            "--source-format",
            "pytorch_state_dict",
            "--target-format",
            "pytorch_export",
        ],
        cwd=tmp_path,
    )
    assert conversion.returncode == 0, conversion.stdout
    assert (exported / "weights.pt2").is_file(), conversion.stdout

    summary = tmp_path / "summary.json"
    ret = run_subprocess(
        [
            "bioimageio",
            "test",
            str(exported),
            "--weight-format",
            "pytorch_export",
            "--devices",
            "cpu",
            "--summary",
            str(summary),
        ],
        cwd=tmp_path,
    )
    assert ret.returncode == 0, ret.stdout
    assert reproduced_weight_formats(summary) == {"pytorch_export"}


@pytest.mark.parametrize(
    "args",
    [
        ["--help"],
        # ["bench", "--help"],  # TODO re-enable when bech branch is merged
        ["add-weights", "unet2d_nuclei_broad_model", "converted.zip"],
        [
            "package",
            "unet2d_nuclei_broad_model",
            "output.zip",
            "--weight_format",
            "pytorch_state_dict",
        ],
        ["package", "unet2d_nuclei_broad_model", "output.zip"],
        ["predict", "--example", "tiny_conv_model"],
        ["update-format", "unet2d_nuclei_broad_model_old"],
        ["update-hashes", "unet2d_nuclei_broad_model_old", "--output=stdout"],
        ["update-hashes", "unet2d_nuclei_broad_model_old"],
    ],
)
def test_cli(
    args: list[str],
    unet2d_nuclei_broad_model: str,
    unet2d_nuclei_broad_model_old: str,
    tiny_conv_model: str,
    tmp_path: Path,
):
    models = {
        "unet2d_nuclei_broad_model": unet2d_nuclei_broad_model,
        "unet2d_nuclei_broad_model_old": unet2d_nuclei_broad_model_old,
        "tiny_conv_model": tiny_conv_model,
    }
    resolved_args = [models.get(arg, arg) for arg in args]
    for source in models.values():
        if source in resolved_args:
            resolved_args.extend(source_sha_args(source))

    ret = run_subprocess(["bioimageio", *resolved_args], cwd=tmp_path)
    assert ret.returncode == 0, ret.stdout


# TODO: re-enable when bech branch is merged
# def test_bench_cli_arguments(
#     monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
# ):
#     from bioimageio.core import cli

#     def find_streamlit(name: str) -> ModuleSpec:
#         assert name == "streamlit"
#         return ModuleSpec(name, loader=None)

#     monkeypatch.setattr(cli, "find_spec", find_streamlit)
#     command: list[str] = []

#     def run_streamlit(
#         args: Sequence[str], *, check: bool
#     ) -> subprocess.CompletedProcess[str]:
#         command.extend(args)
#         assert not check
#         args_list = list(args)
#         state_path = Path(args_list[args_list.index("--state-path") + 1])
#         _ = state_path.write_text(
#             json.dumps(
#                 {
#                     "server": "https://final.example.com",
#                     "data": ["final data.npy"],
#                     "model": ["final-model"],
#                 }
#             ),
#             encoding="utf-8",
#         )
#         return subprocess.CompletedProcess(args, 0)

#     monkeypatch.setattr(subprocess, "run", run_streamlit)
#     with pytest.raises(SystemExit) as exit_info:
#         cli.BenchCmd(
#             server="https://example.com",
#             data=["a.npy", "b.npy"],
#             model=["model-a", "model-b"],
#         ).cli_cmd()

#     assert exit_info.value.code == 0
#     state_arg_index = command.index("--state-path")
#     assert command[state_arg_index - 1] == "--"
#     assert command[state_arg_index + 2 :] == [
#         "--server",
#         "https://example.com",
#         "--data",
#         "a.npy",
#         "--data",
#         "b.npy",
#         "--model",
#         "model-a",
#         "--model",
#         "model-b",
#     ]
#     assert (
#         "bioimageio bench --server https://final.example.com "
#         + "--data 'final data.npy' --model final-model"
#         in capsys.readouterr().out
#     )

#     def interrupt_streamlit(
#         args: Sequence[str], *, check: bool
#     ) -> subprocess.CompletedProcess[str]:
#         del args, check
#         raise KeyboardInterrupt

#     monkeypatch.setattr(subprocess, "run", interrupt_streamlit)
#     cli.BenchCmd(model=["fallback-model"]).cli_cmd()
#     assert "bioimageio bench --model fallback-model" in capsys.readouterr().out


def test_empty_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from bioimageio.spec._internal import io
    from bioimageio.spec.utils import empty_cache, get_reader

    cache_path = tmp_path / "cache"
    monkeypatch.setattr(settings, "cache_path", cache_path)
    monkeypatch.setattr(io, "_fetch_url", Mock(return_value=iter([b"cached content"])))

    assert not cache_path.exists()
    _ = get_reader("https://example.com")
    assert len([fn for fn in cache_path.iterdir() if fn.suffix != ".lock"]) == 1
    empty_cache()
    assert list(cache_path.iterdir()) == []


@pytest.mark.parametrize("args", [["test", "stardist_wrong_shape"]])
def test_cli_fails(args: list[str], stardist_wrong_shape: FilePath):
    resolved_args = [
        str(stardist_wrong_shape) if arg == "stardist_wrong_shape" else arg
        for arg in args
    ]
    resolved_args.extend(source_sha_args(str(stardist_wrong_shape)))
    ret = run_subprocess(["bioimageio", *resolved_args])
    assert ret.returncode == 1, ret.stdout


def _test_cli_predict_single(
    model_source: str, tmp_path: Path, extra_cmd_args: Sequence[str] = ()
):
    from bioimageio.spec import load_model_description

    model = load_model_description(
        model_source, format_version="latest", sha256=model_sha256(model_source)
    )
    assert model.inputs[0].test_tensor is not None
    in_path = tmp_path / "in.npy"
    _ = in_path.write_bytes(model.inputs[0].test_tensor.get_reader().read())
    out_path = tmp_path / "out.npy"
    cmd = (
        [
            "bioimageio",
            "predict",
            str(model_source),
            "--inputs",
            str(in_path),
            "--outputs",
            str(out_path),
        ]
        + source_sha_args(model_source)
        + list(extra_cmd_args)
    )
    ret = run_subprocess(cmd)
    assert ret.returncode == 0, ret.stdout
    assert out_path.exists()


def test_cli_predict_single(tiny_conv_model: str, tmp_path: Path):
    _test_cli_predict_single(tiny_conv_model, tmp_path)


def test_cli_predict_single_with_weight_format(tiny_conv_model: str, tmp_path: Path):
    _test_cli_predict_single(
        tiny_conv_model,
        tmp_path,
        ["--weight-format", "pytorch_state_dict"],
    )


def _test_cli_predict_multiple(
    model_source: str, tmp_path: Path, extra_cmd_args: Sequence[str] = ()
):
    in_folder = tmp_path / "inputs"
    in_folder.mkdir()
    out_folder = tmp_path / "outputs"
    out_folder.mkdir()
    out_file_pattern = "im-{sample_id}.npy"
    inputs: list[str] = []
    expected_outputs: dict[Path, np.ndarray] = {}
    data = np.arange(64, dtype=np.uint8).reshape(1, 1, 8, 8)
    for i in range(3):
        input_path = in_folder / f"im-{i}.npy"
        image = data + i
        np.save(input_path, image)
        inputs.extend(["--inputs", str(input_path)])
        expected_outputs[out_folder / out_file_pattern.format(sample_id=i)] = (
            2 * image + 1
        )

    cmd = (
        [
            "bioimageio",
            "predict",
            model_source,
            *inputs,
            "--outputs",
            str(out_folder / out_file_pattern),
        ]
        + source_sha_args(model_source)
        + list(extra_cmd_args)
    )
    ret = run_subprocess(cmd)
    assert ret.returncode == 0, ret.stdout

    for out_path, expected in expected_outputs.items():
        np.testing.assert_array_equal(np.load(out_path), expected)


def test_cli_predict_multiple(tiny_conv_model: str, tmp_path: Path):
    _test_cli_predict_multiple(tiny_conv_model, tmp_path)


def test_cli_predict_multiple_with_weight_format(tiny_conv_model: str, tmp_path: Path):
    _test_cli_predict_multiple(
        tiny_conv_model,
        tmp_path,
        ["--weight-format", "pytorch_state_dict"],
    )
