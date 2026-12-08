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
from tests.utils import model_sha256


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


@pytest.mark.parametrize(
    "command",
    ["ValidateFormatCmd", "TestCmd", "PackageCmd", "PredictCmd", "AddWeightsCmd"],
)
def test_cli_source_sha256_forwarded(
    command: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from bioimageio.core import cli
    from bioimageio.spec.common import Sha256

    load = Mock()
    monkeypatch.setattr(cli, "load_description", load)
    source = tmp_path / "model.yaml"
    source.touch()
    options: dict[str, Any] = {"source": str(source), "sha256": "a" * 64}
    if command == "PackageCmd":
        options["path"] = Path("output.zip")
    elif command == "AddWeightsCmd":
        options["output"] = Path("output.zip")

    cmd = getattr(cli, command)(**options)
    _ = cmd.descr
    assert load.call_args.args == (source,)
    assert load.call_args.kwargs["sha256"] == Sha256("a" * 64)


def test_cli_source_sha256_collection_id(monkeypatch: pytest.MonkeyPatch):
    from bioimageio.core import cli
    from bioimageio.spec.common import Sha256

    url = "https://example.org/model.yaml"
    monkeypatch.setattr(
        cli, "lookup_from_index", Mock(return_value=(url, {"sha256": Sha256("b" * 64)}))
    )
    load = Mock()
    monkeypatch.setattr(cli, "load_description", load)
    cmd = cli.ValidateFormatCmd.model_validate(
        {"source": "example-model", "sha256": "a" * 64, "perform-io-checks": False}
    )
    _ = cmd.descr
    assert str(load.call_args.args[0]) == url
    assert load.call_args.kwargs["sha256"] == Sha256("a" * 64)


def test_cli_source_sha256_collection_id_rejects_mismatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from genericache import DigestMismatch

    from bioimageio.core import cli
    from bioimageio.spec._internal import io
    from bioimageio.spec._internal._settings import Settings

    monkeypatch.setattr(
        cli,
        "lookup_from_index",
        Mock(return_value=("https://example.org/model.yaml", {})),
    )
    monkeypatch.setattr(io, "settings", Settings(cache_path=tmp_path))
    monkeypatch.setattr(io, "_fetch_url", Mock(return_value=iter([b"model"])))
    cmd = cli.ValidateFormatCmd.model_validate(
        {"source": "example-model", "sha256": "a" * 64, "perform-io-checks": False}
    )
    with pytest.raises(DigestMismatch):
        _ = cmd.descr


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
    "args",
    [
        ["--help"],
        # ["bench", "--help"],  # TODO re-enable when bech branch is merged
        ["add-weights", "unet2d_nuclei_broad_model", "tmp_path"],
        [
            "package",
            "unet2d_nuclei_broad_model",
            "output.zip",
            "--weight_format",
            "pytorch_state_dict",
        ],
        ["package", "unet2d_nuclei_broad_model", "output.zip"],
        ["predict", "--example", "unet2d_nuclei_broad_model"],
        [
            "test",
            "unet2d_nuclei_broad_model",
            "--weight_format",
            "pytorch_state_dict",
        ],
        ["test", "unet2d_nuclei_broad_model"],
        ["update-format", "unet2d_nuclei_broad_model_old"],
        ["update-hashes", "unet2d_nuclei_broad_model_old", "--output=stdout"],
        ["update-hashes", "unet2d_nuclei_broad_model_old"],
    ],
)
def test_cli(
    args: list[str],
    unet2d_nuclei_broad_model: str,
    unet2d_nuclei_broad_model_old: str,
    tmp_path: Path,
):
    resolved_args = [
        (
            unet2d_nuclei_broad_model
            if arg == "unet2d_nuclei_broad_model"
            else (
                unet2d_nuclei_broad_model_old
                if arg == "unet2d_nuclei_broad_model_old"
                else (
                    arg.replace("tmp_path", str(tmp_path)) if "tmp_path" in arg else arg
                )
            )
        )
        for arg in args
    ]
    for source in (unet2d_nuclei_broad_model, unet2d_nuclei_broad_model_old):
        if source in resolved_args:
            resolved_args.extend(source_sha_args(source))

    ret = run_subprocess(["bioimageio", *resolved_args])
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


def test_empty_cache(tmp_path: Path, unet2d_nuclei_broad_model: str):
    from bioimageio.spec.utils import empty_cache, get_reader

    origingal_cache_path = settings.cache_path
    try:
        settings.cache_path = tmp_path / "cache"
        assert not settings.cache_path.exists()
        _ = get_reader("https://example.com")
        assert (
            len([fn for fn in settings.cache_path.iterdir() if fn.suffix != ".lock"])
            == 1
        )
        empty_cache()
        assert (
            len([fn for fn in settings.cache_path.iterdir() if fn.suffix != ".lock"])
            == 0
        )
    finally:
        settings.cache_path = origingal_cache_path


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


def test_cli_predict_single(unet2d_nuclei_broad_model: Path, tmp_path: Path):
    _test_cli_predict_single(str(unet2d_nuclei_broad_model), tmp_path)


def test_cli_predict_single_with_weight_format(
    unet2d_nuclei_broad_model: Path, tmp_path: Path
):
    _test_cli_predict_single(
        str(unet2d_nuclei_broad_model),
        tmp_path,
        ["--weight-format", "pytorch_state_dict"],
    )


def _test_cli_predict_multiple(
    model_source: str, tmp_path: Path, extra_cmd_args: Sequence[str] = ()
):
    n_images = 3
    if "/unet2d_nuclei_broad/" in model_source:
        shape = (1, 1, 512, 512)
        expected_shape = (1, 1, 512, 512)
    else:
        shape = (1, 1, 128, 128)
        expected_shape = (1, 1, 128, 128)

    in_folder = tmp_path / "inputs"
    in_folder.mkdir()
    out_folder = tmp_path / "outputs"
    out_folder.mkdir()
    out_file_pattern = "im-{sample_id}.npy"
    inputs: list[str] = []
    expected_outputs: list[Path] = []
    for i in range(n_images):
        input_path = in_folder / f"im-{i}.npy"
        im = np.random.randint(0, 255, size=shape).astype("uint8")
        np.save(input_path, im)
        inputs.extend(["--inputs", str(input_path)])
        expected_outputs.append(out_folder / out_file_pattern.format(sample_id=i))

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

    for out_path in expected_outputs:
        assert out_path.exists()
        assert np.load(out_path).shape == expected_shape


def test_cli_predict_multiple(unet2d_nuclei_broad_model: Path, tmp_path: Path):
    _test_cli_predict_multiple(str(unet2d_nuclei_broad_model), tmp_path)


def test_cli_predict_multiple_with_weight_format(
    unet2d_nuclei_broad_model: Path, tmp_path: Path
):
    _test_cli_predict_multiple(
        str(unet2d_nuclei_broad_model),
        tmp_path,
        ["--weight-format", "pytorch_state_dict"],
    )
