import json
import subprocess
from collections.abc import Sequence
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import FilePath

from bioimageio.spec import settings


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


@pytest.mark.parametrize(
    "args",
    [
        ["--help"],
        ["compare", "--help"],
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
    ret = run_subprocess(["bioimageio", *resolved_args])
    assert ret.returncode == 0, ret.stdout


@pytest.mark.parametrize("port", [None, 8765])
def test_compare_cli_arguments(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    port: int | None,
):
    from bioimageio.core import cli

    app_path = Path("/path/to/bioimageio/compare/app.py")

    def find_compare(name: str) -> ModuleSpec | None:
        if name == "bioimageio.compare":
            return ModuleSpec(name, loader=None, origin="/path/to/compare/__init__.py")
        if name == "bioimageio.compare.app":
            return ModuleSpec(name, loader=None, origin=str(app_path))
        return None

    monkeypatch.setattr(cli, "find_spec", find_compare)
    command: list[str] = []

    def run_streamlit(
        args: Sequence[str], *, check: bool
    ) -> subprocess.CompletedProcess[str]:
        command.extend(args)
        assert not check
        args_list = list(args)
        state_path = Path(args_list[args_list.index("--state-path") + 1])
        _ = state_path.write_text(
            json.dumps(
                {
                    "server": "https://final.example.com",
                    "data": ["final data.npy"],
                    "model": ["final-model"],
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", run_streamlit)
    with pytest.raises(SystemExit) as exit_info:
        cli.CompareCmd(
            port=port,
            server="https://example.com",
            data=["a.npy", "b.npy"],
            model=["model-a", "model-b"],
        ).cli_cmd()

    assert exit_info.value.code == 0
    assert command[4] == str(app_path)
    if port is None:
        assert "--server.port" not in command
    else:
        port_arg_index = command.index("--server.port")
        assert command[port_arg_index + 1] == str(port)
        assert port_arg_index < command.index("--")
    state_arg_index = command.index("--state-path")
    assert command[state_arg_index - 1] == "--"
    assert command[state_arg_index + 2 :] == [
        "--server",
        "https://example.com",
        "--data",
        "a.npy",
        "--data",
        "b.npy",
        "--model",
        "model-a",
        "--model",
        "model-b",
    ]
    assert (
        "bioimageio compare "
        + ("" if port is None else f"--port {port} ")
        + "--server https://final.example.com "
        + "--data 'final data.npy' --model final-model"
        in capsys.readouterr().out
    )

    def interrupt_streamlit(
        args: Sequence[str], *, check: bool
    ) -> subprocess.CompletedProcess[str]:
        del args, check
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess, "run", interrupt_streamlit)
    cli.CompareCmd(model=["fallback-model"]).cli_cmd()
    assert "bioimageio compare --model fallback-model" in capsys.readouterr().out


@pytest.mark.parametrize("missing", ["package", "app", "origin"])
def test_compare_cli_missing_app(monkeypatch: pytest.MonkeyPatch, missing: str):
    from bioimageio.core import cli

    def find_compare(name: str) -> ModuleSpec | None:
        if name == "bioimageio.compare":
            return None if missing == "package" else ModuleSpec(name, loader=None)
        if name == "bioimageio.compare.app":
            if missing == "app":
                return None
            return ModuleSpec(name, loader=None)
        raise AssertionError(f"Unexpected module: {name}")

    monkeypatch.setattr(cli, "find_spec", find_compare)
    message = "not installed" if missing == "package" else "Could not locate"
    with pytest.raises(ImportError, match=message):
        cli.CompareCmd().cli_cmd()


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
    ret = run_subprocess(["bioimageio", *resolved_args])
    assert ret.returncode == 1, ret.stdout


def _test_cli_predict_single(
    model_source: str, tmp_path: Path, extra_cmd_args: Sequence[str] = ()
):
    from bioimageio.spec import load_model_description

    model = load_model_description(model_source, format_version="latest")
    assert model.inputs[0].test_tensor is not None
    in_path = tmp_path / "in.npy"
    _ = in_path.write_bytes(model.inputs[0].test_tensor.get_reader().read())
    out_path = tmp_path / "out.npy"
    cmd = [
        "bioimageio",
        "predict",
        str(model_source),
        "--inputs",
        str(in_path),
        "--outputs",
        str(out_path),
    ] + list(extra_cmd_args)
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

    cmd = [
        "bioimageio",
        "predict",
        model_source,
        *inputs,
        "--outputs",
        str(out_folder / out_file_pattern),
    ] + list(extra_cmd_args)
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
