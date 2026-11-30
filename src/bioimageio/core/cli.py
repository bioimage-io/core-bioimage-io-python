"""bioimageio CLI

Note: Some docstrings use a hair space ' '
      to place the added '(default: ...)' on a new line.
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
from abc import ABC
from argparse import RawTextHelpFormatter
from collections.abc import Iterable, Mapping, Sequence
from difflib import SequenceMatcher
from functools import cached_property, partial
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from pprint import pformat, pprint
from tempfile import TemporaryDirectory
from typing import (
    Annotated,
    Any,
    Literal,
)

import numpy as np
import rich.markdown
from loguru import logger
from pydantic import (
    AliasChoices,
    BaseModel,
    Field,
    PlainSerializer,
    WithJsonSchema,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    CliApp,
    CliPositionalArg,
    CliSettingsSource,
    CliSubCommand,
    JsonConfigSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)
from tqdm import tqdm
from typing_extensions import assert_never

import bioimageio.spec
from bioimageio.core import __version__
from bioimageio.spec import (
    AnyModelDescr,
    InvalidDescr,
    ResourceDescr,
    load_description,
    save_bioimageio_package,
    save_bioimageio_package_as_folder,
    save_bioimageio_yaml_only,
    settings,
    update_format,
    update_hashes,
)
from bioimageio.spec._internal.io import is_yaml_value
from bioimageio.spec._internal.io_utils import open_bioimageio_yaml
from bioimageio.spec._internal.types import FormatVersionPlaceholder, NotEmpty
from bioimageio.spec.common import PermissiveFileSource
from bioimageio.spec.dataset import DatasetDescr
from bioimageio.spec.model import ModelDescr, v0_4, v0_5
from bioimageio.spec.notebook import NotebookDescr
from bioimageio.spec.utils import (
    empty_cache,
    ensure_description_is_model,
    get_reader,
    write_yaml,
)

from ._prediction_pipeline import (
    create_prediction_pipeline,
    create_remote_prediction_pipeline,
)
from ._utils import compare
from .commands import WeightFormatArgAll, WeightFormatArgAny, package, test
from .common import MemberId, SampleId, SupportedWeightsFormat
from .digest_spec import create_sample_for_model, get_member_ids
from .io import load_stat, save_sample, save_stat
from .proc_setup import get_required_dataset_measures
from .remote_backends import create_remote_model_adapter
from .sample import Sample
from .stat_calculators import compute_dataset_measures
from .stat_measures import Measure, MeasureValue, Stat
from .weight_converters._add_weights import add_weights

WEIGHT_FORMAT_ALIASES = AliasChoices(
    "weight-format",
    "weights-format",
    "weight_format",
    "weights_format",
)


class CmdBase(BaseModel, use_attribute_docstrings=True, cli_implicit_flags=True):
    pass


class ArgMixin(BaseModel, use_attribute_docstrings=True, cli_implicit_flags=True):
    pass


class WithSummaryLogging(ArgMixin):
    summary: list[Literal["display"] | Path] = Field(
        default_factory=lambda: ["display"],
        examples=[
            Path("summary.md"),
            Path("bioimageio_summaries/"),
            ["display", Path("summary.md")],
        ],
    )
    """Display the validation summary or save it as JSON, Markdown or HTML.
    The format is chosen based on the suffix: `.json`, `.md`, `.html`.
    If a folder is given (path w/o suffix) the summary is saved in all formats.
    Choose/add `"display"` to render the validation summary to the terminal.
    """

    def log(self, descr: ResourceDescr | InvalidDescr):
        _ = descr.validation_summary.log(self.summary)


class WithSource(ArgMixin):
    source: CliPositionalArg[str]
    """Url/path to a (folder with a) bioimageio.yaml/rdf.yaml file
    or a bioimage.io resource identifier, e.g. 'affable-shark'"""

    @cached_property
    def descr(self):
        return load_description(self.source)

    @property
    def descr_id(self) -> str:
        """a more user-friendly description id
        (replacing legacy ids with their nicknames)
        """
        if isinstance(self.descr, InvalidDescr):
            return str(
                (self.descr.model_extra or {}).get("id")
                or (self.descr.model_extra or {}).get("name", "unknown")
            )

        nickname = None
        if (
            isinstance(self.descr.config, v0_5.Config)
            and (bio_config := self.descr.config.bioimageio)
            and bio_config.model_extra is not None
        ):
            nickname = bio_config.model_extra.get("nickname")

        return str(nickname or self.descr.id or self.descr.name)


class ValidateFormatCmd(CmdBase, WithSource, WithSummaryLogging):
    """Validate the meta data format of a bioimageio resource."""

    perform_io_checks: bool = Field(
        settings.perform_io_checks, alias="perform-io-checks"
    )
    """Wether or not to perform validations that requires downloading remote files.
    Note: Default value is set by `BIOIMAGEIO_PERFORM_IO_CHECKS` environment variable.
    """

    @cached_property
    def descr(self):
        return load_description(self.source, perform_io_checks=self.perform_io_checks)

    def cli_cmd(self):
        self.log(self.descr)
        sys.exit(
            0
            if self.descr.validation_summary.status in ("valid-format", "passed")
            else 1
        )


class TestCmd(CmdBase, WithSource, WithSummaryLogging):
    """Test a bioimageio resource (beyond meta data formatting)."""

    weight_format: WeightFormatArgAll = Field(
        "all",
        alias="weight-format",
        validation_alias=WEIGHT_FORMAT_ALIASES,
    )
    """The weight format to limit testing to.

    (only relevant for model resources)"""

    devices: list[str] | None = Field(
        None, validation_alias=AliasChoices("devices", "device")
    )
    """Device(s) to use"""

    runtime_env: Literal["currently-active", "as-described"] | Path = Field(
        "currently-active", alias="runtime-env"
    )
    """The python environment to run the tests in
        - `"currently-active"`: use active Python interpreter
        - `"as-described"`: generate a conda environment YAML file based on the model
            weights description.
        - A path to a conda environment YAML.
          Note: The `bioimageio.core` dependency will be added automatically if not present.
    """

    working_dir: Path | None = Field(None, alias="working-dir")
    """(for debugging) Directory to save any temporary files."""

    determinism: Literal["seed_only", "full"] = "seed_only"
    """Modes to improve reproducibility of test outputs."""

    stop_early: bool = Field(
        False, alias="stop-early", validation_alias=AliasChoices("stop-early", "x")
    )
    """Do not run further subtests after a failed one."""

    format_version: FormatVersionPlaceholder | str = Field(
        "discover", alias="format-version"
    )
    """The format version to use for testing.
        - 'latest': Use the latest implemented format version for the given resource type (may trigger auto updating)
        - 'discover': Use the format version as described in the resource description
        - '0.4', '0.5', ...: Use the specified format version (may trigger auto updating)
    """

    def cli_cmd(self):
        sys.exit(
            test(
                self.descr,
                weight_format=self.weight_format,
                devices=self.devices,
                summary=self.summary,
                runtime_env=self.runtime_env,
                determinism=self.determinism,
                format_version=self.format_version,
                working_dir=self.working_dir,
            )
        )


class PackageCmd(CmdBase, WithSource, WithSummaryLogging):
    """Save a resource's metadata with its associated files."""

    path: CliPositionalArg[Path]
    """The path to write the (zipped) package to.
    If it does not have a `.zip` suffix
    this command will save the package as an unzipped folder instead."""

    weight_format: WeightFormatArgAll = Field(
        "all",
        alias="weight-format",
        validation_alias=WEIGHT_FORMAT_ALIASES,
    )
    """The weight format to include in the package (for model descriptions only)."""

    def cli_cmd(self):
        if isinstance(self.descr, InvalidDescr):
            self.log(self.descr)
            raise TypeError(f"Invalid {self.descr.type} description.")

        sys.exit(
            package(
                self.descr,
                self.path,
                weight_format=self.weight_format,
            )
        )


def _get_stat(
    model_descr: AnyModelDescr,
    dataset: Iterable[Sample],
    dataset_length: int,
    stats_path: Path,
    dataset_fits_in_memory: bool,
) -> Stat:
    req_dataset_meas, _ = get_required_dataset_measures(model_descr)
    if not req_dataset_meas:
        return {}

    req_dataset_meas, _ = get_required_dataset_measures(model_descr)

    if stats_path.exists():
        logger.info("loading precomputed dataset measures from {}", stats_path)
        stat = load_stat(stats_path)
        for m in req_dataset_meas:
            if m not in stat:
                raise ValueError(f"Missing {m} in {stats_path}")

        return stat

    values = compute_dataset_measures(
        req_dataset_meas,
        tqdm(
            dataset,
            total=dataset_length,
            desc="precomputing dataset stats",
            unit="sample",
        ),
        dataset_fits_in_memory=dataset_fits_in_memory,
    )
    stat: dict[Measure, MeasureValue] = {k: v for k, v in values.items()}
    save_stat(stat, stats_path)
    return stat


class UpdateCmdBase(CmdBase, WithSource, ABC):
    output: Literal["display", "stdout"] | Path = "display"
    """Output updated bioimageio.yaml to the terminal or write to a file.
    Notes:
    - `"display"`: Render to the terminal with syntax highlighting.
    - `"stdout"`: Write to sys.stdout without syntax highligthing.
      (More convenient for copying the updated bioimageio.yaml from the terminal.)
    """

    diff: bool | Path = Field(True, alias="diff")
    """Output a diff of original and updated bioimageio.yaml.
    If a given path has an `.html` extension, a standalone HTML file is written,
    otherwise the diff is saved in unified diff format (pure text).
    """

    exclude_unset: bool = Field(True, alias="exclude-unset")
    """Exclude fields that have not explicitly be set."""

    exclude_defaults: bool = Field(False, alias="exclude-defaults")
    """Exclude fields that have the default value (even if set explicitly)."""

    @cached_property
    def updated(self) -> ResourceDescr | InvalidDescr:
        raise NotImplementedError

    def cli_cmd(self):
        original_yaml = open_bioimageio_yaml(self.source).unparsed_content
        assert isinstance(original_yaml, str)
        stream = StringIO()

        save_bioimageio_yaml_only(
            self.updated,
            stream,
            exclude_unset=self.exclude_unset,
            exclude_defaults=self.exclude_defaults,
        )
        updated_yaml = stream.getvalue()

        diff = compare(
            original_yaml.split("\n"),
            updated_yaml.split("\n"),
            diff_format=(
                "html"
                if isinstance(self.diff, Path) and self.diff.suffix == ".html"
                else "unified"
            ),
        )

        if isinstance(self.diff, Path):
            _ = self.diff.write_text(diff, encoding="utf-8")
        elif self.diff:
            console = rich.console.Console()
            diff_md = f"## Diff\n\n````````diff\n{diff}\n````````"
            console.print(rich.markdown.Markdown(diff_md))

        if isinstance(self.output, Path):
            if self.output.suffix in (".yaml", ".yml"):
                _ = self.output.write_text(updated_yaml, encoding="utf-8")
                logger.info(f"written updated description to {self.output}")
            elif isinstance(self.updated, InvalidDescr):
                raise ValueError(
                    f"Cannot save invalid description package to {self.output}."
                    + " To save the metadata only, choose an output with a '.yaml' extension."
                )

            elif not self.output.suffix:
                _ = save_bioimageio_package_as_folder(
                    self.updated, output_path=self.output
                )
            else:
                _ = save_bioimageio_package(self.updated, output_path=self.output)

        elif self.output == "display":
            updated_md = f"## Updated bioimageio.yaml\n\n```yaml\n{updated_yaml}\n```"
            rich.console.Console().print(rich.markdown.Markdown(updated_md))
        elif self.output == "stdout":
            print(updated_yaml)
        else:
            assert_never(self.output)

        if isinstance(self.updated, InvalidDescr):
            logger.warning("Update resulted in invalid description")
            _ = self.updated.validation_summary.display()


class UpdateFormatCmd(UpdateCmdBase):
    """Update the metadata format to the latest format version."""

    exclude_defaults: bool = Field(True, alias="exclude-defaults")
    """Exclude fields that have the default value (even if set explicitly).

    Note:
        The update process sets most unset fields explicitly with their default value.
    """

    perform_io_checks: bool = Field(
        settings.perform_io_checks, alias="perform-io-checks"
    )
    """Wether or not to attempt validation that may require file download.
    If `True` file hash values are added if not present."""

    @cached_property
    def updated(self):
        return update_format(
            self.source,
            exclude_defaults=self.exclude_defaults,
            perform_io_checks=self.perform_io_checks,
        )


class UpdateHashesCmd(UpdateCmdBase):
    """Create a bioimageio.yaml description with updated file hashes."""

    @cached_property
    def updated(self):
        return update_hashes(self.source)


class PredictCmd(CmdBase, WithSource):
    """Run inference on your data with a bioimage.io model."""

    @cached_property
    def descr(self):
        return load_description(self.source, perform_io_checks=False)

    inputs: NotEmpty[list[str | NotEmpty[list[str]]]] = Field(
        default_factory=lambda: ["{input_id}/001.tif"],
        validation_alias=AliasChoices("inputs", "input"),
    )
    """Model input sample paths (for each input tensor)

    The input paths are expected to have shape...
     - (n_samples,) or (n_samples,1) for models expecting a single input tensor
     - (n_samples,) containing the substring '{input_id}', or
     - (n_samples, n_model_inputs) to provide each input tensor path explicitly.

    All substrings that are replaced by metadata from the model description:
    - '{model_id}'
    - '{input_id}'

    Example inputs to process sample 'a' and 'b'
    for a model expecting a 'raw' and a 'mask' input tensor:
    --inputs="[[\\"a_raw.tif\\",\\"a_mask.tif\\"],[\\"b_raw.tif\\",\\"b_mask.tif\\"]]"
    (Note that JSON double quotes need to be escaped.)

    Alternatively a `bioimageio-cli.yaml` (or `bioimageio-cli.json`) file
    may provide the arguments, e.g.:
    ```yaml
    predict:
        inputs:
        - [a_raw.tif, a_mask.tif]
        - [b_raw.tif, b_mask.tif]
    ```

    `.npy` and any file extension supported by imageio are supported.
     Aavailable formats are listed at
    https://imageio.readthedocs.io/en/stable/formats/index.html#all-formats.
    Some formats have additional dependencies.

     
    """

    outputs: str | NotEmpty[tuple[str, ...]] = Field(
        "outputs_{model_id}/{output_id}/{sample_id}.tif",
        validation_alias=AliasChoices("outputs", "output"),
    )
    """Model output path pattern (per output tensor)

    All substrings that are replaced:
    - '{model_id}' (from model description)
    - '{output_id}' (from model description)
    - '{sample_id}' (extracted from input paths)

     """

    overwrite: bool = False
    """allow overwriting existing output files"""

    blockwise: bool | int = False
    """Process inputs blockwise

    - If an integer is given, it is used as the blocksize parameter 'n' for blockwise processing.
    The blockize parameter determines the block size along axes with parameterized input size
    by adding n*step_size to the minimum valid input size.
    - If `True`, the blocksize parameter is set to 10.
    - If `False`, inputs are processed as a whole without blocking.

     """

    stats: Annotated[
        Path,
        WithJsonSchema({"type": "string"}),
        PlainSerializer(lambda p: p.as_posix(), return_type=str),
    ] = Path("precomputed_statistics.json")
    """path to dataset statistics
    (will be written if it does not exist
    and the model requires statistical dataset measures)
     """

    preview: bool = False
    """preview which files would be processed
    and what outputs would be generated."""

    weight_format: WeightFormatArgAny = Field(
        "any",
        alias="weight-format",
        validation_alias=WEIGHT_FORMAT_ALIASES,
    )
    """The weight format to use."""

    devices: list[str] | None = Field(
        None, validation_alias=AliasChoices("devices", "device")
    )
    """Device(s) to use"""

    server: str | None = None
    """The URL or Hugging Face space name of a running bioimageio (gradio) server instance to use as a remote backend for prediction."""

    pre_post_processing_location: Literal["local", "remote"] = Field(
        "local", alias="pre-post-processing-location"
    )
    """Where to run preprocessing/postprocessing operations when using `--server`.

    - `local`: Run preprocessing/postprocessing locally and only model inference on the server.
    - `remote`: Run preprocessing/postprocessing on the server as well.

     
    """

    dataset_fits_in_memory: bool = False
    """Allow dataset statistics to be computed in memory.

    Note: Currently this only makes a difference for quantiles that are estimated from sample quantiles for OOM computation.
    """

    example: bool = False
    """generate and run an example

    1. downloads example model inputs
    2. creates a `{model_id}_example` folder
    3. writes input arguments to `{model_id}_example/bioimageio-cli.yaml`
    4. executes a preview dry-run
    5. executes prediction with example input

     
    """

    def _example(self):
        model_descr = ensure_description_is_model(self.descr)
        input_ids = get_member_ids(model_descr.inputs)
        example_inputs = (
            model_descr.sample_inputs
            if isinstance(model_descr, v0_4.ModelDescr)
            else [
                t
                for ipt in model_descr.inputs
                if (t := ipt.sample_tensor or ipt.test_tensor)
            ]
        )
        if not example_inputs:
            raise ValueError(f"{self.descr_id} does not specify any example inputs.")

        inputs001: list[str] = []
        example_path = Path(f"{self.descr_id}_example")
        example_path.mkdir(exist_ok=True)

        for t, src in zip(input_ids, example_inputs):
            reader = get_reader(src)
            dst = Path(f"{example_path}/{t}/001{reader.suffix}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            inputs001.append(dst.as_posix())
            with dst.open("wb") as f:
                shutil.copyfileobj(reader, f)

        inputs = [inputs001]
        output_pattern = f"{example_path}/outputs/{{output_id}}/{{sample_id}}.tif"

        bioimageio_cli_path = example_path / YAML_FILE
        stats_file = "precomputed_statistics.json"
        stats = (example_path / stats_file).as_posix()
        cli_example_args = {
            "inputs": inputs,
            "outputs": output_pattern,
            "stats": stats_file,
            "blockwise": self.blockwise,
        }
        assert is_yaml_value(cli_example_args), cli_example_args
        write_yaml(
            cli_example_args,
            bioimageio_cli_path,
        )

        yaml_file_content = None

        # escaped double quotes
        inputs_json = json.dumps(inputs)
        inputs_escaped = inputs_json.replace('"', r"\"")
        source_escaped = self.source.replace('"', r"\"")

        def get_example_command(preview: bool, escape: bool = False):
            q: str = '"' if escape else ""

            return [
                "bioimageio",
                "predict",
                # --no-preview not supported for py=3.8
                *(["--preview"] if preview else []),
                "--overwrite",
                f"--blockwise={self.blockwise}",
                f"--stats={q}{stats}{q}",
                f"--inputs={q}{inputs_escaped if escape else inputs_json}{q}",
                f"--outputs={q}{output_pattern}{q}",
                f"{q}{source_escaped if escape else self.source}{q}",
            ]

        if Path(YAML_FILE).exists():
            logger.info(
                "temporarily removing '{}' to execute example prediction", YAML_FILE
            )
            yaml_file_content = Path(YAML_FILE).read_bytes()
            Path(YAML_FILE).unlink()

        try:
            _ = subprocess.run(get_example_command(True), check=True)
            _ = subprocess.run(get_example_command(False), check=True)
        finally:
            if yaml_file_content is not None:
                _ = Path(YAML_FILE).write_bytes(yaml_file_content)
                logger.debug("restored '{}'", YAML_FILE)

        print(
            "🎉 Sucessfully ran example prediction!\n"
            + "To predict the example input using the CLI example config file"
            + f" {example_path / YAML_FILE}, execute `bioimageio predict` from {example_path}:\n"
            + f"$ cd {example_path!s}\n"
            + f'$ bioimageio predict "{source_escaped}"\n\n'
            + "Alternatively run the following command"
            + " in the current workind directory, not the example folder:\n$ "
            + " ".join(get_example_command(False, escape=True))
            + f"\n(note that a local '{JSON_FILE}' or '{YAML_FILE}' may interfere with this)"
        )

    def cli_cmd(self):
        try:
            for out_sample, out_path in self._yield_predictions(self.blockwise):
                _ = save_sample(out_path, out_sample)
        except Exception as e:
            if not self.blockwise:
                raise RuntimeError(
                    f"Prediction failed ({e}).\nConsider using blockwise processing, "
                    + "e.g. with `--blockwise=10` to process inputs in blocks."
                ) from e
            raise

    def _yield_predictions(self, blockwise: bool | int):
        if self.example:
            return self._example()

        model_descr = ensure_description_is_model(self.descr)

        input_ids = get_member_ids(model_descr.inputs)
        output_ids = get_member_ids(model_descr.outputs)

        minimum_input_ids = tuple(
            str(ipt.id) if isinstance(ipt, v0_5.InputTensorDescr) else str(ipt.name)
            for ipt in model_descr.inputs
            if not isinstance(ipt, v0_5.InputTensorDescr) or not ipt.optional
        )
        maximum_input_ids = tuple(
            str(ipt.id) if isinstance(ipt, v0_5.InputTensorDescr) else str(ipt.name)
            for ipt in model_descr.inputs
        )

        def expand_inputs(i: int, ipt: str | Sequence[str]) -> tuple[str, ...]:
            if isinstance(ipt, str):
                ipts = tuple(
                    ipt.format(model_id=self.descr_id, input_id=t) for t in input_ids
                )
            else:
                ipts = tuple(
                    p.format(model_id=self.descr_id, input_id=t)
                    for t, p in zip(input_ids, ipt)
                )

            if len(set(ipts)) < len(ipts):
                if len(minimum_input_ids) == len(maximum_input_ids):
                    n = len(minimum_input_ids)
                else:
                    n = f"{len(minimum_input_ids)}-{len(maximum_input_ids)}"

                raise ValueError(
                    f"[input sample #{i}] Include '{{input_id}}' in path pattern or explicitly specify {n} distinct input paths (got {ipt})"
                )

            if len(ipts) < len(minimum_input_ids):
                raise ValueError(
                    f"[input sample #{i}] Expected at least {len(minimum_input_ids)} inputs {minimum_input_ids}, got {ipts}"
                )

            if len(ipts) > len(maximum_input_ids):
                raise ValueError(
                    f"Expected at most {len(maximum_input_ids)} inputs {maximum_input_ids}, got {ipts}"
                )

            return ipts

        inputs = [expand_inputs(i, ipt) for i, ipt in enumerate(self.inputs, start=1)]

        sample_paths_in = [
            {
                t: Path(p) if isinstance(p, str) and Path(p).exists() else p
                for t, p in zip(input_ids, ipts)
            }
            for ipts in inputs
        ]

        sample_ids = _get_sample_ids(sample_paths_in)

        def expand_outputs():
            if isinstance(self.outputs, str):
                try:
                    outputs = [
                        tuple(
                            Path(
                                self.outputs.format(
                                    model_id=self.descr_id, output_id=t, sample_id=s
                                )
                            )
                            for t in output_ids
                        )
                        for s in sample_ids
                    ]
                except Exception as e:
                    raise ValueError(
                        f"Failed to expand output path pattern '{self.outputs}' with model_id={self.descr_id}, output_id={output_ids}, sample_id={sample_ids}: {e}"
                    ) from e
            else:
                outputs = [
                    tuple(
                        Path(p.format(model_id=self.descr_id, output_id=t, sample_id=s))
                        for t, p in zip(output_ids, self.outputs)
                    )
                    for s in sample_ids
                ]
            # check for distinctness and correct number within each output sample
            for i, out in enumerate(outputs, start=1):
                if len(set(out)) < len(out):
                    raise ValueError(
                        f"[output sample #{i}] Include '{{output_id}}' in path pattern or explicitly specify {len(output_ids)} distinct output paths (got {out})"
                    )

                if len(out) != len(output_ids):
                    raise ValueError(
                        f"[output sample #{i}] Expected {len(output_ids)} outputs {output_ids}, got {out}"
                    )

            # check for distinctness across all output samples
            all_output_paths = [p for out in outputs for p in out]
            if len(set(all_output_paths)) < len(all_output_paths):
                raise ValueError(
                    "Output paths are not distinct across samples. "
                    + "Make sure to include '{{sample_id}}' in the output path pattern."
                )

            return outputs

        outputs = expand_outputs()

        sample_paths_out = [
            {
                MemberId(t): Path(p) if isinstance(p, str) and Path(p).exists() else p
                for t, p in zip(output_ids, out)
            }
            for out in outputs
        ]

        if not self.overwrite:
            for sample_paths in sample_paths_out:
                for p in sample_paths.values():
                    if p.exists():
                        raise FileExistsError(
                            f"{p} already exists. use --overwrite to (re-)write outputs anyway."
                        )
        if self.preview:
            print("🛈 bioimageio prediction preview structure:")
            pprint(
                {
                    "{sample_id}": {
                        "inputs": {"{input_id}": "<input path>"},
                        "outputs": {"{output_id}": "<output path>"},
                    }
                }
            )
            print("🔎 bioimageio prediction preview output:")
            pprint(
                {
                    s: {"inputs": sp_in, "outputs": sp_out}
                    for s, sp_in, sp_out in zip(
                        sample_ids, sample_paths_in, sample_paths_out
                    )
                }
            )
            return

        def input_dataset(stat: Stat):
            for s, sp_in in zip(sample_ids, sample_paths_in):
                yield create_sample_for_model(
                    model=model_descr,
                    inputs=sp_in,
                    stat=stat,
                    sample_id=s,
                )

        stat: dict[Measure, MeasureValue] = dict(
            _get_stat(
                model_descr,
                input_dataset({}),
                len(sample_ids),
                self.stats,
                dataset_fits_in_memory=self.dataset_fits_in_memory,
            ).items()
        )

        if self.server is not None and self.pre_post_processing_location == "remote":
            pp = create_remote_prediction_pipeline(
                model_descr, server=self.server, precomputed_statistics=stat
            )
        else:
            if self.server is None:
                model_adapter = None
            else:
                assert self.pre_post_processing_location == "local"
                model_adapter = create_remote_model_adapter(
                    model_descr, server=self.server
                )

            pp = create_prediction_pipeline(
                model_descr,
                weight_format=None
                if self.weight_format == "any"
                else self.weight_format,
                devices=self.devices,
                model_adapter=model_adapter,
                fixed_dataset_statistics=stat,
            )

        if blockwise:
            predict_method = partial(
                pp.predict_with_blocking,
                ns=None if isinstance(blockwise, bool) else blockwise,
            )
        else:
            predict_method = pp.predict_without_blocking

        with pp:
            for sample_in, sp_out in tqdm(
                zip(input_dataset(dict(stat)), sample_paths_out),
                total=len(inputs),
                desc=f"predict with {self.descr_id}",
                unit="sample",
            ):
                if self.blockwise is False and not isinstance(
                    pp.model_description, v0_4.ModelDescr
                ):
                    try:
                        _ = pp.model_description.validate_input_tensors(
                            {m: t.to_numpy() for m, t in sample_in.members.items()}
                        )
                    except Exception as e:
                        logger.warning(
                            "Input sample '{}' failed validation for whole-sample prediction: {}\n"
                            + "Consider using blockwise processing, e.g. with `--blockwise=10` to process inputs in blocks.",
                            sample_in.id,
                            e,
                        )

                yield (predict_method(sample_in), sp_out)


class PredictBlockArtifactsCmd(PredictCmd):
    """Command to inspect block artifacts by subtracting the combined, blockwise predictions from a whole sample prediction.

    Note:
        - This command intentionally uses a small blocksize (default: 1) to create block artifacts for testing purposes.
        - Typical sources of block artifacts include:
            - Described halo is smaller than the model's receptive field
            - Normalization layers inside the network cannot aggregate statistics over the whole sample.
    """

    blockwise: Literal[True] | int = 1
    """Process inputs blockwise

    - If an integer is given, it is used as the blocksize parameter 'n' for blockwise processing.
    The blockize parameter determines the block size along axes with parameterized input size
    by adding n*step_size to the minimum valid input size.
    - If `True`, the blocksize parameter is set to 10.

    Defaults to a small blocksize to intentionally create block artifacts for testing purposes.
     """

    def cli_cmd(self):
        for (out_sample, out_path), (out_sample_blockwise, _) in zip(
            self._yield_predictions(False), self._yield_predictions(self.blockwise)
        ):
            diff_sample = self._subtract_samples(out_sample, out_sample_blockwise)
            for k, v_a in out_sample.stat.items():
                v_b = out_sample_blockwise.stat.get(k)
                if v_b is None:
                    logger.error(
                        "measure '{}' not found in blockwise prediction statistics", k
                    )
                elif not np.not_equal(v_a, v_b):
                    logger.error(
                        "measure '{}' has different values (whole sample!=blockwise):  {}!={}",
                        k,
                        v_a,
                        v_b,
                    )

            _ = save_sample(out_path, diff_sample)

    @staticmethod
    def _subtract_samples(a: Sample, b: Sample) -> Sample:
        return Sample(
            members={t: a.members[t] - b.members[t] for t in a.members},
            id=a.id,
            stat=a.stat,
        )


class AddWeightsCmd(CmdBase, WithSource, WithSummaryLogging):
    """Add additional weights to a model description by converting from available formats."""

    output: CliPositionalArg[Path]
    """The path to write the updated model package to."""

    source_format: SupportedWeightsFormat | None = Field(None, alias="source-format")
    """Exclusively use these weights to convert to other formats."""

    target_format: SupportedWeightsFormat | None = Field(None, alias="target-format")
    """Exclusively add this weight format."""

    verbose: bool = False
    """Log more (error) output."""

    tracing: bool = True
    """Allow tracing when converting pytorch_state_dict to torchscript
    (still uses scripting if possible)."""

    def cli_cmd(self):
        model_descr = ensure_description_is_model(self.descr)
        if isinstance(model_descr, v0_4.ModelDescr):
            raise TypeError(
                f"model format {model_descr.format_version} not supported."
                + " Please update the model first."
            )
        updated_model_descr = add_weights(
            model_descr,
            output_path=self.output,
            source_format=self.source_format,
            target_format=self.target_format,
            verbose=self.verbose,
            allow_tracing=self.tracing,
        )
        self.log(updated_model_descr)


class EmptyCacheCmd(CmdBase):
    """Empty the bioimageio cache directory."""

    def cli_cmd(self):
        empty_cache()


class CompareCmd(CmdBase):
    """Launch the BioImage.IO model prediction comparison app."""

    port: int | None = None
    """Port for the Streamlit app. If omitted, use Streamlit's configured default."""

    server: str | None = None
    """Remote inference server URL or Hugging Face Space name."""

    data: list[str] = Field(default_factory=list)
    """Data path or URL. May be specified multiple times."""

    model: list[str] = Field(default_factory=list)
    """Model ID, URL, or path. May be specified multiple times."""

    def cli_cmd(self) -> None:
        if find_spec("bioimageio.compare") is None:
            raise ImportError(
                "bioimageio.compare is required for the `compare` command, but is not installed."
                + "Install it with: `pip install 'bioimageio.compare'`."
            )
        compare_spec = find_spec("bioimageio.compare.app")
        if compare_spec is None or compare_spec.origin is None:
            raise ImportError("Could not locate the bioimageio.compare app.")

        app = Path(compare_spec.origin)
        streamlit_args = [] if self.port is None else ["--server.port", str(self.port)]
        result: subprocess.CompletedProcess[Any] | None = None
        interrupted = False
        with TemporaryDirectory(prefix="bioimageio-compare-") as temp_dir:
            state_path = Path(temp_dir) / "state.json"
            app_args = ["--state-path", str(state_path)]
            if self.server is not None:
                app_args.extend(("--server", self.server))
            for source in self.data:
                app_args.extend(("--data", source))
            for source in self.model:
                app_args.extend(("--model", source))

            try:
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "streamlit",
                        "run",
                        str(app),
                        *streamlit_args,
                        "--",
                        *app_args,
                    ],
                    check=False,
                )
            except KeyboardInterrupt:
                interrupted = True
            finally:
                state = self
                if state_path.is_file():
                    try:
                        state = CompareCmd.model_validate_json(
                            state_path.read_text(encoding="utf-8")
                        )
                    except ValueError as exc:
                        logger.warning(
                            "Could not read final bioimageio.compare state: {}", exc
                        )

                command = ["bioimageio", "compare"]
                if self.port is not None:
                    command.extend(("--port", str(self.port)))
                if state.server is not None:
                    command.extend(("--server", state.server))
                for source in state.data:
                    command.extend(("--data", source))
                for source in state.model:
                    command.extend(("--model", source))

                print(
                    "\nRecreate this bioimageio.compare session with:\n  "
                    + shlex.join(command),
                    flush=True,
                )

        if interrupted:
            return

        assert result is not None
        sys.exit(result.returncode)


class ServerCmd(CmdBase):
    """Start a server to connect to with remote model adapters or remote prediction pipelines."""

    backend: Literal["gradio"] = "gradio"
    """The remote backend to use."""

    port: int | None = None
    """The port to start the server on. If not given, a free port will be used."""

    devices: list[str] | None = Field(
        None, validation_alias=AliasChoices("devices", "device")
    )
    """Devices to use for model inference. Defaults to automatic selection."""

    def cli_cmd(self) -> None:
        try:
            if self.backend == "gradio":
                from .remote_backends.gradio.server import main
            else:
                assert_never(self.backend)
        except ImportError as e:
            raise ImportError(
                f"{self.backend.capitalize()} is not installed. Please install the '{self.backend}-server' extra to use this command,"
                + f" e.g. with `pip install bioimageio.core[{self.backend}-server]`."
            ) from e

        local_server_url = main(port=self.port, devices=self.devices)
        logger.info(
            "{} server shutdown at {}", self.backend.capitalize(), local_server_url
        )


JSON_FILE = "bioimageio-cli.json"
YAML_FILE = "bioimageio-cli.yaml"


class Bioimageio(
    BaseSettings,
    cli_implicit_flags=True,
    cli_parse_args=True,
    cli_prog_name="bioimageio",
    cli_use_class_docs_for_groups=True,
    use_attribute_docstrings=True,
):
    """bioimageio - CLI for bioimage.io resources 🦒"""

    model_config = SettingsConfigDict(
        json_file=JSON_FILE,
        yaml_file=YAML_FILE,
    )

    validate_format: CliSubCommand[ValidateFormatCmd] = Field(alias="validate-format")
    """Check a resource's metadata format"""

    test: CliSubCommand[TestCmd]
    """Test a bioimageio resource (beyond meta data formatting)"""

    package: CliSubCommand[PackageCmd]
    """Package a resource"""

    predict: CliSubCommand[PredictCmd]
    """Predict with a model resource"""

    predict_block_artifacts: CliSubCommand[PredictBlockArtifactsCmd] = Field(
        alias="predict-block-artifacts"
    )
    """Save the difference between predicting blowise and whole sample to check for block artifacts."""

    update_format: CliSubCommand[UpdateFormatCmd] = Field(alias="update-format")
    """Update the metadata format"""

    update_hashes: CliSubCommand[UpdateHashesCmd] = Field(alias="update-hashes")
    """Create a bioimageio.yaml description with updated file hashes."""

    add_weights: CliSubCommand[AddWeightsCmd] = Field(alias="add-weights")
    """Add additional weights to a model description by converting from available formats."""

    empty_cache: CliSubCommand[EmptyCacheCmd] = Field(alias="empty-cache")
    """Empty the bioimageio cache directory."""

    compare: CliSubCommand[CompareCmd]
    """Launch the model prediction comparison app."""

    server: CliSubCommand[ServerCmd]
    """Start a server to connect to with remote model adapters or remote prediction pipelines."""

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        cli: CliSettingsSource[BaseSettings] = CliSettingsSource(
            settings_cls,
            cli_parse_args=True,
            formatter_class=RawTextHelpFormatter,
        )
        sys_args = pformat(sys.argv)
        logger.info("starting CLI with arguments:\n{}", sys_args)
        return (
            cli,
            init_settings,
            YamlConfigSettingsSource(settings_cls),
            JsonConfigSettingsSource(settings_cls),
        )

    @model_validator(mode="before")
    @classmethod
    def _log(cls, data: Any):
        logger.info(
            "loaded CLI input:\n{}",
            pformat({k: v for k, v in data.items() if v is not None}),
        )
        return data

    def cli_cmd(self) -> None:
        logger.info(
            "executing CLI command:\n{}",
            pformat({k: v for k, v in self.model_dump().items() if v is not None}),
        )
        _ = CliApp.run_subcommand(self)


assert isinstance(Bioimageio.__doc__, str)
Bioimageio.__doc__ += f"""

library versions:
  bioimageio.core {__version__}
  bioimageio.spec {bioimageio.spec.__version__}

spec format versions:
        model RDF {ModelDescr.implemented_format_version}
      dataset RDF {DatasetDescr.implemented_format_version}
     notebook RDF {NotebookDescr.implemented_format_version}

"""


def _get_sample_ids(
    input_paths: Sequence[Mapping[MemberId, PermissiveFileSource]],
) -> Sequence[SampleId]:
    """Get sample ids for given input paths, based on the common path per sample.

    Falls back to sample01, samle02, etc..."""

    matcher = SequenceMatcher()

    def get_common_seq(seqs: Sequence[Sequence[str]]) -> Sequence[str]:
        """extract a common sequence from multiple sequences
        (order sensitive; strips whitespace and slashes)
        """
        common = seqs[0]

        for seq in seqs[1:]:
            if not seq:
                continue
            matcher.set_seqs(common, seq)
            i, _, size = matcher.find_longest_match()
            common = common[i : i + size]

        if isinstance(common, str):
            common = common.strip().strip("/")
        else:
            common = [cs for c in common if (cs := c.strip().strip("/"))]

        if not common:
            raise ValueError(f"failed to find common sequence for {seqs}")

        return common

    def get_shorter_diff(seqs: Sequence[Sequence[str]]) -> list[Sequence[str]]:
        """get a shorter sequence whose entries are still unique
        (order sensitive, not minimal sequence)
        """
        min_seq_len = min(len(s) for s in seqs)
        # cut from the start
        for start in range(min_seq_len - 1, -1, -1):
            shortened = [s[start:] for s in seqs]
            if len(set(shortened)) == len(seqs):
                min_seq_len -= start
                break
        else:
            seen: set[Sequence[str]] = set()
            dupes = [s for s in seqs if s in seen or seen.add(s)]
            raise ValueError(f"Found duplicate entries {dupes}")

        # cut from the end
        for end in range(min_seq_len - 1, 1, -1):
            shortened = [s[:end] for s in shortened]
            if len(set(shortened)) == len(seqs):
                break

        return shortened

    full_tensor_ids = [
        sorted(
            p.resolve().with_suffix("").as_posix() if isinstance(p, Path) else str(p)
            for p in input_sample_paths.values()
        )
        for input_sample_paths in input_paths
    ]
    try:
        long_sample_ids = [get_common_seq(t) for t in full_tensor_ids]
        sample_ids = get_shorter_diff(long_sample_ids)
    except ValueError as e:
        raise ValueError(f"failed to extract sample ids: {e}")

    return sample_ids
