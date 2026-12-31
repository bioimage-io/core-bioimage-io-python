from __future__ import annotations

import traceback
from collections.abc import Callable
from importlib import import_module
from typing import cast

from loguru import logger
from pydantic import DirectoryPath

from bioimageio.spec import (
    InvalidDescr,
    load_model_description,
    save_bioimageio_package_as_folder,
)
from bioimageio.spec.model.v0_5 import ModelDescr, SpecificWeightsDescr, WeightsFormat

from .._resource_tests import load_description_and_test
from ..backends import TorchscriptUnavailableError
from ..common import SupportedWeightsFormat

_CONVERSIONS: tuple[
    tuple[WeightsFormat, SupportedWeightsFormat, str, str, dict[str, bool]], ...
] = (
    ("pytorch_state_dict", "pytorch_export", "pytorch_to_export", "weights.pt2", {}),
    (
        "pytorch_state_dict",
        "torchscript",
        "pytorch_to_torchscript",
        "weights_torchscript.pt",
        {"use_tracing": False},
    ),
    (
        "pytorch_state_dict",
        "torchscript",
        "pytorch_to_torchscript",
        "weights_torchscript_traced.pt",
        {"use_tracing": True},
    ),
    ("pytorch_state_dict", "onnx", "pytorch_to_onnx", "weights.onnx", {}),
    ("torchscript", "onnx", "torchscript_to_onnx", "weights.onnx", {}),
)


def add_weights(
    model_descr: ModelDescr,
    *,
    output_path: DirectoryPath,
    source_format: WeightsFormat | None = None,
    target_format: WeightsFormat | None = None,
    verbose: bool = False,
    allow_tracing: bool = True,
) -> ModelDescr | InvalidDescr:
    """Convert model weights to other formats and add them to the model description.

    Args:
        output_path: Path to save the updated model package to.
        source_format: Convert from a specific weights format.
                       By default, choose from the available formats.
        target_format: Convert to a specific weights format.
                       By default, attempt to convert to all missing formats.
        verbose: Log more information about conversion errors.
        allow_tracing: Convert to TorchScript by tracing if scripting fails.

    Returns:
        A model copy stored at `output_path` with any newly converted weights and
        their validation results.
    """
    if not isinstance(model_descr, ModelDescr):
        if model_descr.type == "model" and not isinstance(model_descr, InvalidDescr):
            raise TypeError(
                f"Model format {model_descr.format} is not supported, please update"
                + f" model to format {ModelDescr.implemented_format_version} first."
            )

        raise TypeError(type(model_descr))

    if source_format == "torchscript" or target_format == "torchscript":
        from ..backends.torchscript_backend import get_torchscript_api

        if source_format == "torchscript":
            _ = get_torchscript_api("load")
        if target_format == "torchscript":
            try:
                _ = get_torchscript_api("script")
            except TorchscriptUnavailableError:
                if not allow_tracing:
                    raise

                _ = get_torchscript_api("trace")

    output_path = save_bioimageio_package_as_folder(
        model_descr, output_path=output_path
    )
    model_descr = load_model_description(
        output_path, perform_io_checks=False, format_version="latest"
    )
    available = (
        set(model_descr.weights.available_formats)
        if source_format is None
        else {source_format}
    )
    missing = (
        model_descr.weights.missing_formats
        if target_format is None
        else {target_format}
    )

    added: list[SupportedWeightsFormat] = []
    for source, target, module, filename, options in _CONVERSIONS:
        if source not in available or target not in missing:
            continue
        if options.get("use_tracing") and not allow_tracing:
            continue

        logger.info("Attempting to convert '{}' weights to '{}'.", source, target)
        try:
            convert = cast(
                Callable[..., SpecificWeightsDescr],
                import_module(f".{module}", __package__).convert,
            )
            kwargs = {**options, "verbose": verbose} if target == "onnx" else options
            weights = convert(model_descr, output_path / filename, **kwargs)
        except TorchscriptUnavailableError as exc:
            logger.info("Skipping TorchScript conversion. {}", exc)
        except Exception as exc:
            if verbose:
                traceback.print_exception(exc)

            logger.error(exc)
        else:
            setattr(model_descr.weights, target, weights)
            available.add(target)
            missing.discard(target)
            added.append(target)

    if missing:
        logger.warning(
            "Conversion from {} to {} failed or is unavailable.", available, missing
        )

    if not added:
        logger.warning("failed to add any converted weights")
        return model_descr

    logger.info("added weights formats {}", added)
    _ = save_bioimageio_package_as_folder(model_descr, output_path=output_path)
    tested = load_model_description(
        output_path, format_version="latest", perform_io_checks=True
    )
    for weight_format in added:
        result = load_description_and_test(
            tested, weight_format=weight_format, expected_type="model"
        )
        if isinstance(result, InvalidDescr):
            return result
        assert isinstance(result, ModelDescr)
        tested = result

    if tested.validation_summary.status != "passed":
        logger.error(
            "The updated model description at {} did not pass testing.", output_path
        )

    return tested
