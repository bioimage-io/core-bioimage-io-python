"""utils to test bioimageio.core"""

import os
from collections.abc import Sequence
from typing import Any, Protocol

import pytest

from bioimageio.spec.common import Sha256

EXAMPLE_DESCRIPTIONS_URL = (
    "https://raw.githubusercontent.com/bioimage-io/spec-bioimage-io/"
    "e2f9f83a2692fea334465270c53ce36327e94bb6/example_descriptions/"
)

MODEL_SHA256 = {
    "models/stardist_example_model/v0_4.bioimageio.yaml": "cd03a26e915c8d3b4943407818ced81bbb29a6d9a785df6bd0c5b6f03f5e75b7",
    "models/upsample_test_model/v0_4.bioimageio.yaml": "fcca42884f68dc45fd522da71517f1103daa69cbb2a5e3742e2d4d3c04f488be",
    "models/stardist_example_model/rdf_wrong_shape_v0_4.yaml": "bf57848a5b73b24732d676afed599b07b138caf2bb10ec978dd1f8b49b981fa1",
    "models/stardist_example_model/rdf_wrong_shape2_v0_4.yaml": "3b4d81fb5f27a32883e8bdd5bbc0b618d5465c1f7b4ce2dca195d1b353bc0cee",
    "models/unet2d_diff_output_shape/bioimageio.yaml": "9883a63e670cdb6b6f30b341aba844cab1ebea884151aeb5463bc098871d66b4",
    "models/unet2d_nuclei_broad/expand_output_shape.bioimageio.yaml": "f5df39bd167bfde0e1ee40787c1396c8d2e214191b52795ebe5836f459a624ac",
    "models/unet2d_fixed_shape/v0_4.bioimageio.yaml": "9c3e373bf968475a61f07913a3f345f11c9001ff237e33f83a1bfbbb42196b1f",
    "models/unet2d_keras_tf2/v0_4.bioimageio.yaml": "c324ae51dab21fc666d84d1b898d439d73f74c0ada5b3700ca0f23e85af739ec",
    "models/unet2d_keras_tf/v0_4.bioimageio.yaml": "1e5c5a1ee554603664a4b4681e0d4243d488858312e20693e1b7a465dba5e410",
    "models/unet2d_multi_tensor/bioimageio.yaml": "008169b7d59104055928f96b2a852470cdf0fbf33a3412a59ff6cb1742fb0f5c",
    "models/unet2d_nuclei_broad/v0_4_9.bioimageio.yaml": "41b201bd4cb61cc28c5cd92794b0919fefd4fefa1f38d3d3e24d34873992e57a",
    "models/unet2d_nuclei_broad/bioimageio.yaml": "893acd7e326617d51ff77e389f0fa46838500894a0a9a1fdec940d19a7b67db8",
}


def model_sha256(source: str | os.PathLike[str]) -> Sha256 | None:
    source = str(source)
    if source.startswith(EXAMPLE_DESCRIPTIONS_URL):
        return Sha256(MODEL_SHA256[source.removeprefix(EXAMPLE_DESCRIPTIONS_URL)])

    return None


class ParameterSet(Protocol):
    def __init__(self, values: Sequence[Any], marks: Any, id: str) -> None:
        super().__init__()


class test_func(Protocol):
    def __call__(*args: Any, **kwargs: Any): ...


expensive_test = pytest.mark.skipif(
    os.getenv("RUN_EXPENSIVE_TESTS", "false").lower() not in ("1", "true"),
    reason="Skipping expensive test (enable by RUN_EXPENSIVE_TESTS=1)",
)
