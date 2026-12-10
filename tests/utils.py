"""utils to test bioimageio.core"""

import os
from pathlib import Path
from typing import Any, Protocol

import pytest

from bioimageio.spec import ValidationSummary
from bioimageio.spec.common import Sha256

CPSAM_URL = "https://huggingface.co/mouseland/cellpose-sam/resolve/main/cpsam"
CPSAM_SHA256 = Sha256(
    "e1440429eb384f95afe32bcba6510f90d518eaedc917ede549bed6804004abe2"
)

EXAMPLE_DESCRIPTIONS_URL = (
    "https://raw.githubusercontent.com/bioimage-io/spec-bioimage-io/"
    "main/example_descriptions/"
)

MODEL_SHA256 = {
    "models/stardist_example_model/v0_4.bioimageio.yaml": "cd03a26e915c8d3b4943407818ced81bbb29a6d9a785df6bd0c5b6f03f5e75b7",
    "models/upsample_test_model/v0_4.bioimageio.yaml": "fcca42884f68dc45fd522da71517f1103daa69cbb2a5e3742e2d4d3c04f488be",
    "models/stardist_example_model/rdf_wrong_shape_v0_4.yaml": "bf57848a5b73b24732d676afed599b07b138caf2bb10ec978dd1f8b49b981fa1",
    "models/stardist_example_model/rdf_wrong_shape2_v0_4.yaml": "3b4d81fb5f27a32883e8bdd5bbc0b618d5465c1f7b4ce2dca195d1b353bc0cee",
    "models/unet2d_diff_output_shape/bioimageio.yaml": "726855ec154f74e50bc03b69747cf1c2f52f0317b56b301f18cbd33306bb974d",
    "models/unet2d_nuclei_broad/expand_output_shape.bioimageio.yaml": "f5df39bd167bfde0e1ee40787c1396c8d2e214191b52795ebe5836f459a624ac",
    "models/unet2d_fixed_shape/v0_4.bioimageio.yaml": "9c3e373bf968475a61f07913a3f345f11c9001ff237e33f83a1bfbbb42196b1f",
    "models/unet2d_keras_tf2/v0_4.bioimageio.yaml": "c324ae51dab21fc666d84d1b898d439d73f74c0ada5b3700ca0f23e85af739ec",
    "models/unet2d_keras_tf/v0_4.bioimageio.yaml": "1e5c5a1ee554603664a4b4681e0d4243d488858312e20693e1b7a465dba5e410",
    "models/unet2d_multi_tensor/bioimageio.yaml": "3f3824d6da641fa09c7706b36a3567f7e9b0e45a8c023a9d96f0fc83e525b260",
    "models/unet2d_nuclei_broad/v0_4_9.bioimageio.yaml": "41b201bd4cb61cc28c5cd92794b0919fefd4fefa1f38d3d3e24d34873992e57a",
    "models/unet2d_nuclei_broad/bioimageio.yaml": "cd66524ffabf6aaeddd2b3db0fd15f409e14d4bd101b5c021a2d12ee1dbf4cad",
}


def model_sha256(source: str | os.PathLike[str]) -> Sha256 | None:
    source = str(source)
    if source.startswith(EXAMPLE_DESCRIPTIONS_URL):
        return Sha256(MODEL_SHA256[source.removeprefix(EXAMPLE_DESCRIPTIONS_URL)])

    return None


def reproduced_weight_formats(summary_path: Path) -> set[str | int]:
    return {
        detail.loc[-1]
        for detail in ValidationSummary.load_json(summary_path).details
        if detail.status == "passed"
        and detail.name.startswith("Reproduce test outputs")
    }


class test_func(Protocol):
    def __call__(*args: Any, **kwargs: Any): ...


expensive_test = pytest.mark.skipif(
    os.getenv("RUN_EXPENSIVE_TESTS", "false").lower() not in ("1", "true"),
    reason="Skipping expensive test (enable by RUN_EXPENSIVE_TESTS=1)",
)
