import os
from collections.abc import Iterable, Mapping
from itertools import chain
from pathlib import Path

import pytest
from pydantic import HttpUrl

from bioimageio.spec import InvalidDescr, settings
from bioimageio.spec.common import Sha256
from tests.utils import ParameterSet, expensive_test

TEST_RDF_SOURCES: Mapping[str, tuple[HttpUrl, Sha256]] = {
    "affable-shark": (
        HttpUrl(
            "https://hypha.aicell.io/bioimage-io/artifacts/affable-shark/files/rdf.yaml?version=v0"
        ),
        Sha256("d918f2015f272d3a146ac7dfc4c25486377f6d6703bc1b3421f531c7b3a2ba15"),
    ),
    "ambitious-sloth": (
        HttpUrl(
            "https://hypha.aicell.io/bioimage-io/artifacts/ambitious-sloth/files/rdf.yaml?version=v0"
        ),
        Sha256("caf162e847a0812fb7704e7848b1ee68f46383278d8b74493553fe96750d1e39"),
    ),
    # Legacy StarDist model with an ImageJ postprocessing macro.
    "chatty-frog": (
        HttpUrl(
            "https://hypha.aicell.io/bioimage-io/artifacts/chatty-frog/files/rdf.yaml?version=v0"
        ),
        Sha256("10fdcca4a8394d50787c4747da9a035d8367e8e72196b68415b27060be699feb"),
    ),
    # Multiple outputs, an optional input, and data-dependent output axes.
    "diplomatic-bug": (
        HttpUrl(
            "https://hypha.aicell.io/bioimage-io/artifacts/diplomatic-bug/files/rdf.yaml?version=v3"
        ),
        Sha256("4501e9b7931a69fe734f21fb9bd5f8b92b60b495e61a83d78b960414bcd4bb58"),
    ),
    # Multiple required inputs and 3D output.
    "gorgeous-eagle": (
        HttpUrl(
            "https://hypha.aicell.io/bioimage-io/artifacts/gorgeous-eagle/files/rdf.yaml?version=v0"
        ),
        Sha256("6cc575decf70011acfcec71fafc63e70fc4b72d86f72350a020e22ff8cb41f2c"),
    ),
    # Cellpose flow dynamics postprocessing.
    "sneaky-panda": (
        HttpUrl(
            "https://hypha.aicell.io/bioimage-io/artifacts/sneaky-panda/files/rdf.yaml?version=v0"
        ),
        Sha256("a425aa3f1229363a008260c4bb5149608b597e0f1b90daa5278e0a8583f6a390"),
    ),
}


def yield_bioimageio_yaml_urls() -> Iterable[ParameterSet]:
    for key, (descr_url, sha) in TEST_RDF_SOURCES.items():
        yield pytest.param(descr_url, sha, key, id=key)


def get_directory_size(path: Path):
    total_size = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            # skip if it is symbolic link
            if not os.path.islink(fp):
                total_size += os.path.getsize(fp)

    return total_size


@pytest.mark.parametrize("descr_url,sha,key", list(yield_bioimageio_yaml_urls()))
def test_rdf_format_to_populate_cache(
    descr_url: HttpUrl,
    sha: Sha256,
    key: str,
):
    """this test is redundant if `test_rdf` runs, but is used in the CI to populate the cache"""
    from bioimageio.spec._internal.gh_utils import set_github_warning

    if os.environ.get("BIOIMAGEIO_POPULATE_CACHE") != "1":
        pytest.skip("BIOIMAGEIO_POPULATE_CACHE != 1")

    if (cache_size := get_directory_size(settings.cache_path)) > 7e9:
        msg = f"Reached 7GB cache size limit ({cache_size / 1e9:.2f} GB)"
        set_github_warning("Reached cache size limit", msg)
        pytest.skip(msg)

    from bioimageio.core import load_description

    _ = load_description(descr_url, sha256=sha, perform_io_checks=True)


@expensive_test
@pytest.mark.parametrize("descr_url,sha,key", list(yield_bioimageio_yaml_urls()))
def test_rdf(
    descr_url: HttpUrl,
    sha: Sha256,
    key: str,
):
    from bioimageio.core import load_description, load_description_and_test
    from bioimageio.spec import get_conda_env
    from bioimageio.spec.model import ModelDescr

    descr = load_description(
        descr_url, sha256=sha, format_version="latest", perform_io_checks=True
    )
    assert not isinstance(descr, InvalidDescr), descr.validation_summary.display() or [
        e.msg for e in descr.validation_summary.errors
    ]

    if (
        isinstance(descr, ModelDescr)
        and descr.weights.pytorch_state_dict is not None
        and descr.weights.pytorch_state_dict.dependencies is not None
    ):
        conda_env = get_conda_env(entry=descr.weights.pytorch_state_dict)

        def depends_on(dep: str) -> bool:
            return any(
                chain(
                    (d.startswith(dep) for d in conda_env.get_pip_deps()),
                    (
                        cd.startswith(dep)
                        for cd in conda_env.dependencies
                        if isinstance(cd, str)
                    ),
                )
            )

        if depends_on("micro_sam"):
            pytest.importorskip("micro_sam")

        for skip_if_depends_on in (
            "biapy",
            "git+https://github.com/CAREamics/careamics.git",  # TODO: include tests depending on careamics
            "careamics",  # TODO: include tests depending on careamics
            "inferno",
            "plantseg",
        ):
            if depends_on(skip_if_depends_on):
                pytest.skip(f"requires {skip_if_depends_on}")

    descr = load_description_and_test(
        descr,
        format_version="latest",
        sha256=sha,
        stop_early=True,
    )

    assert not isinstance(descr, InvalidDescr), descr.validation_summary.display() or [
        e.msg for e in descr.validation_summary.errors
    ]
    assert descr.validation_summary.status == "passed", (
        descr.validation_summary.display()
        or [e.msg for e in descr.validation_summary.errors]
    )
