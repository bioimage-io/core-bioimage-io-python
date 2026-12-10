from pathlib import Path

import pytest

from bioimageio.core import load_description_and_test
from bioimageio.spec import InvalidDescr

MODEL_FIXTURES = Path(__file__).parent / "fixtures" / "collection"
MODEL_DEPENDENCIES = {
    "affable-shark": ("torch",),
    "ambitious-sloth": ("torch", "onnxruntime"),
    "chatty-frog": ("tensorflow",),
    "gorgeous-eagle": ("torch",),
    "sneaky-panda": ("torch", "cellpose"),
    "diplomatic-bug": ("torch",),
}


@pytest.mark.parametrize("name", tuple(MODEL_DEPENDENCIES))
def test_rdf(
    name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_cpu_onnx_provider: None,
):
    for dependency in MODEL_DEPENDENCIES[name]:
        _ = pytest.importorskip(dependency)

    # The TensorFlow backend unpacks its SavedModel relative to the working directory.
    monkeypatch.chdir(tmp_path)
    descr = load_description_and_test(
        MODEL_FIXTURES / name / "bioimageio.yaml",
        format_version="latest",
        devices=["cpu"],
        stop_early=True,
    )

    assert not isinstance(descr, InvalidDescr), descr.validation_summary.display()
    assert descr.validation_summary.status == "passed", (
        descr.validation_summary.display()
    )
