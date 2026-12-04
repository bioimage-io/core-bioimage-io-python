# type: ignore
from pathlib import Path

import numpy as np
import pytest
from packaging.version import Version

from bioimageio.core import Sample, Tensor
from bioimageio.core._ops_stardist import (
    StardistPostprocessing2D,
    StardistPostprocessing3D,
)
from bioimageio.core.common import MemberId


@pytest.mark.parametrize(
    ("operator", "dims", "spatial_shape", "label_shape", "kwargs"),
    [
        (StardistPostprocessing2D, "byxc", (4, 5), (4, 10), {"grid": (1, 2)}),
        (
            StardistPostprocessing3D,
            "bzyxc",
            (3, 4, 5),
            (6, 4, 10),
            {"grid": (2, 1, 2), "anisotropy": (1.0, 1.0, 1.0)},
        ),
    ],
    ids=["2d", "3d"],
)
def test_stardist_no_objects(operator, dims, spatial_shape, label_shape, kwargs):
    _ = pytest.importorskip("stardist")

    prediction_id = MemberId("prediction")
    labels_id = MemberId("labels")
    n_rays = 8
    prediction = np.ones((1, *spatial_shape, 1 + n_rays), dtype=np.float32)
    prediction[..., 0] = 0
    sample = Sample(
        members={prediction_id: Tensor(prediction, dims=dims)}, stat={}, id=None
    )
    postprocess = operator(
        prob_dist_input_id=prediction_id,
        instance_labels_output_id=labels_id,
        prob_threshold=0.5,
        nms_threshold=0.4,
        b=0,
        n_rays=n_rays,
        **kwargs,
    )

    postprocess(sample)

    labels = sample.members[labels_id].to_numpy()
    assert labels.dtype == np.int32
    np.testing.assert_array_equal(
        labels, np.zeros((1, *label_shape, 1), dtype=np.int32)
    )


@pytest.mark.parametrize("name", ["2D_versatile_fluo"])
def test_stardist_export(name: str, tmp_path: Path):
    """test case analog to the example in example/export_stardist_model"""
    try:
        import stardist
    except ImportError:
        pytest.skip("stardist not installed")

    if Version(stardist.__version__) < Version("0.9.3"):
        pytest.skip("requires stardist >= 0.9.3")

    import stardist.data
    from stardist.models import StarDist2D

    from bioimageio.core import test_model

    model = StarDist2D.from_pretrained(name)

    img = stardist.data.test_image_nuclei_2d()
    img_axes = "yx"

    output_path = stardist.export_bioimageio(
        model, tmp_path / f"stardist_bioimageio_{name}.zip", img, img_axes
    )

    s = test_model(output_path)
    assert s.status == "passed", s.display()
