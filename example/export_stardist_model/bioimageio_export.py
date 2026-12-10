"""Export and validate a pretrained StarDist model with bioimageio.core."""

from pathlib import Path

import numpy as np
import stardist.data  # pyright: ignore[reportMissingTypeStubs]
from stardist.models import StarDist2D  # pyright: ignore[reportMissingTypeStubs]

from bioimageio.core import test_model
from bioimageio.core.stardist_utils import export_bioimageio

if __name__ == "__main__":
    name = "2D_versatile_fluo"
    model = StarDist2D.from_pretrained(name)
    assert model is not None

    img = stardist.data.test_image_nuclei_2d()
    assert isinstance(img, np.ndarray)
    img_axes = "yx"

    output_path = export_bioimageio(
        model,
        Path(f"output/stardist_bioimageio_{name}.zip"),
        img,
        img_axes,
        upsample_grid=True,
    )

    s = test_model(output_path)
    s.display()
