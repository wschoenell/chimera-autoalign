# SPDX-FileCopyrightText: 2026-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later

import shlex
import shutil
import sys

import numpy as np
import pytest
from astropy.io import fits

from chimera_autoalign.controllers.autoalign import AutoAlign

from .conftest import FrameCamera, SteppedHexapod

donut = pytest.importorskip("donut")

pytestmark = pytest.mark.skipif(
    not any(shutil.which(p) for p in ("sex", "sextractor", "source-extractor")),
    reason="needs SExtractor",
)

PARAMS = {
    "D": 0.82,
    "EPS": 0.322,
    "ALAMBDA": 0.8,
    "PIXEL": 0.55,
    "NGRID": 64,
    "RON": 10.0,
    "EADU": 2.0,
    "THRESH": 0.05,
    "NZER": 8,
    "EFOC": 1,
}
# seeing (arcsec), then Z2..Z8 in microns: defocus Z4, coma Z7 (y) and Z8 (x)
TRUTH = [1.0, 0.0, 0.0, 1.3, 0.0, 0.0, 0.08, -0.10]
SHAPE = (300, 420)


def render_field(path):
    """A frame of identical model donuts on a grid, with sky and Poisson noise."""
    don = donut.Donut()
    don.setpar(PARAMS)
    don.init()
    model = don.getimage(np.asarray(TRUTH, dtype=float))
    size = don.fovpix

    image = np.full(SHAPE, 100.0)
    for y in range(50, SHAPE[0] - 40, 50):
        for x in range(50, SHAPE[1] - 40, 55):
            image[y - size // 2 : y + size // 2, x - size // 2 : x + size // 2] += (
                2e5 * model
            )
    image = np.random.default_rng(11).poisson(image).astype(np.float32)
    fits.writeto(path, image)
    return str(path)


def test_align_measures_coma_and_focus_on_model_donuts(manager, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    manager.add_class(
        FrameCamera,
        "cam",
        {
            "ccd_width": SHAPE[1],
            "ccd_height": SHAPE[0],
            "test_frame": render_field(tmp_path / "model.fits"),
        },
    )
    hexapod = manager.add_class(SteppedHexapod, "hexapod")
    aa = manager.add_class(
        AutoAlign,
        "aa",
        {
            "camera": "/FrameCamera/cam",
            "focuser": "/SteppedHexapod/hexapod",
            "cfp": 300.0,
            "d": PARAMS["D"],
            "eps": PARAMS["EPS"],
            "pixel": PARAMS["PIXEL"],
            "detect_minarea": 50,
            "donut_command": f"{shlex.quote(sys.executable)} -m donut",
            "mpi_threads": 0,
        },
    )

    result = aa.align(
        exptime=0.1, minimum_star=10, check_stellar_distribution=False, niter=1
    )

    # zernmap maps pixel_scale * Zernike: X from Z8, Y from Z7, Z from Z4 / 10
    pixel_scale = PARAMS["PIXEL"]
    assert result["x"] == pytest.approx(TRUTH[7] * pixel_scale, rel=0.1)
    assert result["y"] == pytest.approx(TRUTH[6] * pixel_scale, rel=0.1)
    assert result["z"] == pytest.approx(TRUTH[3] * pixel_scale / 10.0, rel=0.1)
    assert result["seeing"] == pytest.approx(TRUTH[0], rel=0.25)

    # coma was corrected and the focus applied, each in the measured direction
    assert hexapod.get_position("X") == pytest.approx(result["x"])
    assert hexapod.get_position("Y") == pytest.approx(result["y"])
    assert hexapod.get_position("Z") == pytest.approx(result["z"])
