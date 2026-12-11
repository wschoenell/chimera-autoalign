# SPDX-FileCopyrightText: 2026-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later

import pytest
from astropy.io import fits
from chimera.instruments.faketelescope import FakeTelescope

from chimera_autoalign.controllers.autopverify import AutoPVerify
from chimera_autoalign.util.astrometrynet import AstrometryNet

from .conftest import FrameCamera


class OffsetTelescope(FakeTelescope):
    """FakeTelescope that records the offsets it is asked for."""

    def __init__(self):
        FakeTelescope.__init__(self)
        self._alt, self._az = 60.0, 120.0
        self._offsets = []

    def move_offset(self, offset_ra, offset_dec, rate=None):
        self._offsets.append([offset_ra, offset_dec])

    def get_offsets(self):
        return list(self._offsets)


@pytest.fixture
def solved(monkeypatch):
    """Replace solve-field: the solution is 36" west and 18" north of the header."""

    def solve_field(fullfilename, findstarmethod="astrometry.net"):
        header = fits.getheader(fullfilename)
        wcs = fits.Header()
        for key, value in {
            "NAXIS": 2,
            "NAXIS1": header["NAXIS1"],
            "NAXIS2": header["NAXIS2"],
            "CTYPE1": "RA---TAN",
            "CTYPE2": "DEC--TAN",
            "CRPIX1": header["NAXIS1"] / 2.0,
            "CRPIX2": header["NAXIS2"] / 2.0,
            "CRVAL1": header["CRVAL1"] - 0.01,
            "CRVAL2": header["CRVAL2"] + 0.005,
            "CD1_1": -1e-4,
            "CD1_2": 0.0,
            "CD2_1": 0.0,
            "CD2_2": 1e-4,
        }.items():
            wcs[key] = value
        name = fullfilename.replace(".fits", "-out.wcs")
        fits.PrimaryHDU(header=wcs).writeto(name)
        return name

    monkeypatch.setattr(AstrometryNet, "solve_field", staticmethod(solve_field))


def test_point_verify_offsets_the_telescope(manager, tmp_path, monkeypatch, solved):
    monkeypatch.chdir(tmp_path)
    tel = manager.add_class(OffsetTelescope, "tel")
    manager.add_class(FrameCamera, "cam", {"ccd_width": 128, "ccd_height": 96})
    pverify = manager.add_class(
        AutoPVerify,
        "pverify",
        {
            "camera": "/FrameCamera/cam",
            "telescope": "/OffsetTelescope/tel",
            "exptime": 0.1,
        },
    )

    assert pverify.point_verify() is True

    [(offset_ra, offset_dec)] = tel.get_offsets()
    assert offset_ra == pytest.approx(36.0, abs=1e-3)
    assert offset_dec == pytest.approx(-18.0, abs=1e-3)
