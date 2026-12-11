# SPDX-FileCopyrightText: 2026-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later

import os
import threading

import numpy as np
import pytest
from astropy import units
from astropy.io import fits
from chimera.util.image import Image

from chimera_autoalign.controllers.autoalign import AutoAlign
from chimera_autoalign.util.mkoptics import HexapodAxes, MkOptics

from .conftest import (
    FakeHexapod,
    FrameCamera,
    RecordingM2Control,
    SteppedHexapod,
    synthetic_catalog,
)

WIDTH, HEIGHT = 256, 192


def offsets(x=0.0, y=0.0, z=0.0, u=0.0, v=0.0):
    axes = HexapodAxes()
    axes.x = x * units.mm
    axes.y = y * units.mm
    axes.z = z * units.mm
    axes.u = u * units.degree
    axes.v = v * units.degree
    return axes


@pytest.fixture
def scripted(monkeypatch):
    """Replace the donut measurement by a script of offsets; records the frames."""
    script = []
    frames = []

    def align(self, ffile):
        frames.append(ffile)
        return script.pop(0) if len(script) > 1 else script[0]

    monkeypatch.setattr(MkOptics, "align", align)
    return script, frames


@pytest.fixture
def catalog(monkeypatch):
    """Replace SExtractor by a settable catalog."""
    stars = synthetic_catalog(WIDTH, HEIGHT)

    def extract(self, params=None, save_catalog=None, save_config=None):
        return list(stars)

    monkeypatch.setattr(Image, "extract", extract)
    return stars


@pytest.fixture
def setup(manager, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cam = manager.add_class(
        FrameCamera, "cam", {"ccd_width": WIDTH, "ccd_height": HEIGHT}
    )

    def add(focuser=SteppedHexapod, **config):
        hexapod = manager.add_class(focuser, "hexapod")
        aa = manager.add_class(
            AutoAlign,
            "aa",
            {
                "camera": "/FrameCamera/cam",
                "focuser": f"/{focuser.__name__}/hexapod",
                "cfp": 300.0,
                **config,
            },
        )
        return aa, hexapod, cam

    return add


def fast(**kwargs):
    return {"exptime": 0.1, "minimum_star": 0, "check_stellar_distribution": False} | (
        kwargs
    )


@pytest.mark.parametrize(
    "step, calls",
    [
        (0, [["update"], ["activate"]]),
        (-1, [["deactivate"]]),
        (-2, [["deactivate"], ["reset"], ["update"]]),
    ],
)
def test_focus_steps_command_the_m2control(manager, setup, step, calls):
    m2 = manager.add_class(RecordingM2Control, "m2")
    aa, _, _ = setup(m2control="/RecordingM2Control/m2")

    assert aa.focus(step=step) is None
    assert m2.get_calls() == calls


@pytest.mark.parametrize(
    "recalibrate, save", [(True, True), (True, False), (False, True)]
)
def test_recalibration_after_an_align(
    manager, setup, scripted, catalog, recalibrate, save
):
    script, _ = scripted
    script.append(offsets(z=0.05))
    m2 = manager.add_class(RecordingM2Control, "m2")
    aa, _, _ = setup(
        m2control="/RecordingM2Control/m2",
        recalibrate_m2control=recalibrate,
        save_m2control=save,
    )

    aa.align(**fast(niter=3))

    if recalibrate:
        assert m2.get_calls() == [
            ["deactivate"],
            ["set_align_focus", pytest.approx(0.05)],
            ["reset"],
            ["calibrate", save],
            ["activate"],
        ]
    else:
        assert m2.get_calls() == [["deactivate"]]


def test_align_with_the_default_checks(setup, scripted, catalog):
    script, _ = scripted
    script.append(offsets())
    aa, _, _ = setup()

    # check_stellar_distribution and minimum_star=100 are the defaults
    assert len(catalog) >= 100
    result = aa.align(exptime=0.1)
    assert result["z"] == 0.0

    # every star in one corner fails the distribution check
    catalog[:] = [dict(s, X_IMAGE=5.0, Y_IMAGE=5.0) for s in catalog]
    with pytest.raises(Exception, match="Stellar distribution"):
        aa.align(exptime=0.1)


def test_align_returns_and_publishes_plain_data(setup, scripted, catalog, wait_for):
    script, frames = scripted
    script += [offsets(x=0.010, z=0.05, u=0.001), offsets(z=0.02)]
    aa, hexapod, _ = setup()
    events = []

    def step_complete(position, star, frame):
        events.append((position, star, frame))

    aa.step_complete += step_complete

    result = aa.align(**fast())

    assert result == {
        "x": 0.0,
        "y": 0.0,
        "z": pytest.approx(0.02),
        "u": 0.0,
        "v": 0.0,
        "w": 0.0,
        "seeing": 0.0,
    }
    assert all(isinstance(value, float) for value in result.values())

    assert wait_for(lambda: len(events) == 2)
    position, star, frame = events[0]
    assert position["x"] == pytest.approx(0.010)
    assert position["u"] == pytest.approx(0.001)
    assert all(isinstance(value, float) for value in position.values())
    assert star is None
    assert frame == frames[0] and os.path.exists(frame)

    # coma first: X moved out 10 steps, astigmatism waited; then the final focus
    assert hexapod.get_position("X") == pytest.approx(0.010)
    assert hexapod.get_position("U") == 0.0
    assert hexapod.get_position("Z") == pytest.approx(0.02)
    for _, _, n in hexapod.get_moves():
        assert isinstance(n, float)


def test_align_trims_the_overscan_first(setup, scripted, catalog, tmp_path):
    script, frames = scripted
    script.append(offsets())
    config = tmp_path / "overscan.conf"
    config.write_text(
        "[ccdconfig]\nserialports: 2\nparallelports: 1\n"
        "[section_1_1]\nregion: [0:192,4:124]\n"
        "serialprescan: 4\nserialprescancorr: False\n"
        "serialposscan: 4\nserialposscancorr: False\n"
        "parallelprescan: 0\nparallelprescancorr: False\n"
        "parallelposscan: 0\nparallelposscancorr: False\n"
        "[section_2_1]\nregion: [0:192,132:252]\n"
        "serialprescan: 4\nserialprescancorr: False\n"
        "serialposscan: 4\nserialposscancorr: False\n"
        "parallelprescan: 0\nparallelprescancorr: False\n"
        "parallelposscan: 0\nparallelposscancorr: False\n"
    )
    aa, _, _ = setup(overscan_config=str(config))

    aa.align(**fast())

    assert os.path.basename(frames[0]).startswith("trim_align-")
    assert fits.getdata(frames[0]).shape == (192, 240)


def test_align_focus_is_an_absolute_position(setup, scripted, catalog):
    script, _ = scripted
    script.append(offsets())
    aa, hexapod, _ = setup(align_focus=1.95)
    hexapod.set_test_position("Z", 1.2)

    aa.align(**fast())

    assert hexapod.get_moves()[0] == ["move_to", "Z", pytest.approx(1950.0)]
    assert hexapod.get_position("Z") == pytest.approx(1.95)


@pytest.mark.parametrize("method", ["stop", "abort"])
def test_stop_aborts_and_restores_the_hexapod(
    manager, setup, scripted, catalog, wait_for, method
):
    script, _ = scripted
    script.append(offsets())
    aa, hexapod, cam = setup(align_focus=1.95)
    start = {"X": 0.5, "Y": -0.2, "Z": 1.2, "U": 0.01, "V": -0.02}
    for axis, value in start.items():
        hexapod.set_test_position(axis, value)

    errors = []

    def run():
        proxy = manager.get_proxy("/AutoAlign/aa")
        try:
            proxy.align(**fast(exptime=30.0))
        except Exception as e:
            errors.append(str(e))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert wait_for(lambda: cam.is_exposing())
    assert hexapod.get_position("Z") != pytest.approx(start["Z"])

    getattr(aa, method)()
    thread.join(10)

    assert not thread.is_alive()
    assert errors and "aborted" in errors[0]
    for axis, value in start.items():
        assert hexapod.get_position(axis) == pytest.approx(value)


def test_step_sizes_fall_back_to_the_autoalign_config(
    manager, setup, scripted, catalog
):
    script, _ = scripted
    script += [offsets(y=-0.020), offsets()]
    aa, hexapod, _ = setup(focuser=FakeHexapod, **{f"step_{a}": 0.001 for a in "xyzuv"})

    aa.align(**fast())

    assert hexapod.get_moves()[0] == ["move_in", "Y", pytest.approx(20.0)]
    assert hexapod.get_position("Y") == pytest.approx(-0.020)


def test_missing_step_size_is_reported(setup, scripted, catalog):
    script, _ = scripted
    script.append(offsets(x=0.02))
    aa, _, _ = setup(focuser=FakeHexapod)

    with pytest.raises(Exception, match="Focuser has no 'step_x' setting"):
        aa.align(**fast())


def test_production_style_config(manager, setup):
    m2 = manager.add_class(RecordingM2Control, "m2")
    # value types as a YAML file gives them: ints where the defaults are floats
    aa, _, _ = setup(
        filterwheel="/FrameCamera/cam",
        m2control="/RecordingM2Control/m2",
        cfp=291.36,
        sign_y=-1,
        sign_v=-1,
        align_focus=1.95,
        best_align_offset=0.1,
        best_align_offset_tol=0.02,
        overscan_config="/tmp/overscan.conf",
        comma_threshold=0.008,
        astigmatism_threshold=5,
        mpi_threads=18,
        # keys added by the port
        d=0.82,
        eps=0.322,
        xc=6869,
        yc=4566,
        zernmap_center=[2500, 6270],
        recalibrate_m2control=False,
    )

    assert aa["sign_y"] == -1.0
    assert aa["astigmatism_threshold"] == 5.0
    assert aa["mpi_threads"] == 18
    assert aa["zernmap_center"] == [2500, 6270]
    assert aa["recalibrate_m2control"] is False
    assert aa["save_m2control"] is True
    assert m2.get_calls() == []


def test_mkoptics_takes_the_donut_parameters_from_the_config():
    aa = AutoAlign()
    for key, value in {
        "cfp": 291.36,
        "d": 0.82,
        "eps": 0.322,
        "alambda": 0.8,
        "pixel": 0.55,
        "ngrid": 64,
        "ron": 10,
        "eadu": 2,
        "thresh": 0.05,
        "nzer": 8,
        "efoc": 1,
        "xc": 6869,
        "yc": 4566,
        "zernmap_center": [2500, 6270],
        "satur_level": 60000,
        "detect_minarea": 200,
        "detect_thresh": 10,
        "mpi_threads": 18,
        "sign_y": -1,
        "sign_v": -1,
    }.items():
        aa[key] = value

    mkopt = aa._mkoptics(9.0)

    donpar = mkopt.zernpar["donpar"][0]
    assert {k: donpar[k] for k in ("D", "EPS", "XC", "YC", "NZER", "RON")} == {
        "D": 0.82,
        "EPS": 0.322,
        "XC": 6869,
        "YC": 4566,
        "NZER": 8,
        "RON": 10.0,
    }
    assert mkopt.zernmap_center == [2500, 6270]
    assert mkopt.cfp == 291.36 * units.mm
    assert mkopt.pixscale == 9.0 * units.micron
    assert (mkopt.sign_y, mkopt.sign_v, mkopt.sign_x) == (-1, -1, 1)
    assert [mkopt.config[k] for k in ("SATUR_LEVEL", "DETECT_MINAREA")] == [60000, 200]
    assert mkopt.donut_argv("f", "p", "c", "o")[:4] == ["mpirun", "-np", "18", "donut"]
    # the class defaults stay untouched for the next instance
    assert "XC" not in MkOptics.ZERNPAR["donpar"][0]
    assert np.isclose(MkOptics.ZERNPAR["donpar"][0]["D"], 0.83)
