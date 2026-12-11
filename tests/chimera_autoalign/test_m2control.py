# SPDX-FileCopyrightText: 2026-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later

import os

import numpy as np
import pytest
from astropy.io import fits

from chimera_autoalign.controllers.m2control import (
    M2Control,
    fit_law,
    lookuptable_dtype,
)

from .conftest import M2Telescope, SteppedHexapod

AXES = "XYZUV"

# a control law per axis: p0 + p1*gx + p2*gy + p3*gz + p4*T + p5*T**2
TRUE_LAW = {
    "X": [0.80, 0.050, -0.030, 0.020, 0.0010, -0.00010],
    "Y": [0.35, -0.040, 0.025, -0.010, 0.0020, 0.00005],
    "Z": [1.90, 0.010, 0.015, 0.120, -0.0100, 0.00030],
    "U": [-0.08, 0.004, -0.002, 0.003, 0.0004, -0.00002],
    "V": [0.06, -0.003, 0.001, -0.002, 0.0003, 0.00001],
}

# offsets stored in the table header (OREF*), mm for X/Y/Z, deg for U/V
STORED_OFFSET = {"X": 0.004, "Y": -0.003, "Z": 0.020, "U": 0.002, "V": -0.001}


def expected_law(p, alt, az, tube_rod):
    alt, az = np.radians(alt), np.radians(az)
    gx, gy, gz = np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)
    return (
        p[0] + p[1] * gx + p[2] * gy + p[3] * gz + p[4] * tube_rod + p[5] * tube_rod**2
    )


def synthetic_table(n=60, seed=7):
    rng = np.random.default_rng(seed)
    table = np.zeros(n, dtype=lookuptable_dtype)
    table["NAME"] = [f"point_{i}" for i in range(n)]
    table["ALT"] = rng.uniform(20.0, 88.0, n)
    table["AZ"] = rng.uniform(0.0, 360.0, n)
    table["TubeRod"] = rng.uniform(4.0, 20.0, n)
    for axis in AXES:
        table[axis] = expected_law(
            TRUE_LAW[axis], table["ALT"], table["AZ"], table["TubeRod"]
        )
    return table


def write_table(path):
    hdu = fits.BinTableHDU(data=synthetic_table())
    for axis in AXES:
        hdu.header[f"REF{axis}"] = 0.0
        hdu.header[f"OREF{axis}"] = STORED_OFFSET[axis]
        # coefficients that must be ignored: the table is refit on load
        for i in range(6):
            hdu.header[f"C{axis}{i}"] = 99.0
    hdu.writeto(path)
    return str(path)


@pytest.fixture
def m2setup(manager, tmp_path):
    table = write_table(tmp_path / "lookuptable.fits")
    tel = manager.add_class(M2Telescope, "tel")
    tel.set_test_state(55.0, 210.0, 9.5)
    hexapod = manager.add_class(SteppedHexapod, "hexapod")
    m2 = manager.add_class(
        M2Control,
        "m2",
        {
            "table": table,
            "focuser": "/SteppedHexapod/hexapod",
            "telescope": "/M2Telescope/tel",
            "update_time": 1,
        },
    )
    return m2, tel, hexapod, tmp_path


def law_position(axis, alt, az, tube_rod, offset=True):
    value = expected_law(TRUE_LAW[axis], alt, az, tube_rod)
    return value + (STORED_OFFSET[axis] if offset else 0.0)


def test_fit_law_recovers_the_synthetic_law():
    table = synthetic_table()
    rng = np.random.default_rng(3)
    alt, az, t = (
        rng.uniform(20, 88, 20),
        rng.uniform(0, 360, 20),
        rng.uniform(4, 20, 20),
    )

    for axis in AXES:
        p, flag = fit_law(table, axis)
        assert flag in (1, 2, 3, 4)
        np.testing.assert_allclose(
            expected_law(p, alt, az, t),
            expected_law(TRUE_LAW[axis], alt, az, t),
            atol=1e-6,
        )


def test_update_moves_the_hexapod_to_the_refit_law(m2setup, wait_for):
    m2, tel, hexapod, _ = m2setup
    events = []

    def update_complete(position):
        events.append(position)

    m2.update_complete += update_complete

    # header offsets are loaded, the stored coefficients are not
    offset = m2.get_ref_offset()
    for axis in AXES:
        assert offset[axis.lower()] == pytest.approx(STORED_OFFSET[axis])

    m2.update()

    for axis in AXES:
        assert hexapod.get_position(axis) == pytest.approx(
            law_position(axis, 55.0, 210.0, 9.5), abs=1e-9
        )

    assert wait_for(lambda: len(events) == 1)
    payload = events[0]
    assert [p[1] for p in payload] == list(AXES)
    assert [p[2] for p in payload] == [f"step_{a.lower()}" for a in AXES]
    for value, axis, _ in payload:
        assert isinstance(value, float)
        assert value == pytest.approx(law_position(axis, 55.0, 210.0, 9.5))


def test_activate_runs_the_loop_until_a_slew(m2setup, wait_for):
    m2, tel, hexapod, _ = m2setup

    assert m2.get_state() == "STOP"
    m2.activate()
    assert m2.get_state() == "ACTIVE"

    target = law_position("Z", 55.0, 210.0, 9.5)
    assert wait_for(lambda: abs(hexapod.get_position("Z") - target) < 1e-9)

    # the loop follows the telescope while active
    tel.set_test_state(70.0, 30.0, 14.0)
    target = law_position("Z", 70.0, 30.0, 14.0)
    assert wait_for(lambda: abs(hexapod.get_position("Z") - target) < 1e-9)

    # a slew stops the law
    tel.fire_slew_begin()
    assert wait_for(lambda: m2.get_state() == "STOP")

    m2.activate()
    assert m2.get_state() == "ACTIVE"
    m2.deactivate()
    assert m2.get_state() == "STOP"

    # with the law stopped, the hexapod stays where it is
    tel.set_test_state(30.0, 300.0, 6.0)
    position = hexapod.get_position("Z")
    assert not wait_for(lambda: hexapod.get_position("Z") != position, timeout=2.5)


def test_reset_clears_the_reference_offset(m2setup):
    m2, tel, hexapod, _ = m2setup

    m2.reset()
    offset = m2.get_ref_offset()
    assert all(value == 0.0 for value in offset.values())

    m2.update()
    for axis in AXES:
        assert hexapod.get_position(axis) == pytest.approx(
            law_position(axis, 55.0, 210.0, 9.5, offset=False), abs=1e-9
        )


def test_calibrate_without_save_writes_nothing(m2setup):
    m2, tel, hexapod, tmp_path = m2setup
    for axis, value in zip(AXES, (0.9, 0.3, 2.0, -0.07, 0.05), strict=True):
        hexapod.set_test_position(axis, value)

    before = sorted(os.listdir(tmp_path))
    rows = len(m2.get_lookup_table()["NAME"])

    m2.calibrate(False)

    assert sorted(os.listdir(tmp_path)) == before
    assert len(m2.get_lookup_table()["NAME"]) == rows

    # the reference is still taken: hexapod position minus the law
    ref = m2.get_ref_pos()
    offset = m2.get_ref_offset()
    for axis, value in zip(AXES, (0.9, 0.3, 2.0, -0.07, 0.05), strict=True):
        assert ref[axis.lower()] == pytest.approx(value)
        assert offset[axis.lower()] == pytest.approx(
            value - law_position(axis, 55.0, 210.0, 9.5, offset=False)
        )


def test_calibrate_with_save_adds_a_row_and_a_table(m2setup):
    m2, tel, hexapod, tmp_path = m2setup
    rows = len(m2.get_lookup_table()["NAME"])

    m2.calibrate(True)

    table = m2.get_lookup_table()
    assert len(table["NAME"]) == rows + 1
    assert table["NAME"][-1].startswith("calibrate_")
    saved = [f for f in os.listdir(tmp_path) if f.startswith("lookuptable_")]
    assert len(saved) == 1
    with fits.open(tmp_path / saved[0]) as hdul:
        assert len(hdul[1].data) == rows + 1
