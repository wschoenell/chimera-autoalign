# SPDX-FileCopyrightText: 2026-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later

import random
import threading
import time

import numpy as np
import pytest
from astropy.io import fits
from chimera.core import log as chimera_log
from chimera.core.bus import Bus
from chimera.core.chimeraobject import ChimeraObject
from chimera.core.manager import Manager
from chimera.core.site import Site
from chimera.instruments.fakecamera import FakeCamera
from chimera.instruments.faketelescope import FakeTelescope
from chimera.instruments.focuser import FocuserBase
from chimera.interfaces.focuser import FocuserAxis, FocuserFeature

chimera_log.set_console_level(int(1e10))

# hexapod step (mm or deg) of the fake focusers
NATIVE_STEP = 0.001


class FakeHexapod(FocuserBase):
    """Six-axis focuser without step_<axis> keys: positions in mm/deg, moves in steps."""

    def __init__(self):
        FocuserBase.__init__(self)
        self._position = {axis: 0.0 for axis in FocuserAxis}
        self._offset = {axis: 0.0 for axis in FocuserAxis}
        self._moves = []
        self._supports = {feature: True for feature in FocuserFeature}

    def _step(self, axis):
        return NATIVE_STEP

    def move_to(self, position, axis=FocuserAxis.Z):
        axis = FocuserAxis(axis)
        self._moves.append(["move_to", str(axis), position])
        self._position[axis] = position * self._step(axis)

    def move_in(self, n, axis=FocuserAxis.Z):
        axis = FocuserAxis(axis)
        self._moves.append(["move_in", str(axis), n])
        self._position[axis] -= n * self._step(axis)
        self._offset[axis] -= n * self._step(axis)

    def move_out(self, n, axis=FocuserAxis.Z):
        axis = FocuserAxis(axis)
        self._moves.append(["move_out", str(axis), n])
        self._position[axis] += n * self._step(axis)
        self._offset[axis] += n * self._step(axis)

    def get_position(self, axis=FocuserAxis.Z):
        return float(self._position[FocuserAxis(axis)])

    def get_offset(self, axis=FocuserAxis.Z):
        return float(self._offset[FocuserAxis(axis)])

    def get_range(self, axis=FocuserAxis.Z):
        return (-1e9, 1e9)

    def get_temperature(self):
        return 10.0

    def set_test_position(self, axis, value):
        self._position[FocuserAxis(axis)] = float(value)

    def get_moves(self):
        return list(self._moves)


class SteppedHexapod(FakeHexapod):
    """Hexapod that publishes its step sizes as step_<axis> config keys."""

    __config__ = {f"step_{axis}": NATIVE_STEP for axis in "xyzuvw"}

    def _step(self, axis):
        return self[f"step_{str(axis).lower()}"]


class M2Telescope(FakeTelescope):
    """Telescope at a fixed alt/az with the temperature sensors M2Control reads."""

    def __init__(self):
        FakeTelescope.__init__(self)
        self._altaz = (60.0, 120.0)
        self._sensors = {"TM1": 12.0, "TM2": 12.5, "FrontRing": 11.0, "TubeRod": 11.5}

    def set_test_state(self, alt, az, tube_rod):
        self._altaz = (float(alt), float(az))
        self._sensors["TubeRod"] = float(tube_rod)

    def get_position_alt_az(self):
        return self._altaz

    def get_alt(self):
        return self._altaz[0]

    def get_az(self):
        return self._altaz[1]

    def get_sensors(self):
        return [(name, value, "C") for name, value in self._sensors.items()]

    def fire_slew_begin(self):
        self.slew_begin(0.0, 0.0, 2000.0)


class RecordingM2Control(ChimeraObject):
    """Stands in for M2Control and records what AutoAlign asks of it."""

    def __init__(self):
        ChimeraObject.__init__(self)
        self._calls = []

    def update(self):
        self._calls.append(["update"])

    def activate(self):
        self._calls.append(["activate"])

    def deactivate(self):
        self._calls.append(["deactivate"])

    def reset(self):
        self._calls.append(["reset"])

    def calibrate(self, save=True):
        self._calls.append(["calibrate", save])

    def set_align_focus(self, value):
        self._calls.append(["set_align_focus", value])

    def get_calls(self):
        return list(self._calls)


class FrameCamera(FakeCamera):
    """FakeCamera whose frames come from a FITS file instead of a flat."""

    __config__ = {"use_dss": False, "test_frame": None}

    def make_flat(self, shape, dtype):
        if self["test_frame"] is None:
            return FakeCamera.make_flat(self, shape, dtype)
        return fits.getdata(self["test_frame"]).astype(dtype)


@pytest.fixture
def manager():
    bus = Bus(f"tcp://127.0.0.1:{random.randint(20000, 60000)}")
    bus_thread = threading.Thread(
        target=bus.run_forever, name="test-manager-bus", daemon=True
    )
    bus_thread.start()
    assert bus._bus_started.wait(5)

    site = Site()
    for k, v in {
        "name": "test",
        "latitude": "-30 00 00",
        "longitude": "-70 00 00",
        "altitude": "2000",
    }.items():
        site[k] = v

    manager = Manager(bus, site=site)

    yield manager

    manager.shutdown()
    bus.shutdown()
    bus_thread.join(timeout=10)


@pytest.fixture
def wait_for():
    """Poll a predicate until it is true or the timeout expires."""

    def waiter(predicate, timeout=10.0, interval=0.05):
        t0 = time.monotonic()
        while not predicate() and time.monotonic() - t0 < timeout:
            time.sleep(interval)
        return predicate()

    return waiter


def synthetic_catalog(width, height, n=20):
    """An n x n grid of sources covering a width x height frame, as extract() returns."""
    xs = np.linspace(0.05 * width, 0.95 * width, n)
    ys = np.linspace(0.05 * height, 0.95 * height, n)
    return [
        {"NUMBER": i, "X_IMAGE": float(x), "Y_IMAGE": float(y), "FLAGS": 0}
        for i, (x, y) in enumerate((x, y) for x in xs for y in ys)
    ]
