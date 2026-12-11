# SPDX-FileCopyrightText: 2016-present Tiago Ribeiro de Souza <tiago.astro@gmail.com>
# SPDX-FileCopyrightText: 2015-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later

import os
import threading
import time

import numpy as np
from astropy import units
from astropy.io import fits
from chimera.core.chimeraobject import ChimeraObject
from chimera.core.event import event
from chimera.core.exceptions import ChimeraException
from chimera.core.lock import lock
from chimera.interfaces.focuser import FocuserAxis
from chimera.util.coord import Coord
from chimera.util.enum import Enum
from chimera.util.position import Position
from scipy.optimize import leastsq

from chimera_autoalign.util.mkoptics import HexapodAxes


class State(Enum):
    ACTIVE = "ACTIVE"
    STOP = "STOP"
    ERROR = "ERROR"
    RANGE = "RANGE"


interpolation_type = ["nearest", "linear"]

lookuptable_dtype = [
    ("NAME", "S25"),
    ("ALT", float),
    ("AZ", float),
    ("TM1", float),
    ("TM2", float),
    ("FrontRing", float),
    ("TubeRod", float),
    ("X", float),
    ("Y", float),
    ("Z", float),
    ("U", float),
    ("V", float),
    ("DX", float),
    ("DY", float),
    ("DZ", float),
    ("DU", float),
    ("DV", float),
    ("RX", float),
    ("RY", float),
    ("RZ", float),
    ("RU", float),
    ("RV", float),
    ("MASK_DX", int),
    ("MASK_DY", int),
    ("MASK_DZ", int),
    ("MASK_DU", int),
    ("MASK_DV", int),
    ("MASK_T", int),
]

AXES = "XYZUV"
# focuser config key with the size of one step, per axis
STEP_KEY = {axis: f"step_{axis.lower()}" for axis in "XYZUVW"}


class LookupTableException(ChimeraException):
    pass


def law(p, coords):
    """The M2 control law: p0 + p1*gx + p2*gy + p3*gz + p4*t + p5*t**2."""
    x, y, z, t = coords[0], coords[1], coords[2], coords[3]
    return p[0] + p[1] * x + p[2] * y + p[3] * z + p[4] * t + p[5] * t * t


def pointing_vector(alt, az):
    """Unit pointing vector (gx, gy, gz) from alt/az in degrees."""
    alt = np.asarray(alt, dtype=float) * np.pi / 180.0
    az = np.asarray(az, dtype=float) * np.pi / 180.0
    return np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt)


def fit_law(lookuptable, axis):
    """Fit the control law of one axis to a lookup table; returns (p, flag)."""
    gx, gy, gz = pointing_vector(lookuptable["ALT"], lookuptable["AZ"])
    t = np.asarray(lookuptable["TubeRod"], dtype=float)

    data = np.asarray(lookuptable[axis], dtype=float)

    def errfunc(p, x):
        return law(p, x) - x[4]

    p0 = np.zeros(6) + 1.0e-1

    # Get good starting points for zero-point plus temperature dependency
    ct = np.polyfit(t, data, 2)

    # preserved on purpose: polyfit's highest order goes to the zero point
    p0[0] = ct[0]
    p0[-2] = ct[1]
    p0[-1] = ct[2]

    p1, flag = leastsq(errfunc, p0, args=([gx, gy, gz, t, data],))

    return p1, flag


class M2Model:
    def __init__(self):
        self.CX = np.array([])
        self.CY = np.array([])
        self.CZ = np.array([])
        self.CU = np.array([])
        self.CV = np.array([])

    def __getitem__(self, item):
        if item == "X" or item == "CX":
            return self.CX
        elif item == "Y" or item == "CY":
            return self.CY
        elif item == "Z" or item == "CZ":
            return self.CZ
        elif item == "U" or item == "CU":
            return self.CU
        elif item == "V" or item == "CV":
            return self.CV
        else:
            raise AttributeError(f"No {item} choose between X, Y, Z, U or V")

    def __setitem__(self, key, value):
        if key == "X" or key == "CX":
            self.CX = value
        elif key == "Y" or key == "CY":
            self.CY = value
        elif key == "Z" or key == "CZ":
            self.CZ = value
        elif key == "U" or key == "CU":
            self.CU = value
        elif key == "V" or key == "CV":
            self.CV = value
        else:
            raise AttributeError(f"No {key} choose between X, Y, Z, U or V")


class M2Control(ChimeraObject):
    """
    M2 Control
    ==========

    This controller implement lookup table for controlling the M2 position
    usefull for hexapod based secondary or temperature control focusers.

    It reads a fits table with focuser information and fits a model of each
    hexapod axis against the pointing direction and the tube temperature to
    determine the focuser position. It will update the position every
    ``update_time`` seconds while active. The controller stops on telescope
    slew and tracking-stopped events, and starts on tracking-started events
    when ``auto`` is set.

    The telescope must provide ``get_sensors()`` (a list of (name, value,
    unit)) with the ``TubeRod``, ``TM1``, ``TM2`` and ``FrontRing`` sensors,
    and the focuser ``get_offset(axis)`` to record table rows.
    """

    __config__ = {
        "table": None,  # a FITS file with the lookup table data.
        "focuser": None,
        "telescope": None,  # need a telescope in order to watch for slew/tracking events.
        # preserved on purpose: the law runs only from activate() until the next slew
        "auto": False,  # automatically start/stop controller on telescope events?
        "update_time": 120,
        "temperature_compensation": False,
        "temperature_column_name": None,
        "interpolation": "nearest",
        "distance_tolerance": None,  # Tolerance in the distance between nearest points and current position.
        # step sizes (mm or deg) used when the focuser has no step_<axis> key
        "step_x": None,
        "step_y": None,
        "step_z": None,
        "step_u": None,
        "step_v": None,
    }

    def __init__(self):
        ChimeraObject.__init__(self)

        self.loop_control = threading.Condition()
        self.loop_timeout = None
        self._abort = threading.Event()
        self._stopping = threading.Event()
        self.workingthread = None

        self.lookuptable = None
        self.ref_pos = HexapodAxes()
        self.ref_offset = HexapodAxes()
        self.current_pos = HexapodAxes()
        self.align_focus = None
        self.state = State.STOP
        self.m2coef = M2Model()

        self._events_connected = False

    def __start__(self):
        if self["table"] is not None:
            # will check if table contains everything it needs to
            self.load_lookup_table(self["table"])
        else:
            self.lookuptable = np.array([], dtype=lookuptable_dtype)

        self._stopping.clear()
        self.workingthread = threading.Thread(
            target=self._worker, name="m2control-loop", daemon=True
        )
        self.workingthread.start()

    def __stop__(self):
        self._stopping.set()
        with self.loop_control:
            self.loop_control.notify()
        self._disconnect_telescope_events()

    def _worker(self):
        # the bus is not running yet while the manager starts objects
        while not self._stopping.is_set() and not self._connect_telescope_events():
            self._stopping.wait(10)

        while not self._stopping.is_set():
            try:
                # update() runs outside the condition to avoid a lock-order deadlock
                with self.loop_control:
                    self.loop_control.wait(timeout=self.loop_timeout)
                    if self._stopping.is_set():
                        break
                    active = self.state == State.ACTIVE
                    if not active:
                        self.log.warning(
                            f"Current state is {self.state}, loop will pause."
                        )
                        self.loop_timeout = None
                if active:
                    self.update()
            except Exception as e:
                self.state = State.ERROR
                self.log.exception(e)

    def load_lookup_table(self, tablename, hduindex=1):
        with fits.open(tablename) as hdulist:
            self.lookuptable = np.array(hdulist[hduindex].data)
            header = hdulist[hduindex].header

        try:
            self.ref_pos.x = header["REFX"] * units.mm
            self.ref_pos.y = header["REFY"] * units.mm
            self.ref_pos.z = header["REFZ"] * units.mm
            self.ref_pos.u = header["REFU"] * units.degree
            self.ref_pos.v = header["REFV"] * units.degree

            self.ref_offset.x = header["OREFX"] * units.mm
            self.ref_offset.y = header["OREFY"] * units.mm
            self.ref_offset.z = header["OREFZ"] * units.mm
            self.ref_offset.u = header["OREFU"] * units.degree
            self.ref_offset.v = header["OREFV"] * units.degree

            if "ALFOC" in header:
                self.align_focus = header["ALFOC"]
        except KeyError:
            self.log.warning("Lookup table has no reference position/offset.")

        # preserved on purpose: stored coefficients are never read, the table is refit
        self.log.warning("Could not load model coeficients. Fitting new table.")
        self.fit_m2_control()

        # TODO: Check dtype of lookuptable

    def save_lookup_table(self, tablename):
        newhdu = fits.BinTableHDU(data=self.lookuptable)
        newhdu.header["REFX"] = self.ref_pos.x.to(units.mm).value
        newhdu.header["REFY"] = self.ref_pos.y.to(units.mm).value
        newhdu.header["REFZ"] = self.ref_pos.z.to(units.mm).value
        newhdu.header["REFU"] = self.ref_pos.u.to(units.degree).value
        newhdu.header["REFV"] = self.ref_pos.v.to(units.degree).value

        newhdu.header["OREFX"] = self.ref_offset.x.to(units.mm).value
        newhdu.header["OREFY"] = self.ref_offset.y.to(units.mm).value
        newhdu.header["OREFZ"] = self.ref_offset.z.to(units.mm).value
        newhdu.header["OREFU"] = self.ref_offset.u.to(units.degree).value
        newhdu.header["OREFV"] = self.ref_offset.v.to(units.degree).value

        newhdu.header["ALFOC"] = self.align_focus

        newhdu.header["NCX"] = len(self.m2coef.CX)
        newhdu.header["NCY"] = len(self.m2coef.CY)
        newhdu.header["NCZ"] = len(self.m2coef.CZ)
        newhdu.header["NCU"] = len(self.m2coef.CU)
        newhdu.header["NCV"] = len(self.m2coef.CV)

        for axis in AXES:
            for i, c in enumerate(self.m2coef[axis]):
                newhdu.header[f"C{axis}{i}"] = c

        newhdu.writeto(tablename)

    def get_lookup_table(self):
        """The lookup table as {column: [values]}, plain data for the bus."""
        table = {}
        for name in self.lookuptable.dtype.names:
            column = self.lookuptable[name]
            if column.dtype.kind == "S":
                table[name] = [v.decode() for v in column]
            else:
                table[name] = column.tolist()
        return table

    def get_state(self):
        with self.loop_control:
            return self.state

    @lock
    def activate(self):
        with self.loop_control:
            self.state = State.ACTIVE
            self._abort.clear()
            self.loop_timeout = self["update_time"]
            self.loop_control.notify()

    @lock
    def deactivate(self):
        self.log.debug("Deactivating m2 control law loop...")
        with self.loop_control:
            self.state = State.STOP
            self._abort.set()
            self.loop_timeout = None

    @lock
    def update(self, auto=False):
        self.log.debug("Updating M2 position...")

        focuser = self.get_focuser()

        self.log.debug("Getting model position...")

        position_list = self.get_model_position()

        self._abort.clear()
        for value, axis, step_key in position_list:
            self.log.debug(f"Updating {axis}")
            currentpos = focuser.get_position(axis)
            self.log.debug(
                f"Moving {axis} to {value:6.3f} (current position is {currentpos:6.3f})"
            )
            if self._abort.is_set():
                self.log.debug("M2 control sequence aborted! Stop!")
                break
            elif np.abs(value - currentpos) > 1e-3:  # FIXME: Hard coded tolerance!!!
                focuser.move_to(value / self._step(focuser, step_key), axis=axis)
            else:
                self.log.debug(f"Offset in {axis} too small... Skipping...")

        self.update_complete(position_list)

    def get_tel(self):
        if self["telescope"] is not None:
            return self.get_proxy(self["telescope"])
        else:
            return None

    def get_focuser(self):
        if self["focuser"] is not None:
            return self.get_proxy(self["focuser"])
        else:
            return None

    def _step(self, focuser, key):
        """Size of one focuser step: the focuser's own key, else ours."""
        try:
            step = focuser[key]
        except Exception:
            step = None
        if step is None:
            step = self[key]
        if step is None:
            raise ChimeraException(
                f"Focuser has no '{key}' setting: set '{key}' on {self.get_location()}."
            )
        return float(step)

    def set_ref_pos(self):
        """
        Sets reference position to current focuser position.
        :return:
        """

        focuser = self.get_focuser()
        if focuser is None:
            self.log.warning("Couldn't find focuser.")
            return False

        self.ref_pos.x = focuser.get_position(FocuserAxis.X) * units.mm
        self.ref_pos.y = focuser.get_position(FocuserAxis.Y) * units.mm
        self.ref_pos.z = focuser.get_position(FocuserAxis.Z) * units.mm
        self.ref_pos.u = focuser.get_position(FocuserAxis.U) * units.degree
        self.ref_pos.v = focuser.get_position(FocuserAxis.V) * units.degree

    def get_ref_pos(self):
        return self.ref_pos.to_dict()

    def get_current_saved_pos(self):
        return self.current_pos.to_dict()

    def get_ref_offset(self):
        return self.ref_offset.to_dict()

    def set_ref_offset(self):
        """
        Sets reference offset to current focuser position.
        :return:
        """

        focuser = self.get_focuser()
        if focuser is None:
            self.log.warning("Couldn't find focuser.")
            return False

        self.log.debug(
            f"{self.ref_pos.x} {focuser.get_position(FocuserAxis.X) * units.mm}"
        )
        self.ref_offset.x = (
            self.ref_pos.x - focuser.get_position(FocuserAxis.X) * units.mm
        )
        self.ref_offset.y = (
            self.ref_pos.y - focuser.get_position(FocuserAxis.Y) * units.mm
        )
        self.ref_offset.z = (
            self.ref_pos.z - focuser.get_position(FocuserAxis.Z) * units.mm
        )
        # preserved on purpose: U from ref V and V from ref W (never set, so 0)
        self.ref_offset.u = (
            self.ref_pos.v - focuser.get_position(FocuserAxis.U) * units.degree
        )
        self.ref_offset.v = (
            self.ref_pos.w - focuser.get_position(FocuserAxis.V) * units.degree
        )

    def go_ref_pos(self):
        focuser = self.get_focuser()
        if focuser is None:
            self.log.warning("Couldn't find focuser.")
            return False

        for axis, value in (
            (FocuserAxis.X, self.ref_pos.x.to(units.mm).value),
            (FocuserAxis.Y, self.ref_pos.y.to(units.mm).value),
            (FocuserAxis.Z, self.ref_pos.z.to(units.mm).value),
            (FocuserAxis.U, self.ref_pos.u.to(units.degree).value),
            (FocuserAxis.V, self.ref_pos.v.to(units.degree).value),
        ):
            focuser.move_to(float(value / self._step(focuser, STEP_KEY[axis])), axis)

    def save_position(self):
        focuser = self.get_focuser()
        if focuser is None:
            self.log.warning("Couldn't find focuser.")
            return False

        self.current_pos.x = focuser.get_position(FocuserAxis.X) * units.mm
        self.current_pos.y = focuser.get_position(FocuserAxis.Y) * units.mm
        self.current_pos.z = focuser.get_position(FocuserAxis.Z) * units.mm
        self.current_pos.u = focuser.get_position(FocuserAxis.U) * units.degree
        self.current_pos.v = focuser.get_position(FocuserAxis.V) * units.degree

    def setup_offset(self):
        """
        Will setup the current offset based on the saved current position and
        the actuall current position of the hexapod
        :return:
        """

        focuser = self.get_focuser()
        if focuser is None:
            self.log.warning("Couldn't find focuser.")
            return False

        self.ref_offset.x = (
            focuser.get_position(FocuserAxis.X) * units.mm - self.current_pos.x
        )
        self.ref_offset.y = (
            focuser.get_position(FocuserAxis.Y) * units.mm - self.current_pos.y
        )
        self.ref_offset.z = (
            focuser.get_position(FocuserAxis.Z) * units.mm - self.current_pos.z
        )
        self.ref_offset.u = (
            focuser.get_position(FocuserAxis.U) * units.degree - self.current_pos.u
        )
        self.ref_offset.v = (
            focuser.get_position(FocuserAxis.V) * units.degree - self.current_pos.v
        )

    def reset(self):
        self.current_pos = HexapodAxes()
        self.ref_offset = HexapodAxes()

    def calibrate(self, save=True):
        self.reset()
        self.set_ref_pos()

        offset_list = self.get_model_position()
        self.current_pos.x = offset_list[0][0] * units.mm
        self.current_pos.y = offset_list[1][0] * units.mm
        self.current_pos.z = offset_list[2][0] * units.mm
        self.current_pos.u = offset_list[3][0] * units.degree
        self.current_pos.v = offset_list[4][0] * units.degree

        self.setup_offset()

        if save:
            self.add(f"calibrate_{time.strftime('%Y%m%d-%H%M%S')}")
            if self["table"] is not None:
                root = os.path.splitext(self["table"])[0]
                self.save_lookup_table(f"{root}_{time.strftime('%Y%m%d-%H%M%S')}.fits")

    def add(self, name=""):
        tel = self.get_tel()
        if tel is None:
            self.log.warning("Couldn't find telescope.")
            return False

        focuser = self.get_focuser()
        if focuser is None:
            self.log.warning("Couldn't find focuser.")
            return False

        tdict = self._sensors(tel)

        entry = np.array(
            [
                (
                    name,
                    tel.get_alt(),
                    tel.get_az(),
                    tdict["TM1"],
                    tdict["TM2"],
                    tdict["FrontRing"],
                    tdict["TubeRod"],
                    focuser.get_position(FocuserAxis.X),
                    focuser.get_position(FocuserAxis.Y),
                    focuser.get_position(FocuserAxis.Z),
                    focuser.get_position(FocuserAxis.U),
                    focuser.get_position(FocuserAxis.V),
                    focuser.get_offset(FocuserAxis.X),
                    focuser.get_offset(FocuserAxis.Y),
                    focuser.get_offset(FocuserAxis.Z),
                    focuser.get_offset(FocuserAxis.U),
                    focuser.get_offset(FocuserAxis.V),
                    self.ref_pos.x.to(units.mm).value,
                    self.ref_pos.y.to(units.mm).value,
                    self.ref_pos.z.to(units.mm).value,
                    self.ref_pos.u.to(units.degree).value,
                    self.ref_pos.v.to(units.degree).value,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ),
            ],
            dtype=lookuptable_dtype,
        )

        self.lookuptable = np.append(
            np.asarray(self.lookuptable).astype(lookuptable_dtype), entry
        )

    @staticmethod
    def _sensors(tel):
        """The telescope sensors as {name: value}."""
        return {entry[0]: entry[1] for entry in tel.get_sensors()}

    def get_offset(self):
        tel = self.get_tel()
        alt, az = tel.get_position_alt_az()
        pos = Position.from_alt_az(Coord.from_d(alt), Coord.from_d(az))

        dist = np.array(
            [
                pos.angsep(
                    Position.from_alt_az(
                        Coord.from_d(self.lookuptable["ALT"][i]),
                        Coord.from_d(self.lookuptable["AZ"][i]),
                    )
                ).deg
                for i in range(len(self.lookuptable))
            ]
        )

        if (
            self["distance_tolerance"] is not None
            and np.min(dist) > self["distance_tolerance"]
        ):
            self.log.warning("Current position too far from closest value")
            self.state = State.RANGE

        index = np.argmin(dist)

        offsets = []
        for axis, tolerance in zip(AXES, (5e-4, 5e-4, 5e-4, 1e-5, 1e-5), strict=True):
            unit = units.mm if axis in "XYZ" else units.degree
            ref = getattr(self.ref_pos, axis.lower()).to(unit).value
            off = getattr(self.ref_offset, axis.lower()).to(unit).value
            value = (
                self.lookuptable[axis][index]
                - self.lookuptable[f"R{axis}"][index]
                + ref
                - off
            )
            offsets.append((float(value), FocuserAxis(axis), tolerance, STEP_KEY[axis]))
        return offsets

    def get_align_focus(self):
        return self.align_focus

    def set_align_focus(self, value):
        self.align_focus = value

    def get_model_position(self):
        tel = self.get_tel()
        alt, az = tel.get_position_alt_az()

        tdict = self._sensors(tel)

        coords = [*pointing_vector(alt, az), float(tdict["TubeRod"])]

        positions = []
        for axis in AXES:
            unit = units.mm if axis in "XYZ" else units.degree
            offset = getattr(self.ref_offset, axis.lower()).to(unit).value
            value = law(self.m2coef[axis], coords) + offset
            positions.append((float(value), FocuserAxis(axis), STEP_KEY[axis]))
        return positions

    def fit_m2_control(self):
        for axis in AXES:
            self._fit_m2_control_axis(axis)

        return True

    def _fit_m2_control_axis(self, axis):
        """
        Fit M2 control law for a specific axis.
        :param axis:
        :return:
        """
        p1, flag = fit_law(self.lookuptable, axis)

        self.m2coef[axis] = p1

        return flag

    def _connect_telescope_events(self):
        tel = self.get_tel()
        if tel is None:
            self.log.warning("Couldn't find telescope.")
            return True

        me = self.get_proxy()
        try:
            tel.slew_begin += me._watch_slew_begin
            tel.tracking_started += me._watch_tracking_started
            tel.tracking_stopped += me._watch_tracking_stopped
        except Exception as e:
            self.log.warning(f"Could not subscribe to telescope events yet: {e}")
            return False

        self._events_connected = True
        return True

    def _disconnect_telescope_events(self):
        if not self._events_connected:
            return
        tel = self.get_tel()
        me = self.get_proxy()
        try:
            tel.slew_begin -= me._watch_slew_begin
            tel.tracking_started -= me._watch_tracking_started
            tel.tracking_stopped -= me._watch_tracking_stopped
        except Exception as e:
            self.log.warning(f"Could not unsubscribe from telescope events: {e}")
        self._events_connected = False

    def _watch_slew_begin(self, ra, dec, epoch):
        self.deactivate()

    def _watch_tracking_started(self):
        if self["auto"]:
            self.activate()

    def _watch_tracking_stopped(self, status):
        self.deactivate()

    @event
    def update_complete(self, position):
        """
        Raised after an update with a list of (position, axis, step key).
        """
