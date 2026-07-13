# SPDX-FileCopyrightText: 2015-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later

import json
import logging
import os
import re
from subprocess import PIPE, STDOUT, Popen
from tempfile import NamedTemporaryFile

import numpy as np
from astropy import units
from chimera.util.sextractor import SExtractor

try:
    from donut.zernmap import ZernMap
except ImportError:
    ZernMap = None

log = logging.getLogger(__name__.replace("chimera_autoalign", "chimera"))


class MkOpticsException(Exception):  # noqa: N818
    pass


class HexapodAxes:
    def __init__(self):
        self._x = 0.0 * units.meter
        self._y = 0.0 * units.meter
        self._z = 0.0 * units.meter
        self._u = 0.0 * units.degree
        self._v = 0.0 * units.degree
        self._w = 0.0 * units.degree
        self._seeing = 0.0 * units.arcsec

    @property
    def x(self):
        return self._x

    @x.setter
    @units.quantity_input(value=units.meter)
    def x(self, value):
        self._x = value

    @property
    def y(self):
        return self._y

    @y.setter
    @units.quantity_input(value=units.meter)
    def y(self, value):
        self._y = value

    @property
    def z(self):
        return self._z

    @z.setter
    @units.quantity_input(value=units.meter)
    def z(self, value):
        self._z = value

    @property
    def u(self):
        return self._u

    @u.setter
    @units.quantity_input(value=units.degree)
    def u(self, value):
        self._u = value

    @property
    def v(self):
        return self._v

    @v.setter
    @units.quantity_input(value=units.degree)
    def v(self, value):
        self._v = value

    @property
    def w(self):
        return self._w

    @w.setter
    @units.quantity_input(value=units.degree)
    def w(self, value):
        self._w = value

    @property
    def seeing(self):
        return self._seeing

    @seeing.setter
    @units.quantity_input(value=units.arcsec)
    def seeing(self, value):
        self._seeing = value

    def __getitem__(self, item):
        if item == "comma":
            return {"X": self.x, "Y": self.y}
        elif item == "astigmatism":
            return {"U": self.u, "V": self.v}
        elif item == "focus":
            return {"Z": self.z}
        else:
            raise IndexError("Options are: comma, astigmatism or focus.")

    def __setitem__(self, key, value):
        if key == "comma":
            self.x, self.y = value[0], value[1]
        elif key == "astigmatism":
            self.u, self.v = value[0], value[1]
        elif key == "focus":
            self.z = value
        else:
            raise IndexError(f"Options are: comma, astigmatism or focus. Got {key}")


class MkOptics(SExtractor):
    ZERNPAR = {
        "donpar": [
            {
                "D": 0.8200,
                "EPS": 0.322,
                "ALAMBDA": 0.800000,
                "PIXEL": 0.55000,
                "NGRID": 64,
                "RON": 10.0000,
                "EADU": 2.00000,
                "THRESH": 0.0500000,
                "NZER": 8,
                "DATADIR": "./",
                "STATIC": "",
                "RESULT": "donut.dat",
                "PARFILE": "donut.par",
                "IMFILE": "focus.fits",
                "XC": 6869,
                "YC": 4566,
                "EFOC": 1,
            }
        ]
    }

    def __init__(self):
        """
        Donut class constructor.
        """
        SExtractor.__init__(self)

        # Basic sextractor configuration for donut detection
        self.config["PIXEL_SCALE"] = 0.55
        self.config["BACK_TYPE"] = "AUTO"
        self.config["SATUR_LEVEL"] = 60000
        self.config["DETECT_MINAREA"] = 200
        self.config["DETECT_THRESH"] = 10.0
        self.config["VERBOSE_TYPE"] = "QUIET"
        self.config["PARAMETERS_LIST"] = [
            "NUMBER",
            "X_IMAGE",
            "Y_IMAGE",
            "XWIN_IMAGE",
            "YWIN_IMAGE",
            "FLUX_BEST",
            "FWHM_IMAGE",
            "FLAGS",
        ]

        self._use_mpi = True
        self._mpi_threads = 8
        self.set_cfp(0.0 * units.meter)
        self.set_pix_scale(0.0 * units.mm)

        self.sign_x = +1.0
        self.sign_y = +1.0
        self.sign_u = +1.0
        self.sign_v = +1.0

    @units.quantity_input(cfp=units.meter)
    def set_cfp(self, cfp):
        self._cfp = cfp

    @units.quantity_input(pix=units.meter)
    def set_pix_scale(self, pix):
        self._pix = pix

    def get_cfp(self):
        return self._cfp

    def get_pix_scale(self):
        return self._pix

    cfp = property(get_cfp, set_cfp)
    pixscale = property(get_pix_scale, set_pix_scale)

    def use_mpi(self, opt=None):
        if opt is None:
            return self._use_mpi
        elif isinstance(opt, bool):
            self._use_mpi = opt
        else:
            log.warning(f"Input should be boolean or None. Got {type(opt)}")
            return self._use_mpi

    def set_mpi_threads(self, n):
        self._mpi_threads = n

    def get_mpi_threads(self):
        return self._mpi_threads

    def setup_donut(self, path=None):
        """
        Look for Donut program ('donut').
        If a full path is provided, only this path is checked.
        Raise a MkOpticsException if it failed.
        Return program and version if it succeed.
        """

        candidates = ["donut", "donut.py"]

        if path:
            candidates = [path]

        selected = None
        versionline = ""
        for candidate in candidates:
            try:
                p = Popen(
                    candidate,
                    shell=True,
                    stdin=PIPE,
                    stdout=PIPE,
                    stderr=STDOUT,
                    close_fds=True,
                )
                (_out_err, _in) = (p.stdout, p.stdin)
                versionline = _out_err.read().decode()
                if versionline.find("Donut") != -1:
                    selected = candidate
                    break
            except OSError:
                continue

        if selected is None:
            raise MkOpticsException(
                "Cannot find Donut program. Check your PATH, "
                "or provide the Donut program path in the constructor."
            )

        _program = selected

        _version_match = re.search(r"[Vv]ersion ([0-9.])+", versionline)
        if not _version_match:
            raise MkOpticsException("Cannot determine Donut version.")

        _version = _version_match.group()[8:]
        if not _version:
            raise MkOpticsException("Cannot determine Donut version.")

        return _program, _version

    def align(self, ffile):
        """
        :param ffile: Image file to be processed.
        :return: HexapodAxes with the measured offsets.
        """

        if ZernMap is None:
            raise MkOpticsException(
                "The 'donut' package is required for optical alignment. "
                "Install this plugin with the 'donut' extra to enable it."
            )

        log.debug("Running sextractor")
        self.run(ffile, clean=False)

        # Now calculates Zernike coeficients.
        outname = ffile.replace(".fits", "_zern.npy")

        tmp_cat = NamedTemporaryFile(delete=False)
        with open(tmp_cat.name, "w") as fp:
            json.dump(self.ZERNPAR, fp)

        program = os.path.expanduser("~/Develop/donut/script/donut")

        cmd = (
            f"python {program} -i {ffile} -p {tmp_cat.name} "
            f"-c {self.config['CATALOG_NAME']} -o {outname}"
        )

        if self.use_mpi():
            cmd = f"mpirun -np {self.get_mpi_threads():d} {cmd}"

        log.debug(f"Running donut with {self.get_mpi_threads():d} cores")
        log.debug(cmd)
        p = Popen(cmd, shell=True, stdout=PIPE, stderr=PIPE)
        p.wait()

        log.info("Mapping hexapod position")

        zmap = ZernMap(cfp=self.get_cfp(), pix2mm=self.get_pix_scale(), center=[0, 0])

        rcat = np.load(outname).T

        cat = np.array([])

        for col in rcat:
            cat = np.append(cat, np.array([col.reshape(-1)]))
        cat = cat.reshape(rcat.shape[0], -1)

        cat = cat[1:]

        log.debug(f"cat.shape: {cat.shape}")

        id_seeing = 2
        id_focus = 5
        id_astigx = 6
        id_astigy = 7
        id_commay = 8
        id_commax = 9

        plane_u = zmap.astigmatism(
            cat[0], cat[1], cat[id_astigx] * self.config["PIXEL_SCALE"], 0
        )
        plane_v = zmap.astigmatism(
            cat[0], cat[1], cat[id_astigy] * self.config["PIXEL_SCALE"], 1
        )
        log.debug(f"cat[0]/cat[{id_commax:d}]: {cat[id_commay].shape}")
        coma_x, mask = zmap.comma(cat[0], cat[id_commax] * self.config["PIXEL_SCALE"])
        coma_y, mask = zmap.comma(cat[1], cat[id_commay] * self.config["PIXEL_SCALE"])
        focus = zmap.map(cat[0], cat[1], cat[id_focus] * self.config["PIXEL_SCALE"])
        seeing = zmap.map(cat[0], cat[1], cat[id_seeing])

        offset = HexapodAxes()

        offset.u = self.sign_u * (plane_u["U"] + plane_v["U"]) / 2.0
        offset.v = self.sign_v * (plane_u["V"] + plane_v["V"]) / 2.0
        offset.x = self.sign_x * np.poly1d(coma_x)(0.0) * units.mm
        offset.y = self.sign_y * np.poly1d(coma_y)(0.0) * units.mm
        offset.z = focus[2] / 10.0 * units.mm
        offset.seeing = seeing[2] * units.arcsec

        return offset
