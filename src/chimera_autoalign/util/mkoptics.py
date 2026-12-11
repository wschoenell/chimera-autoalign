# SPDX-FileCopyrightText: 2015-present Tiago Ribeiro de Souza <tiago.astro@gmail.com>
# SPDX-FileCopyrightText: 2015-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later

import copy
import json
import logging
import os
import re
import shlex
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np
from astropy import units
from astropy.io import fits
from chimera.util.sextractor import SExtractor

try:
    from donut import zernmap
except ImportError:
    zernmap = None

log = logging.getLogger(__name__.replace("chimera_autoalign", "chimera"))

if zernmap is not None:
    # keep zernmap's clipping passes in chimera's log, as production does
    zernmap.log = log


class MkOpticsException(Exception):  # noqa: N818
    pass


class HexapodAxes:
    # py2 ran this as an old-style class whose setters never fired: plain values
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

    def to_dict(self):
        """Plain floats for the bus: x, y, z in mm; u, v, w in deg; seeing in arcsec."""
        return {
            "x": float(self.x.to(units.mm).value),
            "y": float(self.y.to(units.mm).value),
            "z": float(self.z.to(units.mm).value),
            "u": float(self.u.to(units.degree).value),
            "v": float(self.v.to(units.degree).value),
            "w": float(self.w.to(units.degree).value),
            "seeing": float(self.seeing.to(units.arcsec).value),
        }


class MkOptics(SExtractor):
    # D, EPS, PIXEL and the rest are overwritten by the AutoAlign config
    ZERNPAR = {
        "donpar": [
            {
                "D": 0.83,
                "EPS": 0.42,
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

        self.zernpar = copy.deepcopy(self.ZERNPAR)

        self._use_mpi = True
        self._mpi_threads = 8
        self.donut_command = "donut"
        self.donut_timeout = 300.0
        # pixel of the optical axis for zernmap; None is the frame centre
        self.zernmap_center = None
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

    def set_donut_parameters(self, **params):
        """Update the donut parameters (ZERNPAR keys: D, EPS, PIXEL, ...)."""
        self.zernpar["donpar"][0].update(params)

    def setup_donut(self, path=None):
        """
        Look for Donut program ('donut').
        If a full path is provided, only this path is checked.
        Raise a MkOpticsException if it failed.
        Return program and version if it succeed.
        """

        candidates = [path] if path else ["donut", "donut.py"]

        selected = None
        versionline = ""
        for candidate in candidates:
            try:
                p = subprocess.run(
                    shlex.split(candidate),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
            except (OSError, subprocess.TimeoutExpired):
                continue
            versionline = p.stdout + p.stderr
            if versionline.find("Donut") != -1:
                selected = candidate
                break

        if selected is None:
            raise MkOpticsException(
                "Cannot find Donut program. Check your PATH, "
                "or provide the Donut program path in the constructor."
            )

        _version_match = re.search(r"[Vv]ersion ([0-9.])+", versionline)
        if not _version_match:
            raise MkOpticsException("Cannot determine Donut version.")

        _version = _version_match.group()[8:]
        if not _version:
            raise MkOpticsException("Cannot determine Donut version.")

        return selected, _version

    def donut_argv(self, ffile, parfile, catalog, outname):
        """The donut command line, under mpirun when more than one rank is used."""
        command = self.donut_command
        if isinstance(command, str):
            command = shlex.split(command)
        argv = [*command, "-i", ffile, "-p", parfile, "-c", catalog, "-o", outname]

        threads = int(self.get_mpi_threads() or 0)
        if self.use_mpi() and threads > 1:
            argv = ["mpirun", "-np", str(threads), *argv]

        return argv

    def run_donut(self, ffile, parfile, catalog, outname):
        argv = self.donut_argv(ffile, parfile, catalog, outname)

        log.debug(f"Running donut with {self.get_mpi_threads():d} cores")
        log.debug(" ".join(argv))
        try:
            subprocess.run(
                argv,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=self.donut_timeout,
                check=True,
            )
        except subprocess.TimeoutExpired as e:
            raise MkOpticsException(
                f"donut did not finish in {self.donut_timeout} s: {' '.join(argv)}"
            ) from e
        except subprocess.CalledProcessError as e:
            tail = (e.stderr or "").strip().splitlines()[-5:]
            raise MkOpticsException(
                f"donut failed with exit code {e.returncode}: " + " | ".join(tail)
            ) from e
        except OSError as e:
            raise MkOpticsException(f"Could not run donut ({argv[0]}): {e}") from e

    def align(self, ffile):
        """
        :param ffile: Image file to be processed.
        :return: HexapodAxes with the measured offsets.
        """

        if zernmap is None:
            raise MkOpticsException(
                "The 'donut' package is required for optical alignment. "
                "Install this plugin with the 'donut' extra to enable it."
            )

        log.debug("Running sextractor")
        self.run(ffile, clean=False)

        # Now calculates Zernike coeficients.
        outname = ffile.replace(".fits", "_zern.npy")

        with NamedTemporaryFile("w", suffix=".json", delete=False) as fp:
            json.dump(self.zernpar, fp)
            parfile = fp.name

        try:
            self.run_donut(
                ffile, parfile, os.path.abspath(self.config["CATALOG_NAME"]), outname
            )
        finally:
            os.unlink(parfile)

        log.info("Mapping hexapod position")

        center = self.zernmap_center
        if center is None:
            hdr = fits.getheader(ffile)
            center = [hdr["NAXIS1"] / 2.0, hdr["NAXIS2"] / 2.0]

        zmap = zernmap.ZernMap(
            cfp=self.get_cfp(), pix2mm=self.get_pix_scale(), center=list(center)
        )

        # flatten any leading axes: (ranks, per-rank, cols) or (sources, cols)
        rcat = np.load(outname)
        rcat = rcat.reshape(-1, rcat.shape[-1]).T

        # preserved on purpose: failed fits (flag 0, all-zero rows) still reach zernmap
        cat = rcat[1:]

        log.debug(f"cat.shape: {cat.shape}")

        id_seeing = 2
        id_focus = 5
        id_astigx = 6
        id_astigy = 7
        id_commay = 8
        id_commax = 9

        pixel_scale = self.config["PIXEL_SCALE"]

        plane_u = zmap.astigmatism(cat[0], cat[1], cat[id_astigx] * pixel_scale, 0)
        plane_v = zmap.astigmatism(cat[0], cat[1], cat[id_astigy] * pixel_scale, 1)
        log.debug(f"cat[0]/cat[{id_commax:d}]: {cat[id_commay].shape}")
        coma_x, mask = zmap.comma(
            [cat[0], cat[1]], cat[id_commax] * pixel_scale, 0, xrange=10.0, niter=3
        )
        coma_y, mask = zmap.comma(
            [cat[0], cat[1]], cat[id_commay] * pixel_scale, 1, xrange=10.0, niter=3
        )
        focus = zmap.map(cat[0], cat[1], cat[id_focus] * pixel_scale)
        seeing = zmap.map(cat[0], cat[1], cat[id_seeing])

        offset = HexapodAxes()

        offset.u = self.sign_u * (plane_u["U"] + plane_v["U"]) / 2.0
        offset.v = self.sign_v * (plane_u["V"] + plane_v["V"]) / 2.0
        offset.x = self.sign_x * np.poly1d(coma_x)(0.0) * units.mm
        offset.y = self.sign_y * np.poly1d(coma_y)(0.0) * units.mm
        offset.z = focus[2] / 10.0 * units.mm
        offset.seeing = seeing[2] * units.arcsec

        return offset
