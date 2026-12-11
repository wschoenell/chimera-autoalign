# SPDX-FileCopyrightText: 2015-present Tiago Ribeiro de Souza <tiago.astro@gmail.com>
# SPDX-FileCopyrightText: 2015-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later

import ntpath
import os
import threading
import time
from collections import OrderedDict

import numpy as np
from astropy import units
from chimera.controllers.imageserver.imagerequest import ImageRequest
from chimera.controllers.imageserver.util import get_image_server
from chimera.core.chimeraobject import ChimeraObject
from chimera.core.exceptions import ChimeraException
from chimera.core.lock import lock
from chimera.interfaces.autofocus import Autofocus as IAutofocus
from chimera.interfaces.autofocus import StarNotFoundException
from chimera.interfaces.camera import Shutter
from chimera.interfaces.focuser import FocuserAxis
from chimera.util.image import Image, ImageUtil

from chimera_autoalign.util.mkoptics import HexapodAxes, MkOptics
from chimera_autoalign.util.overscan import OverscanCorr

# hexapod axes an alignment moves, in the order they are restored on stop()
ALIGN_AXES = (FocuserAxis.X, FocuserAxis.Y, FocuserAxis.Z, FocuserAxis.U, FocuserAxis.V)


class StarDistributionException(ChimeraException):
    pass


class AutoAlignException(ChimeraException):
    pass


class AutoAlignAborted(AutoAlignException):  # noqa: N818
    pass


class AutoAlign(ChimeraObject, IAutofocus):
    """
    Auto Align
    ==========

    This controller implements the Autofocus interface. It will try to
    characterize the current system by measuring the zernike coefficients of
    out of focus stellar images and determine the corrections to hexapod
    positions for focus (Z), coma (X and Y) and astigmatism (U and V).

    1) take a defocused exposure at ``align_focus``.

    2) find the stars, fit their donuts and map the Zernike terms over the
       field into hexapod offsets.

    3) apply the coma correction, else the astigmatism one, and iterate until
       both are under their thresholds; then apply the focus offset.

    ``focus()`` doubles as a command for an M2Control: step 0 updates and
    activates the control law, step -1 deactivates it, step -2 deactivates,
    resets and updates it, and a positive step runs an alignment with that
    many iterations.
    """

    __config__ = {
        "cfp": None,  # Comma free point in mm
        # donut parameters
        "d": 0.83,  # Telescope apperture Diameter in m
        "eps": 0.42,  # Central obscuration (fraction of the aperture)
        "alambda": 0.800,  # wavelenght of observation in micron (usually non-critical)
        "pixel": 0.55,  # Pixel scale in arcsec
        "ngrid": 64,  # half-size of computing grid, 64 recommended
        "thresh": 0.05,  # relative threshould for fitted intensities
        "nzer": 8,  # number of fitted Zernike terms
        "ron": 10.0,  # read-out noise in electrons
        "eadu": 2.0,  # electrons per ADU
        "efoc": 1,  # sign of the defocus
        "xc": None,  # donut's starting XC/YC; each star's own position is used
        "yc": None,
        # [x, y] pixel of the optical axis for zernmap; None is the frame centre
        "zernmap_center": None,
        # SExtractor settings for the donuts
        "satur_level": 60000,
        "detect_minarea": 200,
        "detect_thresh": 10.0,
        # donut is run as '<donut_command> -i <frame> -p <json> -c <catalog> -o <npy>'
        "donut_command": "donut",
        "donut_timeout": 300.0,  # seconds
        "mpi_threads": 8,  # 0 or 1 runs donut without mpirun
        "mpi_use": True,
        "align_focus": None,  # What focus position should be used for alignment?
        "best_align_offset": None,  # What is the optimum offset for alignment?
        "best_align_offset_tol": None,  # What is the tolerance in the optimum offset?
        "sign_x": +1.0,
        "sign_y": +1.0,
        "sign_u": +1.0,
        "sign_v": +1.0,
        "overscan_config": None,
        "comma_threshold": 0.005,  # mm
        "astigmatism_threshold": 5.0,  # arcsec
        "debug_file": None,  # If given will write all logging info to a file as well
        "history_file": None,  # If given will append final values of each iteration to a file
        "m2control": None,  # M2Control controller
        "save_m2control": True,  # save the M2Control table after recalibrating it
        "recalibrate_m2control": True,  # recalibrate M2Control after an alignment
        # step sizes (mm or deg) used when the focuser has no step_<axis> key
        "step_x": None,
        "step_y": None,
        "step_z": None,
        "step_u": None,
        "step_v": None,
    }

    def __init__(self):
        ChimeraObject.__init__(self)

        self._abort = threading.Event()
        self._abort.clear()

        self.image_request = None
        self.filter = None
        self.current_run = None

    def __start__(self):
        if self["history_file"] is not None and not os.path.exists(
            self["history_file"]
        ):
            with open(self["history_file"], "w") as fp:
                # writing header
                fp.write(
                    "NAME;FOCUSED;Position I_HEXAPOD_X;Position I_HEXAPOD_Y;"
                    "Position I_HEXAPOD_Z;Position I_HEXAPOD_U;Position I_HEXAPOD_V;"
                    "Position I_HEXAPOD_W;Position I_HA;Position I_DEC;"
                    "Position I_DOME_SLIT;Position I_DOME_FLAP;Position I_DOME_AZ;"
                    "Offset HEXAPOD_X;Offset HEXAPOD_Y;Offset HEXAPOD_Z;"
                    "Offset HEXAPOD_U;Offset HEXAPOD_V;Offset HEXAPOD_W;Offset HA;"
                    "Offset DEC;Offset DOME_AZ;Sensor TM1;Sensor TM2;Sensor TubeRod\n"
                )

    def get_cam(self):
        return self.get_proxy(self["camera"])

    def get_filter(self):
        return self.get_proxy(self["filterwheel"])

    def get_focuser(self):
        return self.get_proxy(self["focuser"])

    def get_m2cl(self):
        return self.get_proxy(self["m2control"])

    def _get_id(self):
        return f"autoalign-{time.strftime('%Y%m%d-%H%M%S')}"

    @lock
    def focus(
        self,
        filter=None,
        exptime=None,
        binning=None,
        window=None,
        start=100,
        end=6000,
        step=500,
        minmax=(0, 30),
        debug=False,
    ):
        if step == 0 and self["m2control"] is not None:
            m2cl = self.get_m2cl()
            self.log.debug("Updating M2 position...")
            m2cl.update()
            self.log.debug("Activating M2 Control Law...")
            m2cl.activate()
            return None
        elif step < 0 and self["m2control"] is not None:
            m2cl = self.get_m2cl()

            self.log.debug("Deactivating M2 Control Law...")
            m2cl.deactivate()

            if step == -2:
                self.log.debug("Resetting M2 Control Law...")
                m2cl.reset()
                self.log.debug("Updating M2 position...")
                m2cl.update()
            return None

        self.log.debug("Calling AUTOALIGN...")

        return self.align(
            filter=filter,
            exptime=exptime,
            binning=binning,
            window=window,
            niter=int(step),
            minimum_star=int(start),
            check_stellar_distribution=False,
        )

    @lock
    def align(
        self,
        filter=None,
        exptime=None,
        binning=None,
        window=None,
        intra=True,
        check_stellar_distribution=True,
        minimum_star=100,
        niter=10,
        object_name=None,
    ):
        self._abort.clear()
        self.current_run = self._get_id()

        self.image_request = ImageRequest()
        self.image_request["exptime"] = exptime or 10
        self.image_request["frames"] = 1
        self.image_request["shutter"] = Shutter.OPEN
        self.image_request["type"] = "FOCUS"
        if binning is not None:
            self.image_request["binning"] = binning
        self.image_request["window"] = window
        if object_name is not None:
            self.image_request["object_name"] = object_name

        if filter:
            self.filter = filter
            self.log.debug(f"Using filter {self.filter}.")
        else:
            self.filter = False
            self.log.debug("Using current filter.")

        # Setup m2control law controller
        m2cl = None

        if self["m2control"] is not None:
            m2cl = self.get_m2cl()
            m2cl.deactivate()

        focuser = self.get_focuser()
        start_position = self._hexapod_position(focuser)

        # set focus
        if self["align_focus"] is not None:
            current_focus = focuser.get_position()
            current_offset = self._focuser_offset(focuser)
            offset = float(self["align_focus"]) - current_focus + current_offset

            self.log.debug(
                f"Current focus: {current_focus:f} | "
                f"AlignFocus: {self['align_focus']:f} | Applyoffset: {offset:f}"
            )

            focuser.move_to(
                float(self["align_focus"]) / self._step(focuser, FocuserAxis.Z)
            )

        # Sets up order and threshould
        align_order = OrderedDict(
            [
                ("comma", self["comma_threshold"] * units.mm),
                ("astigmatism", self["astigmatism_threshold"] * units.arcsec),
            ]
        )

        done = False
        iteration = 0
        hexapod_offset = HexapodAxes()

        camera = self.get_cam()
        pixsize = camera.get_pixel_size()[0]

        while not done:
            # 1. Take an image to work on
            self.log.debug("Taking image")

            try:
                image = self._take_image()
            except Exception:
                # an exposure cut short by stop() surfaces as an error
                self._check_abort(focuser, start_position)
                raise
            self._check_abort(focuser, start_position)

            # 1.1 If there is an overscan configuration file, apply correction
            if self["overscan_config"] is not None:
                image = self._overscan_corr(image)

            # 2. Make a catalog of sources
            cat = self._find_stars(image)
            if len(cat) < minimum_star and minimum_star > 0:
                raise StarNotFoundException(
                    "Could not find the required number of stars. "
                    f"Found {len(cat):d} of {minimum_star:d}."
                )

            if check_stellar_distribution:
                self.check_distribution(cat)

            # 3. Calculate hexapod offsets
            mkopt = self._mkoptics(pixsize)

            hexapod_offset = mkopt.align(image.filename)
            self._check_abort(focuser, start_position)

            applied = False

            # Check that current focus offset is within optimum conditions
            if (self["best_align_offset"] is not None) and (
                self["best_align_offset_tol"] is not None
            ):
                focus_sign = +1 if intra else -1
                offsetdiff = (
                    hexapod_offset.z.to(units.mm).value
                    - focus_sign * self["best_align_offset"]
                )
                if np.abs(offsetdiff) > self["best_align_offset_tol"]:
                    self.log.warning(
                        f"Focus offset ({hexapod_offset.z.to(units.mm).value:f}) too "
                        f"far from optimum position ({self['best_align_offset']:f} "
                        f"+/- {self['best_align_offset_tol']:f}). "
                        f"Offseting by {offsetdiff:f}."
                    )
                    steps = float(
                        np.abs(offsetdiff) / self._step(focuser, FocuserAxis.Z)
                    )
                    if offsetdiff > 0:
                        focuser.move_out(steps, FocuserAxis.Z)
                    else:
                        focuser.move_in(steps, FocuserAxis.Z)
                    # preserved on purpose: a refocus does not count as an iteration
                    continue

            for current_aberration_name in align_order:
                apply_offset = hexapod_offset[current_aberration_name]
                # 3.1 check if offset on current aberration been corrected is
                # higher than threshold and apply correction
                for ab_key in apply_offset:
                    if (
                        np.abs(apply_offset[ab_key])
                        > align_order[current_aberration_name]
                    ):
                        self._apply_hexapod_offset(ab_key, apply_offset[ab_key])
                        applied = True

                if applied:
                    break

            self.step_complete(hexapod_offset.to_dict(), None, image.filename)

            if not applied:
                # Break if no correction was applied
                break

            iteration += 1
            if iteration >= niter:
                self.log.warning(
                    f"Iter = {iteration:d}. "
                    f"Maximum number of iterations ({niter:d}) reached."
                )
                break

        # Apply focus and return
        self._apply_hexapod_offset("Z", hexapod_offset.z)

        # If history file present, append current telescope state
        self.save_telescope_state(object_name)

        if (m2cl is not None) and (iteration < niter) and self["recalibrate_m2control"]:
            m2cl.set_align_focus(float(hexapod_offset.z.to(units.mm).value))
            m2cl.reset()
            m2cl.calibrate(self["save_m2control"])
            m2cl.activate()

        # Will leave m2cl deactivated. Should I activate it back in case it was activated?

        return hexapod_offset.to_dict()

    def stop(self):
        if not self._abort.is_set():
            self.log.info("stop() requested: aborting the alignment.")
        self._abort.set()

        # cut a running exposure short; must not block the caller
        threading.Thread(
            target=self._abort_exposure, name="autoalign-abort", daemon=True
        ).start()

    # the scheduler aborts actions with abort()
    abort = stop

    def _abort_exposure(self):
        try:
            self.get_cam().abort_exposure(readout=False)
        except Exception as e:
            self.log.debug(f"Could not abort exposure while stopping: {e}")

    def _check_abort(self, focuser, start_position):
        if not self._abort.is_set():
            return

        self.log.warning("Aborting autoalign sequence.")
        for axis, position in start_position.items():
            try:
                focuser.move_to(float(position / self._step(focuser, axis)), axis)
            except Exception:
                self.log.exception(f"Could not return {axis} to {position}.")
        raise AutoAlignAborted("Alignment aborted; hexapod returned to its start.")

    def _hexapod_position(self, focuser):
        """Current position of each axis the alignment moves (mm or deg)."""
        position = {}
        for axis in ALIGN_AXES:
            try:
                position[axis] = float(focuser.get_position(axis))
            except Exception:
                self.log.debug(f"Focuser has no {axis} position, will not restore it.")
        return position

    def _focuser_offset(self, focuser, axis=FocuserAxis.Z):
        # get_offset is a hexapod extension, not part of the Focuser interface
        try:
            return float(focuser.get_offset(axis) or 0.0)
        except Exception:
            return 0.0

    def _step(self, focuser, axis):
        """Size of one focuser step on an axis: the focuser's own key, else ours."""
        key = f"step_{str(axis).lower()}"
        try:
            step = focuser[key]
        except Exception:
            step = None
        if step is None:
            step = self[key]
        if step is None:
            raise AutoAlignException(
                f"Focuser has no '{key}' setting: set '{key}' on {self.get_location()}."
            )
        return float(step)

    def _mkoptics(self, pixsize):
        mkopt = MkOptics()
        mkopt.sign_u = int(self["sign_u"])
        mkopt.sign_v = int(self["sign_v"])
        mkopt.sign_x = int(self["sign_x"])
        mkopt.sign_y = int(self["sign_y"])

        mkopt.set_cfp(float(self["cfp"]) * units.mm)

        mkopt.set_pix_scale(pixsize * units.micron)
        mkopt.set_mpi_threads(self["mpi_threads"])
        mkopt.use_mpi(bool(self["mpi_use"]))
        mkopt.donut_command = self["donut_command"]
        mkopt.donut_timeout = self["donut_timeout"]
        mkopt.zernmap_center = self["zernmap_center"]

        mkopt.config["PIXEL_SCALE"] = self["pixel"]
        mkopt.config["SATUR_LEVEL"] = self["satur_level"]
        mkopt.config["DETECT_MINAREA"] = self["detect_minarea"]
        mkopt.config["DETECT_THRESH"] = self["detect_thresh"]

        params = {
            "D": self["d"],
            "EPS": self["eps"],
            "ALAMBDA": self["alambda"],
            "PIXEL": self["pixel"],
            "NGRID": self["ngrid"],
            "RON": self["ron"],
            "EADU": self["eadu"],
            "THRESH": self["thresh"],
            "NZER": self["nzer"],
            "EFOC": self["efoc"],
        }
        if self["xc"] is not None:
            params["XC"] = self["xc"]
        if self["yc"] is not None:
            params["YC"] = self["yc"]
        mkopt.set_donut_parameters(**params)

        return mkopt

    def save_telescope_state(self, object_name):
        """
        Save telescope state to a file in the same format as Astelos does.

        :param object_name:
        :return:
        """
        if self["history_file"] is not None:
            with open(self["history_file"], "a") as fp:
                telstate = {
                    "name": object_name,
                    "focused": "true",
                    "hpos_x": 0.0,
                    "hpos_y": 0.0,
                    "hpos_z": 0.0,
                    "hpos_u": 0.0,
                    "hpos_v": 0.0,
                    "hpos_w": 0.0,
                    "tpos_ha": 0.0,
                    "tpos_dec": 0.0,
                    "domeslit": 0.0,
                    "domeflap": 0.0,
                    "dome_az": 0.0,
                    "hoffset_x": 0.0,
                    "hoffset_y": 0.0,
                    "hoffset_z": 0.0,
                    "hoffset_u": 0.0,
                    "hoffset_v": 0.0,
                    "hoffset_w": 0.0,
                    "toffset_ha": 0.0,
                    "toffset_dec": 0.0,
                    "doffset_az": 0.0,
                    "tm1": 0.0,
                    "tm2": 0.0,
                    "tuberod": 0.0,
                }

                fp.write(
                    "{name},{focused};{hpos_x};{hpos_y};{hpos_z};{hpos_u};{hpos_v};"
                    "{hpos_w};{tpos_ha};{tpos_dec};{domeslit};{domeflap};{dome_az};"
                    "{hoffset_x};{hoffset_y};{hoffset_z};{hoffset_u};{hoffset_v};"
                    "{hoffset_w};{toffset_ha};{toffset_dec};{doffset_az};{tm1};{tm2};"
                    "{tuberod}\n".format(**telstate)
                )

    def check_distribution(self, catalog):
        """
        Separate CCD in 8 quadrants and check that are stars on all of them.

        :param catalog: list of sources, each a dict with X_IMAGE and Y_IMAGE.
        :return:
        """
        camera = self.get_cam()
        width, height = camera.get_physical_size()
        ngrid = 8
        wgrid = np.linspace(0, width, ngrid)
        hgrid = np.linspace(0, height, ngrid)

        x_image = np.array([star["X_IMAGE"] for star in catalog], dtype=float)
        y_image = np.array([star["Y_IMAGE"] for star in catalog], dtype=float)

        star_per_grid = np.zeros((ngrid - 1, ngrid - 1))

        for i in range(ngrid - 1):
            mask_w = np.bitwise_and(x_image > wgrid[i], x_image < wgrid[i + 1])
            for j in range(ngrid - 1):
                # preserved on purpose: the row band is indexed by i, not j
                mask_h = np.bitwise_and(y_image > hgrid[i], y_image < hgrid[i + 1])
                mask = np.bitwise_and(mask_w, mask_h)

                star_per_grid[i][j] += np.sum(mask)

        nstar = len(catalog) / 2 / ngrid**2

        mask_starpg = star_per_grid < nstar

        if np.any(mask_starpg):
            raise StarDistributionException(
                "Stellar distribution not suitable for optical alignment."
            )

    def _take_image(self):
        cam = self.get_cam()

        if self.filter:
            filter = self.get_filter()
            filter.set_filter(self.filter)

        self.image_request["filename"] = os.path.basename(
            ImageUtil.make_filename("align-$DATE-$TIME")
        )

        frames = cam.expose(self.image_request)

        if not frames:
            raise AutoAlignException("Could not take an image")

        image = Image.from_url(frames[0])
        if image is None:
            raise AutoAlignException(f"Could not load image from {frames[0]}")

        local_path = frames[0].split(",")[0].removeprefix("file://")
        if not os.path.exists(local_path):
            # If image is on a remote server, download it.
            # If remote is windows, the path is c:\...\image.fits, so use ntpath.
            modpath = ntpath if ":\\" in local_path else os.path
            server = get_image_server(self)
            night_dir = (
                server.default_night_dir() if server is not None else os.getcwd()
            )
            image_path = ImageUtil.make_filename(
                os.path.join(night_dir, modpath.basename(local_path))
            )
            t0 = time.time()
            self.log.debug(f"Downloading image from server to {image_path}")
            if not ImageUtil.download(image, image_path):
                raise AutoAlignException(
                    f"Error downloading image {image_path} from {image.http()}"
                )
            self.log.debug(f"Finished download. Took {time.time() - t0:3.2f} seconds")
            image = Image.from_file(image_path)

        return image

    def _find_stars(self, frame):
        config = {}
        config["PIXEL_SCALE"] = self["pixel"]
        config["BACK_TYPE"] = "AUTO"

        # CCD saturation level in ADUs.
        s = self.get_cam()["ccd_saturation_level"]
        # If there is no ccd_saturation_level on the config, use the default.
        if s is not None:
            config["SATUR_LEVEL"] = s

        # no output, please
        config["VERBOSE_TYPE"] = "QUIET"

        config["DETECT_MINAREA"] = self["detect_minarea"]
        config["DETECT_THRESH"] = self["detect_thresh"]
        config["PARAMETERS_LIST"] = [
            "NUMBER",
            "X_IMAGE",
            "Y_IMAGE",
            "XWIN_IMAGE",
            "YWIN_IMAGE",
            "FLUX_BEST",
            "FWHM_IMAGE",
            "FLAGS",
        ]

        catalog_name = os.path.splitext(frame.filename)[0] + ".catalog"
        config_name = os.path.splitext(frame.filename)[0] + ".config"
        return frame.extract(
            params=config, save_catalog=catalog_name, save_config=config_name
        )

    def _apply_hexapod_offset(self, axis, offset):
        focuser = self.get_focuser()

        self.log.debug(f"Apply Hexapod Offset with axis {axis}")
        axis = axis.upper()
        if axis in ["X", "Y", "Z"]:
            # move should be in steps
            value = offset.to(units.mm).value
            self.log.debug(f"Correcting {value:f} mm in {axis}")
        elif axis in ["U", "V"]:
            # move should be in degrees
            value = offset.to(units.degree).value
            self.log.debug(f"Correcting {value:f} deg in {axis}")
        else:
            return

        steps = float(np.abs(value) / self._step(focuser, FocuserAxis(axis)))
        if offset.value > 0.0:
            focuser.move_out(steps, FocuserAxis(axis))
        else:
            focuser.move_in(steps, FocuserAxis(axis))

    def _overscan_corr(self, frame):
        self.log.debug(f"Applying overscan correction on {frame.filename}")
        overcorr = OverscanCorr()

        overcorr.read(frame.filename)

        overcorr.load_configuration(self["overscan_config"])

        ccdout = overcorr.trim()

        path = os.path.dirname(frame.filename)
        fname = os.path.basename(frame.filename)

        trimname = os.path.join(path, "trim_" + fname)
        ccdout.write(trimname)

        self.log.debug(f"Overscan corrected image: {trimname}")
        return Image.from_file(trimname)
