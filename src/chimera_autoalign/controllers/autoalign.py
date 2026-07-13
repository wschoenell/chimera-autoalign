# SPDX-FileCopyrightText: 2015-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later

import os
import time
from collections import OrderedDict

import numpy as np
from astropy import units
from chimera.controllers.imageserver.imagerequest import ImageRequest
from chimera.core.chimeraobject import ChimeraObject
from chimera.core.exceptions import ChimeraException
from chimera.core.lock import lock
from chimera.interfaces.autofocus import Autofocus as IAutofocus
from chimera.interfaces.autofocus import StarNotFoundException
from chimera.interfaces.camera import Shutter
from chimera.interfaces.focuser import FocuserAxis
from chimera.util.image import Image, ImageUtil

from chimera_autoalign.util.mkoptics import HexapodAxes, MkOptics


class StarDistributionException(ChimeraException):
    pass


class AutoAlignException(ChimeraException):
    pass


class AutoAlign(ChimeraObject, IAutofocus):
    """
    Auto Align
    ==========

    This controller is a subclass of AutoFocus. It will try to characterize
    the current system by measuring the zernike coefficients of out of focus
    stellar images and determine the corrections to hexapod positions for
    focus (Z), coma (X and Y) and astigmatism (U and V).

    1) take exposure to find focus star.

    2) set window and binning if necessary and start iteration:

       Get n points starting at min_pos and ending at max_pos focus positions,
       and for each position measure FWHM of a target star (currently the
       brighter star in the field).

       Fit a parabola to the FWHM points measured.

    3) Leave focuser at best focus point (parabola vertice)

    """

    __config__ = {
        "cfp": None,  # Comma free point in mm
        "d": 0.83,  # Telescope apperture Diameter in m
        "eps": 0.42,  # Size of central obscuration in m
        "alambda": 0.800,  # wavelenght of observation in micron (usually non-critical)
        "pixel": 0.55,  # Pixel scale
        "ngrid": 64,  # half-size of computing grid, 64 recommended
        "thresh": 0.05,  # relative threshould for fitted intensities
        "nzer": 8,  # number of fitted Zernike terms
        "mpi_threads": 8,
        "mpi_use": True,
        "align_focus": 0.0,
        "sign_x": +1.0,
        "sign_y": +1.0,
        "sign_u": +1.0,
        "sign_v": +1.0,
    }

    def __init__(self):
        ChimeraObject.__init__(self)

        self.image_request = None
        self.filter = None
        self.current_run = None

    def get_cam(self):
        return self.get_proxy(self["camera"])

    def get_filter(self):
        return self.get_proxy(self["filterwheel"])

    def get_focuser(self):
        return self.get_proxy(self["focuser"])

    def _get_id(self):
        return f"autoalign-{time.strftime('%Y%m%d-%H%M%S')}"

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
    ):
        self.current_run = self._get_id()

        self.image_request = ImageRequest()
        self.image_request["exptime"] = exptime or 10
        self.image_request["frames"] = 1
        self.image_request["shutter"] = Shutter.OPEN
        if binning is not None:
            self.image_request["binning"] = binning
        self.image_request["window"] = window

        if filter:
            self.filter = filter
            self.log.debug(f"Using filter {self.filter}.")
        else:
            self.filter = False
            self.log.debug("Using current filter.")

        # set focus
        focuser = self.get_focuser()
        current_focus = focuser.get_position()

        offset = float(self["align_focus"]) - current_focus
        self.log.debug(
            f"Current focus: {current_focus:f} | "
            f"AlignFocus: {self['align_focus']:f} | "
            f"Applyoffset: {offset:f}"
        )

        focuser.move_to(offset / focuser["step_z"])

        # Sets up order and threshould
        align_order = OrderedDict(
            [("comma", 0.009 * units.mm), ("astigmatism", 10.0 * units.arcsec)]
        )

        done = False
        iteration = 0
        hexapod_offset = HexapodAxes()

        camera = self.get_cam()
        pixsize = camera.get_pixel_size()[0]

        while not done:
            # 1. Take an image to work on
            self.log.debug("Taking image")
            image = self._take_image()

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
            mkopt = MkOptics()
            mkopt.sign_u = int(self["sign_u"])
            mkopt.sign_v = int(self["sign_v"])
            mkopt.sign_x = int(self["sign_x"])
            mkopt.sign_y = int(self["sign_y"])

            mkopt.set_cfp(float(self["cfp"]) * units.mm)

            mkopt.set_pix_scale(pixsize * units.micron)
            mkopt.set_mpi_threads(self["mpi_threads"])

            hexapod_offset = mkopt.align(image.filename)
            applied = False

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

            self.step_complete(hexapod_offset, None, image.filename)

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

        return hexapod_offset

    def check_distribution(self, catalog):
        """
        Separate CCD in 8 quadrants and check that are stars on all of them.

        :param catalog:
        :return:
        """
        camera = self.get_cam()
        width, height = camera.get_size()
        ngrid = 8
        wgrid = np.linspace(0, width, ngrid)
        hgrid = np.linspace(0, height, ngrid)

        star_per_grid = np.zeros((ngrid - 1, ngrid - 1))

        for i in range(ngrid - 1):
            mask_w = np.bitwise_and(
                catalog["X_IMAGE"] > wgrid[i], catalog["X_IMAGE"] < wgrid[i + 1]
            )
            for j in range(ngrid - 1):
                mask_h = np.bitwise_and(
                    catalog["Y_IMAGE"] > hgrid[j], catalog["Y_IMAGE"] < hgrid[j + 1]
                )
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
            ImageUtil.make_filename("align-$DATE")
        )

        frames = cam.expose(self.image_request)

        if not frames:
            raise AutoAlignException("Could not take an image")

        image = Image.from_url(frames[0])
        if image is None:
            raise ChimeraException(f"Could not load image from {frames[0]}")

        if not os.path.exists(image.filename):
            # If image is on a remote server, download it.
            t0 = time.time()
            self.log.debug(f"Downloading image from server to {image.filename}")
            if not ImageUtil.download(image):
                raise ChimeraException(
                    f"Error downloading image {image.filename} from {image.http()}"
                )
            self.log.debug(f"Finished download. Took {time.time() - t0:3.2f} seconds")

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

        config["DETECT_MINAREA"] = 200
        config["DETECT_THRESH"] = 10.0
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

        if axis.upper() in ["X", "Y", "Z"]:
            # move should be in steps
            steps = np.abs(offset.to(units.mm).value) / focuser[f"step_{axis.lower()}"]
            if offset.value > 0.0:
                focuser.move_out(steps, FocuserAxis(axis.upper()))
            else:
                focuser.move_in(steps, FocuserAxis(axis.upper()))
        elif axis.upper() in ["U", "V"]:
            # move should be in degrees
            steps = (
                np.abs(offset.to(units.degree).value) / focuser[f"step_{axis.lower()}"]
            )
            if offset.value > 0.0:
                focuser.move_out(steps, FocuserAxis(axis.upper()))
            else:
                focuser.move_in(steps, FocuserAxis(axis.upper()))
