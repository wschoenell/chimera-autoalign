# SPDX-FileCopyrightText: 2016-present Tiago Ribeiro de Souza <tiago.astro@gmail.com>
# SPDX-FileCopyrightText: 2015-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later

import ntpath
import os
import time

from chimera.controllers.imageserver.imagerequest import ImageRequest
from chimera.controllers.imageserver.util import get_image_server
from chimera.core.chimeraobject import ChimeraObject
from chimera.core.exceptions import ChimeraException
from chimera.interfaces.camera import Shutter
from chimera.interfaces.pointverify import PointVerify as IPointVerify
from chimera.util.coord import Coord
from chimera.util.image import Image, ImageUtil
from chimera.util.position import Position

from chimera_autoalign.util.astrometrynet import (
    AstrometryNet,
    NoSolutionAstrometryNetException,
)
from chimera_autoalign.util.overscan import OverscanCorr


class AutoPVerify(ChimeraObject, IPointVerify):
    """
    Verifies telescope pointing.

    A variant of chimera's point verification that removes the overscan
    (``overscan_config``) before solving the field, then applies a single
    offset towards the solved centre.

    There are two ways of doing this:
       - verify the field the scope has been pointed to
       - choose a field (from a list of certified fields) and try verification
    """

    __config__ = {
        "overscan_config": None,
        "debug_file": None,  # If given will write all logging info to a file as well
    }

    # normal constructor
    # initialize the relevant variables
    def __init__(self):
        ChimeraObject.__init__(self)
        self.ntrials = 0  # number times we try to center on a field
        self.nfields = 0  # number of fields we try to center on
        self.checkedpointing = False  # True = Standard field is verified
        self.current_field = 0  # counts fields tried to verify
        self.image_request = None

    def get_tel(self):
        return self.get_proxy(self["telescope"])

    def get_cam(self):
        return self.get_proxy(self["camera"])

    def get_filter_wheel(self):
        return self.get_proxy(self["filterwheel"])

    def _get_fast_mode(self, cam):
        # fast_mode is a camera-driver setting, not part of the Camera interface
        try:
            return cam["fast_mode"]
        except Exception:
            return None

    def _take_image(self):
        cam = self.get_cam()
        old_mode = self._get_fast_mode(cam)
        if old_mode:
            cam["fast_mode"] = False

        self.image_request = ImageRequest()
        self.image_request["exptime"] = self["exptime"] or 10
        self.image_request["frames"] = 1
        self.image_request["shutter"] = Shutter.OPEN

        self.image_request["filename"] = os.path.basename(
            ImageUtil.make_filename("pointverify-$DATE")
        )

        frames = cam.expose(self.image_request)
        if old_mode is not None:
            cam["fast_mode"] = old_mode

        if not frames:
            raise ChimeraException("Could not take an image")

        image = Image.from_url(frames[0])
        if image is None:
            raise ChimeraException(f"Could not load image from {frames[0]}")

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
                raise ChimeraException(
                    f"Error downloading image {image_path} from {image.http()}"
                )
            self.log.debug(f"Finished download. Took {time.time() - t0:3.2f} seconds")
            image = Image.from_file(image_path)

        return image

    def point_verify(self):
        """
        Checks telescope pointing.

        Takes an image, solves it and offsets the telescope once by the
        difference between the image centre in the header and the solved one.

        Returns True if the offset was applied.
        """

        # take an image and read its coordinates off the header
        try:
            image = self._take_image()
            image_path = image.filename
            self.log.debug(f"Taking image: image name {image_path}")
            # 1.1 If there is an overscan configuration file, apply correction
            if self["overscan_config"] is not None:
                self.log.debug("Applying Overscan correction...")
                image = self._overscan_corr(image)
                image_path = image.filename

        except Exception:
            self.log.error("Can't take image")
            raise

        tel = self.get_tel()
        # analyze the previous image using
        # AstrometryNet defined in util
        try:
            wcs_name = AstrometryNet.solve_field(image_path, findstarmethod="sex")
        except NoSolutionAstrometryNetException as e:
            raise e

        wcs_image = Image.from_file(wcs_name)
        ra_wcs_center, dec_wcs_center = wcs_image.world_at(
            (image["NAXIS1"] / 2.0, image["NAXIS2"] / 2.0)
        ).dd()
        current_wcs = Position.from_ra_dec(
            Coord.from_d(ra_wcs_center), Coord.from_d(dec_wcs_center)
        )

        # save the position of first trial:
        if self.ntrials == 0:
            ra_img_center = image["CRVAL1"]  # expects to see this in image
            dec_img_center = image["CRVAL2"]
            current_image_center = Position.from_ra_dec(
                Coord.from_d(ra_img_center), Coord.from_d(dec_img_center)
            )
            self._original_center = current_image_center
            self._original_ra = ra_img_center
            self._original_dec = dec_img_center
            self.log.debug(f"Setting ra, dec for {ra_img_center}, {dec_img_center}")

            initial_position = Position.from_ra_dec(
                Coord.from_d(ra_img_center), Coord.from_d(dec_img_center)
            )
        else:
            current_image_center = self._original_center
            ra_img_center = self._original_ra
            dec_img_center = self._original_dec
            self.log.debug("Using previous ra, dec.")

        # write down the two positions for later use in mount models
        if self.ntrials == 0:
            site = self.get_site()
            logstr = (
                f"Pointing Info for Mount Model: {site.lst()} {site.mjd()} "
                f"{image['DATE-OBS']} {initial_position} {current_wcs}"
            )
            self.log.info(logstr)

        delta_ra = ra_img_center - ra_wcs_center
        delta_dec = dec_img_center - dec_wcs_center

        # *** need to do real logging here
        logstr = (
            f"{image['DATE-OBS']} ra_tel = {ra_img_center:f} "
            f"dec_tel = {dec_img_center:f} ra_img = {ra_wcs_center:f} "
            f"dec_img = {dec_wcs_center:f} "
            f"delta_ra = {Coord.from_d(delta_ra).arcsec} "
            f"delta_dec = {Coord.from_d(delta_dec).arcsec}"
        )
        self.log.debug(logstr)
        # the CENTER slew rate is gone from the telescope interface: default rate
        tel.move_offset(
            float(Coord.from_d(delta_ra).arcsec), float(Coord.from_d(delta_dec).arcsec)
        )

        return True

    def set_current_field(self, f):
        self.current_field = f
        return True

    def check_pointing(self, n_fields=1):
        """
        This method *chooses* a field to verify the telescope pointing.
        Then it does the pointing and verifies it.

        Choice is based on some catalog (Landolt here)
        We choose the field closest to zenith
        """
        # the Landolt catalog query this relied on is no longer in chimera
        raise ChimeraException(
            "check_pointing needs a Landolt field catalog, which chimera no "
            "longer provides; point the telescope and call point_verify()."
        )

    def find_standards(self):
        """
        Not yet implemented.
        The idea is to find the best standard field to do automatic setting of
        the telescope coordinates.
        It seems that for telescopes > 40cm Landolt fields suffice.
        For scopes < 40 cm on bright skies we may need to build a list of
        compact open clusters.
        """
        site = self.get_site()
        lst = site.lst()
        # *** need to come from config file
        min_mag = 6.0
        max_mag = 11.0
        self.search_standards(lst - 3, lst + 3, min_mag, max_mag)

    def search_standards(self, min_ra, max_ra, min_mag, max_mag):
        """
        Searches a catalog of standards for good standards to use
        They should be good for focusing, pointing and extinction

        @param min_ra: minimum RA of observable standard
        @type  min_ra: L{float}

        @param max_ra: maximum RA of observable standard
        @type  max_ra: L{float}

        @param min_mag: minimum magnitude of standard
        @type  min_mag: L{float}

        @param max_mag: maximum magnitude of standard
        @type  max_mag: L{float}

        should return a list of standard stars within the limits
        """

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
