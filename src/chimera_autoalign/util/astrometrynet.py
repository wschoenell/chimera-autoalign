# SPDX-FileCopyrightText: 2016-present Tiago Ribeiro de Souza <tiago.astro@gmail.com>
# SPDX-FileCopyrightText: 2015-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later

import logging
import os
import subprocess
import time

from chimera.core.exceptions import ChimeraException
from chimera.util.image import Image
from chimera.util.sextractor import SExtractor

log = logging.getLogger(__name__.replace("chimera_autoalign", "chimera"))


class AstrometryNet:
    # staticmethod allows to use a single method of a class
    @staticmethod
    def solve_field(fullfilename, findstarmethod="astrometry.net"):
        """
        @param: fullfilename entire path to image
        @type: str

        @param: findstarmethod (astrometry.net, sex)
        @type: str

        Does astrometry to image=fullfilename
        Uses either astrometry.net or sex(tractor) as its star finder
        """

        pathname, filename = os.path.split(fullfilename)
        pathname = pathname + "/"
        basefilename, file_xtn = os.path.splitext(filename)
        # *** enforce .fits extension
        if file_xtn != ".fits":
            raise ValueError(f"File extension must be .fits it was = {file_xtn}\n")

        # *** check whether the file exists or not
        if not os.path.exists(fullfilename):
            raise OSError(f"You selected image {fullfilename}  It does not exist\n")

        # version 0.23 changed behavior of --overwrite
        # I need to specify an output filename with -o
        outfilename = basefilename + "-out"

        image = Image.from_file(fullfilename)
        try:
            ra = image["RA"]  # expects to see this in image
        except Exception:
            raise AstrometryNetException("Need RA and DEC on header")
        try:
            dec = image["DEC"]
        except Exception:
            raise AstrometryNetException("Need RA and DEC on header")
        width = image["NAXIS1"]
        height = image["NAXIS2"]
        radius = 2.0

        wcs_filename = pathname + outfilename + ".wcs"

        if findstarmethod == "astrometry.net":
            line = (
                f"solve-field {fullfilename} --no-plots --overwrite -o {outfilename} "
                f"--ra {ra} --dec {dec} --radius {radius:f}"
            )
        elif findstarmethod == "sex":
            sexoutfilename = pathname + outfilename + ".xyls"
            line = (
                f"solve-field {sexoutfilename} --no-plots --overwrite -o {outfilename} "
                "--x-column X_IMAGE --y-column Y_IMAGE --sort-column MAG_ISO "
                f"--sort-ascending --width {width:d} --height {height:d} "
                f"--ra {ra} --dec {dec} --radius {radius:f} -L 0.45 -H 0.6 -u app"
            )

            sex = SExtractor()
            sex.config["BACK_TYPE"] = "AUTO"
            sex.config["DETECT_THRESH"] = 3.0
            sex.config["DETECT_MINAREA"] = 18.0
            sex.config["VERBOSE_TYPE"] = "QUIET"
            sex.config["CATALOG_TYPE"] = "FITS_1.0"
            sex.config["CATALOG_NAME"] = sexoutfilename
            sex.config["PARAMETERS_LIST"] = ["X_IMAGE", "Y_IMAGE", "MAG_ISO"]
            sex.run(fullfilename)

        else:
            log.error("Unknown option used in astrometry.net")
            raise ValueError(f"Unknown star finder: {findstarmethod}")

        # when there is a solution astrometry.net creates a file with .solved
        # added as extension.
        is_solved = pathname + outfilename + ".solved"
        # if it is already there, make sure to delete it
        if os.path.exists(is_solved):
            os.remove(is_solved)
        log.debug(f"SOLVE {line}")
        log.debug("Starting solve-field...")
        t0 = time.time()
        subprocess.run(line.split())
        log.debug(f"Solve field finished. Took {time.time() - t0:3.2f} sec")
        # if solution failed, there will be no file .solved
        if not os.path.exists(is_solved):
            raise NoSolutionAstrometryNetException(
                "Astrometry.net could not find a solution for image: "
                f"{fullfilename} {is_solved}"
            )

        return wcs_filename


class AstrometryNetException(ChimeraException):
    pass


class NoSolutionAstrometryNetException(ChimeraException):
    pass
