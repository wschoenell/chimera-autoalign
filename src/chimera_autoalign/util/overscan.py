# SPDX-FileCopyrightText: 2015-present Tiago Ribeiro de Souza <tiago.astro@gmail.com>
# SPDX-FileCopyrightText: 2015-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later

import configparser
import logging

import ccdproc
import numpy as np
from ccdproc.utils.slices import slice_from_string

try:
    import pyds9
except ImportError:
    pyds9 = None

log = logging.getLogger(__name__)


class CCDSection:
    def __init__(self):
        self.serial_index = 0
        self.parallel_index = 0

        self.serial_size = 0
        self.parallel_size = 0

        self.sec = None

        self.serial_scans = []
        self.serial_scans_correct = []

        self.parallel_scans = []
        self.parallel_scans_correct = []

    def get_section(self):
        return self.sec

    def set_section(self, value):
        if not isinstance(value, str):
            raise TypeError(f"Input type must be string. Got {type(value)}")

        self.sec = slice_from_string(value)
        self.serial_size = self.sec[1].stop - self.sec[1].start
        self.parallel_size = self.sec[0].stop - self.sec[0].start

    section = property(get_section, set_section)

    def config_overscan_regions(self):
        def parse_scan(scan):
            # Try to parse it to integer
            try:
                reg_len = int(scan[1])
            except ValueError:
                log.debug(
                    "Region is not convertible to int. Falling back to slice mode."
                )
                return slice_from_string(scan[1])

            if scan[0] == "serial_pre":
                log.debug(f"Serial pre-scan with {reg_len} length.")
                return self.section[0], slice(
                    self.section[1].start - reg_len, self.section[1].start
                )
            elif scan[0] == "serial_pos":
                log.debug(f"Serial pos-scan with {reg_len} length.")
                return self.section[0], slice(
                    self.section[1].stop, self.section[1].stop + reg_len
                )
            elif scan[0] == "parallel_pre":
                log.debug(f"Parallel pre-scan with {reg_len} length.")
                return (
                    slice(self.section[0].start - reg_len, self.section[0].start),
                    self.section[1],
                )
            elif scan[0] == "parallel_pos":
                log.debug(f"Parallel pos-scan with {reg_len} length.")
                return (
                    slice(self.section[0].stop, self.section[0].stop + reg_len),
                    self.section[1],
                )
            else:
                raise KeyError(
                    f"{scan[0]} is not a valid key. Should be one of serial_pre, "
                    "serial_pos, parallel_pre or parallel_pos"
                )

        for i_serial in range(len(self.serial_scans)):
            self.serial_scans[i_serial] = parse_scan(self.serial_scans[i_serial])

        for i_parallel in range(len(self.parallel_scans)):
            self.parallel_scans[i_parallel] = parse_scan(
                self.parallel_scans[i_parallel]
            )

    def __str__(self):
        return (
            f"CCDSection: {self.section} has {len(self.serial_scans)} serial "
            f"and {len(self.parallel_scans)} parallel overscans"
        )


class OverscanCorr:
    def __init__(self, *args, **kwargs):
        self.ccd = None

        self._serialports = 1
        self._parallelports = 1

        self._ccdsections = []

        self._serial_prescan_correct = []
        self._serial_posscan_correct = []
        self._parallel_prescan_correct = []
        self._parallel_posscan_correct = []

        if "config" in kwargs:
            self.load_configuration(kwargs["config"])

    def read(self, filename):
        self.ccd = ccdproc.CCDData.read(filename, unit="electron")

    def load_configuration(self, configfile):
        """
        Sample configuration file.

        [ccdconfig]
        serialports: 1
        parallelports: 1

        [section_1_1]
        region: [6:506,6:506]
        serialprescan: 6        # if int will consider overscan as comming for 1st pixel
        serialprescancorr: True
        serialposscan: [506:512,6:506] # define as a image slice
        serialposscancorr: True
        parallelprescan: [6:506,0:6] # Again with image slice
        parallelprescancorr: True
        parallelposscan: 6 # again with number of pixels, but now postscan. Start at the last pixel in the science region
        parallelposscancorr: True

        :param configfile:
        :return:
        """

        config = configparser.RawConfigParser()

        config.read(configfile)

        if config.has_section("ccdconfig"):
            self._serialports = int(config.get("ccdconfig", "serialports"))
            self._parallelports = int(config.get("ccdconfig", "parallelports"))

        for serial in range(self._serialports):
            for parallel in range(self._parallelports):
                name = f"section_{serial + 1}_{parallel + 1}"

                ccdsec = CCDSection()
                ccdsec.serial_index = serial
                ccdsec.parallel_index = parallel
                ccdsec.section = config.get(name, "region")
                ccdsec.serial_scans.append(
                    ("serial_pre", config.get(name, "serialprescan"))
                )
                ccdsec.serial_scans_correct.append(
                    config.get(name, "serialprescancorr") == "True"
                )
                ccdsec.serial_scans.append(
                    ("serial_pos", config.get(name, "serialposscan"))
                )
                ccdsec.serial_scans_correct.append(
                    config.get(name, "serialposscancorr") == "True"
                )
                ccdsec.parallel_scans.append(
                    ("parallel_pre", config.get(name, "parallelprescan"))
                )
                ccdsec.parallel_scans_correct.append(
                    config.get(name, "parallelprescancorr") == "True"
                )
                ccdsec.parallel_scans.append(
                    ("parallel_pos", config.get(name, "parallelposscan"))
                )
                ccdsec.parallel_scans_correct.append(
                    config.get(name, "parallelposscancorr") == "True"
                )
                ccdsec.config_overscan_regions()

                self._ccdsections.append(ccdsec)

    # Todo: Check that ccdsections actually makes sense.
    # Do they follow the serial/parallel order?
    # Do they overlap with each other?

    def show(self):
        """
        Display image of the CCD data with overplotted regions.

        :return:
        """
        if pyds9 is None:
            log.warning("pyds9 is not installed, cannot display the frame.")
            return

        d = pyds9.DS9()
        d.set_np2arr(self.ccd.data[self._ccdsections[0].parallel_scans[1]])

    def overscan(self):
        """
        Subtract overscan from current CCDData image.

        :return: Nothing.
        """

        overscan_img = np.zeros_like(self.ccd.data, dtype=float)

        for subarr in self._ccdsections:
            nscans = len(subarr.serial_scans) + len(subarr.parallel_scans)
            scan_level = np.zeros(nscans)
            scan_mask = np.zeros(nscans) == 0

            for i, serial in enumerate(subarr.serial_scans):
                log.debug(
                    f"Apply serial {i} correction: {subarr.serial_scans_correct[i]}"
                )
                mean = np.mean(self.ccd.data[serial])
                std = np.std(self.ccd.data[serial])
                mask = np.bitwise_and(
                    self.ccd.data[serial] > mean - 2 * std,
                    self.ccd.data[serial] < mean + 2 * std,
                )
                scan_level[i] = np.median(self.ccd.data[serial][mask])
                scan_mask[i] = subarr.serial_scans_correct[i]
                if subarr.serial_scans_correct[i]:
                    overscan_img[serial] += self.ccd.data[serial]

            for i, parallel in enumerate(subarr.parallel_scans):
                log.debug(
                    f"Apply parallel {i} correction: {subarr.parallel_scans_correct[i]}"
                )
                mean = np.mean(self.ccd.data[parallel])
                std = np.std(self.ccd.data[parallel])
                mask = np.bitwise_and(
                    self.ccd.data[parallel] > mean - 2 * std,
                    self.ccd.data[parallel] < mean + 2 * std,
                )
                scan_level[len(subarr.serial_scans) + i] = np.median(
                    self.ccd.data[parallel][mask]
                )
                scan_mask[len(subarr.serial_scans) + i] = subarr.parallel_scans_correct[
                    i
                ]

                if subarr.parallel_scans_correct[i]:
                    overscan_img[parallel] += self.ccd.data[parallel]

            overscan_img[subarr.section] += np.mean(
                np.ma.masked_invalid(scan_level[scan_mask])
            )

        newdata = np.zeros_like(self.ccd.data, dtype=float) + self.ccd.data
        newdata -= overscan_img
        self.ccd.data = newdata

        # the display is a debugging aid: optional, as in production
        if pyds9 is not None:
            d = pyds9.DS9()
            d.set_np2arr(overscan_img)

    def trim(self):
        """
        Return trimmed CCDData object.

        :return: CCDData object with trimmed array.
        """

        log.debug(
            f"CCD has {self._parallelports * self._serialports} subarrays in a "
            f"{self._parallelports} x {self._serialports} matrix."
        )

        subarraysize = [0, 0]
        for subarr in self._ccdsections:
            subarraysize[0] = max(subarraysize[0], subarr.parallel_size)
            subarraysize[1] = max(subarraysize[1], subarr.serial_size)
        log.debug(
            f"Trimmed CCD will be {subarraysize[0] * self._parallelports} x "
            f"{subarraysize[1] * self._serialports}"
        )
        newdata = np.zeros(
            (
                subarraysize[0] * self._parallelports,
                subarraysize[1] * self._serialports,
            )
        )

        for subarr in self._ccdsections:
            newdata[
                subarraysize[0] * subarr.parallel_index : subarraysize[0]
                * (subarr.parallel_index + 1),
                subarraysize[1] * subarr.serial_index : subarraysize[1]
                * (subarr.serial_index + 1),
            ] += self.ccd.data[subarr.section]
        newccd = self.ccd
        newccd.data = newdata

        return newccd


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Overscan-correct and trim a frame.")
    parser.add_argument("-f", "--filename", help="Input image name.", required=True)
    parser.add_argument("-c", "--config", help="Configuration file.", required=True)
    parser.add_argument("-o", "--output", help="Output name.")

    opt = parser.parse_args(argv)

    logging.basicConfig(
        format="%(levelname)s:%(asctime)s::%(message)s", level=logging.DEBUG
    )

    logging.info(f"Reading in {opt.filename}")

    overcorr = OverscanCorr()

    overcorr.read(opt.filename)

    logging.info(f"Loading configuration from {opt.config}")

    overcorr.load_configuration(opt.config)

    logging.info("Applying overscan...")

    overcorr.overscan()

    logging.info("Trimming...")

    ccdout = overcorr.trim()

    if opt.output is not None:
        logging.info(f"Saving result to {opt.output}...")

        ccdout.write(opt.output)


if __name__ == "__main__":
    main()
