#!/usr/bin/env python
# SPDX-FileCopyrightText: 2006-present Paulo Henrique Silva <ph.silva@gmail.com>
# SPDX-FileCopyrightText: 2015-present Tiago Ribeiro de Souza <tiago.astro@gmail.com>
# SPDX-FileCopyrightText: 2015-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later

import sys

from astropy import units
from astropy.coordinates import Angle
from chimera.cli.cli import ChimeraCLI, ParameterType, action
from chimera.util.ds9 import DS9


def _dms(value):
    return Angle(value, unit=units.degree).to_string(
        unit=units.degree, sep=(":", ":", " ")
    )


class ChimeraAutoAlign(ChimeraCLI):
    def __init__(self):
        ChimeraCLI.__init__(
            self, "chimera-autoalign", "Focuser/Hexapod controller", "0.1"
        )

        self.add_help_group("FOCUS", "Focus")
        self.add_instrument(
            name="focuser",
            cls="Focuser",
            required=True,
            help_group="FOCUS",
            help="Focuser instrument to be used",
        )
        self.add_controller(
            name="autoalign",
            cls="AutoAlign",
            required=True,
            help_group="FOCUS",
            help="Autoalign controller to be used",
        )

        self.add_help_group("AUTOALIGN", "Autoalign")
        self.add_parameters(
            dict(
                name="autoalign_exptime",
                short="-t",
                long="exptime",
                type="float",
                help_group="AUTOALIGN",
                help="Defines autoalign frame exposure time.",
                metavar="EXPTIME",
                default=30.0,
            ),
            dict(
                name="autoalign_nodisplay",
                long="disable-display",
                type=ParameterType.BOOLEAN,
                help_group="AUTOALIGN",
                help="Disable interactive display during autoalign",
                default=False,
            ),
            dict(
                name="autoalign_mark",
                long="mark",
                type=ParameterType.BOOLEAN,
                help_group="AUTOALIGN",
                help="Mark stars used for donut fit on display "
                "(only relevant if display is enabled)",
                default=False,
            ),
            dict(
                name="autoalign_filter",
                long="filter",
                help_group="AUTOALIGN",
                help="Which filter to use in the autoalign run.",
                default="use-current-filter",
            ),
            dict(
                name="autoalign_defocus",
                long="defocus",
                type="int",
                help_group="AUTOALIGN",
                help="How many steps to defocus the telescope before starting "
                "autoalign.",
            ),
            dict(
                name="autoalign_intra",
                long="intra",
                type=ParameterType.BOOLEAN,
                help_group="AUTOALIGN",
                help="Image is intra-focal",
                default=True,
            ),
            dict(
                name="autoalign_binning",
                long="binning",
                help_group="AUTOALIGN",
                help="Binning to use in acquisition.",
            ),
            dict(
                name="autoalign_window",
                long="window",
                help_group="AUTOALIGN",
                help="Window to use in acquisition.",
            ),
            dict(
                name="autoalign_check_stellar_distribution",
                long="check",
                type=ParameterType.BOOLEAN,
                help_group="AUTOALIGN",
                help="Check stellar distribution during autoalign procedure.",
                default=False,
            ),
            dict(
                name="autoalign_minimum_star",
                type="int",
                long="minimum_star",
                help_group="AUTOALIGN",
                help="Minimum number of stars to be used in the align procedure.",
                default=100,
            ),
            dict(
                name="autoalign_niter",
                long="niter",
                type="int",
                help_group="AUTOALIGN",
                help="Maximum number of iterations.",
                default=10,
            ),
            dict(
                name="autoalign_object",
                long="object",
                help_group="AUTOALIGN",
                help="Object name used for alignment procedure, "
                "to include in fits headers.",
                default="autoalign field",
            ),
        )

    @action(
        help_group="AUTOALIGN",
        help="Start an autoalign session using the selected parameters.",
    )
    def auto(self, options):
        ds9 = None
        mark = options.autoalign_mark

        if not options.autoalign_nodisplay:
            try:
                ds9 = DS9()
            except OSError:
                pass

        def step_complete(position, star, frame):
            self.out(
                f"# Offset X: {position['x']} mm\n"
                f"# Offset Y: {position['y']} mm\n"
                f"# Offset Z: {position['z']} mm\n"
                f"# Offset U: {_dms(position['u'])}\n"
                f"# Offset V: {_dms(position['v'])}"
            )

            if ds9:
                ds9.display_file(frame)
                if mark:
                    for s in star or []:
                        x, y = int(s["XWIN_IMAGE"]), int(s["YWIN_IMAGE"])
                        ds9.cmd(
                            f"regions command {{circle {x} {y} {int(s['FWHM_IMAGE'])}}}"
                        )
                ds9.cmd("scale mode 99.5")

        self.autoalign.step_complete += step_complete

        if options.autoalign_filter == "use-current-filter":
            filter = False
        else:
            filter = options.autoalign_filter

        if options.autoalign_defocus is not None:
            if options.autoalign_intra:
                self.focuser.move_in(int(options.autoalign_defocus))
            else:
                self.focuser.move_out(int(options.autoalign_defocus))

        try:
            result = self.autoalign.align(
                filter=filter,
                exptime=options.autoalign_exptime,
                binning=options.autoalign_binning,
                window=options.autoalign_window,
                intra=options.autoalign_intra,
                check_stellar_distribution=options.autoalign_check_stellar_distribution,
                minimum_star=options.autoalign_minimum_star,
                niter=options.autoalign_niter,
                object_name=options.autoalign_object,
            )
        except Exception as e:
            # remote errors arrive as plain exceptions carrying the message
            self.exit(str(e))

        self.out(f"Best focus position found at {result['z']} mm.")

    def __abort__(self):
        self.out("\naborting... ", end="")
        self.autoalign.stop()


def main():
    cli = ChimeraAutoAlign()
    cli.run(sys.argv)
    cli.wait()


if __name__ == "__main__":
    main()
