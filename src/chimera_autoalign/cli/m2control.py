#!/usr/bin/env python
# SPDX-FileCopyrightText: 2006-present Paulo Henrique Silva <ph.silva@gmail.com>
# SPDX-FileCopyrightText: 2016-present Tiago Ribeiro de Souza <tiago.astro@gmail.com>
# SPDX-FileCopyrightText: 2015-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later

import sys
import threading

from chimera.cli.cli import ChimeraCLI, action
from chimera.util.output import green, red

from chimera_autoalign.controllers.m2control import State


class ChimeraM2Control(ChimeraCLI):
    def __init__(self):
        ChimeraCLI.__init__(
            self, "chimera-m2control", "Focuser/Hexapod controller", "0.1"
        )

        self.add_help_group("M2CONTROL", "M2Control")
        self.add_controller(
            name="m2control",
            cls="M2Control",
            required=True,
            help_group="M2CONTROL",
            help="M2Control controller to be used",
        )
        self.add_instrument(
            name="tel",
            cls="Telescope",
            required=True,
            help_group="M2CONTROL",
            help="Telescope instrument to be used",
        )

        self.add_parameters(
            dict(
                name="name",
                long="name",
                default="",
                help="Name to use for the current state on lookup table.",
                metavar="NAME",
            ),
            dict(
                name="filename",
                long="file",
                short="f",
                help="Filename of the lookup table.",
                metavar="FILENAME",
            ),
        )

        self.add_help_group("ACTION", "Actions")

    def _check_stopped(self, what):
        state = self.m2control.get_state()
        if state == State.ACTIVE:
            self.exit(
                f"[{red('ERROR')}] Controller state is {green(str(state))}. "
                f"Stop it before {what}."
            )

    @action(help_group="ACTION", help="Display information about m2 control law.")
    def info(self, options):
        state = self.m2control.get_state()
        color = green if state == State.ACTIVE else red

        self.out(f"Current state: {color(str(state))} ")

        self.out("Reference position/offset:")
        position = self.m2control.get_ref_pos()
        offset = self.m2control.get_ref_offset()

        for axis in "xyzuv":
            unit = "mm" if axis in "xyz" else "deg"
            note = " (focus)" if axis == "z" else ""
            self.out(
                f"# {axis.upper()}: {position[axis]:12.6f} / {offset[axis]:12.6f} "
                f"{unit}{note}"
            )
        self.out("")

        table = self.m2control.get_lookup_table()
        self.out(f"Lookup Table ({self.m2control['table']}):")
        self.out(f"Number of points: {len(table.get('ALT', []))}")

    @action(help_group="ACTION", help="load lookuptable.")
    def load(self, options):
        if not options.filename:
            self.exit("No table. Use '-f' option.")

        self.out(f"Loading lookuptable from {options.filename} ", end="")
        try:
            self.m2control.load_lookup_table(options.filename)
        except Exception as e:
            self.exit(f"{red('FAILED')} ({e})")
        self.out(green("OK"))

    @action(help_group="ACTION", help="Plot lookuptable data points.")
    def show_table(self, options):
        import numpy as np

        try:
            import matplotlib.pyplot as plt
        except ImportError:
            self.exit("show_table needs matplotlib installed.")

        lookuptable = self.m2control.get_lookup_table()
        az = np.asarray(lookuptable["AZ"], dtype=float)
        alt = np.asarray(lookuptable["ALT"], dtype=float)

        plt.clf()
        ax = plt.subplot(111, projection="polar")
        ax.set_theta_zero_location("N")
        ax.scatter(az * np.pi / 180.0, 90 - alt, marker=".", color="r", alpha=1, s=20)
        ax.plot(az * np.pi / 180.0, 90 - alt, "b:")

        ax.grid(True)
        ax.set_yticklabels(90 - np.array(ax.get_yticks(), dtype=int))
        plt.show()

    @action(
        help_group="ACTION",
        help="Update position of the hexapod based on the lookuptable.",
    )
    def update(self, options):
        state = self.m2control.get_state()
        if state == State.ACTIVE:
            self.exit(
                f"Controller state is {green(str(state))}. "
                "Stop it before manually updating."
            )

        self.out("Updating M2 position.", end="")
        try:
            self.m2control.update()
        except Exception as e:
            self.exit(f"{red('FAILED')} ({e})")

        self.out(green("OK"))

    @action(help_group="ACTION", help="Start M2 control law.")
    def activate(self, options):
        self.out("Activating M2 control law loop.", end="")
        self.m2control.activate()
        self.out(green("OK"))

    @action(
        help_group="ACTION",
        help="Print each M2 update until interrupted (Ctrl-C).",
    )
    def monitor(self, options):
        stopped = threading.Event()

        def update_complete(position):
            self.out(" ".join(f"{p[0]:+6.3f}" for p in position))

        self.m2control.update_complete += update_complete

        try:
            stopped.wait()
        except KeyboardInterrupt:
            pass

    @action(help_group="ACTION", help="Stop M2 control law.")
    def deactivate(self, options):
        self.out("Deactivating M2 control law loop.", end="")
        self.m2control.deactivate()
        self.out(green("OK"))

    @action(
        help_group="ACTION",
        help="Add current telescope and focuser state to lookup table.",
    )
    def add(self, options):
        self.out("Adding current state to lookup table.")
        self.m2control.add(options.name)
        self.out(green("OK"))

    @action(
        help_group="ACTION",
        help="Recalibrate the reference position and offset from the current state.",
    )
    def calibrate(self, options):
        self._check_stopped("calibrating")

        self.out("Calibrating lookuptable")
        self.m2control.calibrate()
        self.out(green("OK"))

    @action(help_group="ACTION", help="Fit the M2 control law to the lookup table.")
    def fit(self, options):
        self._check_stopped("fitting")

        self.out("Fitting M2 control law")
        self.m2control.fit_m2_control()
        self.out(green("OK"))

    @action(help_group="ACTION", help="Save lookup table to a fits file.")
    def save(self, options):
        if options.filename is None:
            self.exit(f"[{red('FAIL')}] No file to save to. Give filename with '-f'")

        self.out(f"Saving lookup table to {options.filename}.")
        self.m2control.save_lookup_table(options.filename)
        self.out(green("OK"))

    @action(
        name="set_curr_pos",
        long="set-current-position",
        help_group="ACTION",
        help="Save the current position.",
    )
    def set_current_position(self, options):
        self.out("Saving current position.")
        self.m2control.save_position()

    @action(
        name="set_ref_pos",
        long="set-reference-position",
        help_group="ACTION",
        help="Set reference position.",
    )
    def set_reference_position(self, options):
        self.out("Setting reference position.")
        self.m2control.set_ref_pos()

    @action(
        name="set_ref_offset",
        long="set-reference-offset",
        help_group="ACTION",
        help="Set reference offset.",
    )
    def set_reference_offset(self, options):
        self.out("Setting reference offset.")
        self.m2control.set_ref_offset()

    @action(
        name="set_offset",
        long="set-offset",
        help_group="ACTION",
        help="Set offset with respect to current position.",
    )
    def set_offset(self, options):
        self.out("Setting reference offset.")
        self.m2control.setup_offset()

    @action(
        name="reset",
        long="reset",
        help_group="ACTION",
        help="Reset current position and offset to zero.",
    )
    def reset(self, options):
        self.out("Resetting.")
        self.m2control.reset()

    @action(
        name="go_to_reference",
        long="go-to-reference-position",
        help_group="ACTION",
        help="Go to reference position. Useful when the hexapod loses reference.",
    )
    def go_to_reference(self, options):
        self.out("Going to reference position.")
        self.m2control.go_ref_pos()


def main():
    cli = ChimeraM2Control()
    cli.run(sys.argv)
    cli.wait()


if __name__ == "__main__":
    main()
