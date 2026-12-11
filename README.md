# Autoalign

Chimera controller for telescope auto-alignment via Zernike coefficients and hexapod

This is a plugin for the [Chimera observatory control system](https://github.com/astroufsc/chimera).

It characterizes the current optical system by measuring the Zernike
coefficients of out-of-focus (donut) stellar images and determines the
corrections to apply to the hexapod positions for focus (Z), coma (X and Y)
and astigmatism (U and V). Corrections are applied iteratively through the
configured focuser (hexapod) until the residual aberrations fall below the
thresholds.

The plugin provides:

- `AutoAlign`, the alignment controller. It implements chimera's `Autofocus`
  interface, so the scheduler can run it as an autofocus action (see
  [Autofocus actions](#autofocus-actions)).
- `M2Control`, an M2 (hexapod) control law: a model of each hexapod axis
  against the pointing direction and the tube temperature, fitted to a lookup
  table and applied while the telescope tracks.
- `AutoPVerify`, a pointing verification controller that plate-solves an
  overscan-trimmed frame with astrometry.net and offsets the telescope.
- the `chimera-autoalign` and `chimera-m2control` command line tools.

The Zernike fitting relies on the external
[donut](https://github.com/astroufsc/donut) package, which is an optional
dependency: the plugin imports and runs without it, but the alignment itself
requires it. The alignment also needs
[SExtractor](https://github.com/astromatic/sextractor) on the `PATH`.

## Installation

```bash
uv pip install -U git+https://github.com/astroufsc/chimera-autoalign.git
```

To enable the Zernike fitting, install the `donut` extra:

```bash
uv pip install -U "chimera_autoalign[donut] @ git+https://github.com/astroufsc/chimera-autoalign.git"
```

donut runs as a separate program, `<donut_command> -i <frame> -p <params.json>
-c <catalog> -o <out.npy>`, under `mpirun -np <mpi_threads>` when
`mpi_threads` is above 1 and `mpi_use` is true. For MPI runs install donut
with its `mpi` extra (mpi4py).

## Configuration Example

Add the following to your `chimera.config` file. The numbers are examples:
use your telescope's optics, detector and hexapod.

```yaml
controllers:
    - type: AutoAlign
      name: align
      camera: /Camera/0
      filterwheel: /FilterWheel/0
      focuser: /Focuser/0      # hexapod, X/Y/Z/U/V axes
      m2control: /M2Control/m2 # optional, see below
      cfp: 290.0               # coma free point in mm
      # donut parameters
      d: 0.8                   # aperture diameter in m
      eps: 0.3                 # central obscuration, fraction of the aperture
      alambda: 0.8             # wavelength in micron
      pixel: 0.55              # pixel scale in arcsec
      ngrid: 64                # half-size of the computing grid
      ron: 10.0                # read-out noise in electrons
      eadu: 2.0                # electrons per ADU
      thresh: 0.05             # relative threshold for fitted intensities
      nzer: 8                  # number of fitted Zernike terms
      efoc: 1                  # sign of the defocus
      xc: 5000                 # donut's starting XC/YC (optional)
      yc: 5000
      zernmap_center: [5000, 5000]  # optical axis pixel; default frame centre
      # SExtractor settings for the donuts
      satur_level: 60000
      detect_minarea: 200
      detect_thresh: 10.0
      # donut program
      donut_command: donut
      donut_timeout: 300.0     # seconds
      mpi_use: true
      mpi_threads: 16          # 0 or 1 runs donut without mpirun
      # alignment
      align_focus: 2.0         # Z position (mm) for the alignment frames
      best_align_offset: 0.1   # wanted focus offset (mm) of those frames
      best_align_offset_tol: 0.02
      comma_threshold: 0.008   # mm
      astigmatism_threshold: 5.0  # arcsec
      sign_x: 1.0              # signs of the corrections of each axis
      sign_y: -1.0
      sign_u: 1.0
      sign_v: -1.0
      overscan_config: /path/to/overscan.conf  # optional, see below
      history_file: /path/to/history.csv       # optional
      # after an alignment, recalibrate the M2Control reference
      recalibrate_m2control: true
      save_m2control: true     # and save the updated lookup table
      # step sizes (mm or deg), used when the focuser has no step_<axis> key
      step_x: 0.001
      step_y: 0.001
      step_z: 0.001
      step_u: 0.001
      step_v: 0.001

    - type: M2Control
      name: m2
      focuser: /Focuser/0
      telescope: /Telescope/0
      table: /path/to/lookuptable.fits
      update_time: 120         # seconds between updates while active
      auto: false              # start the law on every tracking start
```

The focuser steps are converted with the focuser's own `step_<axis>` keys
when it has them (as hexapod drivers do), else with the controller's
`step_<axis>` keys.

### M2 control law

`M2Control` reads a FITS lookup table with the columns `NAME, ALT, AZ, TM1,
TM2, FrontRing, TubeRod, X, Y, Z, U, V, DX..DV, RX..RV, MASK_*` and fits, for
each axis, `p0 + p1*gx + p2*gy + p3*gz + p4*T + p5*T**2`, where `(gx, gy, gz)`
is the pointing vector and `T` the `TubeRod` temperature. The table is refit
every time it is loaded. While active, the law moves the hexapod every
`update_time` seconds; a slew or a tracking stop deactivates it.

It needs a telescope with `get_sensors()` (a list of `(name, value, unit)`
with the `TubeRod`, `TM1`, `TM2` and `FrontRing` sensors) and, to add table
rows, a focuser with `get_offset(axis)`. These are hexapod telescope
extensions, not part of chimera's interfaces.

### Autofocus actions

`AutoAlign.focus()` doubles as a command for the M2 control law:

| `step` | action |
| --- | --- |
| `0` | update the hexapod from the law and activate it |
| `-1` | deactivate the law |
| `-2` | deactivate, reset the reference offset and update |
| `> 0` | align with at most `step` iterations and `start` minimum stars |

`stop()` (or `abort()`) stops an alignment and returns the hexapod to where it
started.

### Overscan configuration

```ini
[ccdconfig]
serialports: 2
parallelports: 1

[section_1_1]
region: [0:2048,6:1030]   # science pixels, numpy order [rows, columns]
serialprescan: 6          # an int is a size next to the region
serialprescancorr: False
serialposscan: [0:2048,1030:1036]  # or an explicit slice
serialposscancorr: False
parallelprescan: 0
parallelprescancorr: False
parallelposscan: 0
parallelposscancorr: False

[section_2_1]
...
```

AutoAlign trims the frame to the science sections before measuring it.

## Command line

```bash
chimera-autoalign --auto --exptime 10 --niter 5
chimera-m2control --info
chimera-m2control --update
chimera-m2control --activate
chimera-m2control --monitor
chimera-m2control --calibrate
chimera-m2control --save -f /path/to/new-table.fits
```

Run each with `--help` for the full list of actions.

## Development

### Setup Development Environment

```bash
# Clone the repository
git clone https://github.com/astroufsc/chimera-autoalign.git
cd chimera-autoalign

# Install dependencies
uv sync

# Install pre-commit hooks
uv run pre-commit install --install-hooks
```

### Running Tests

```bash
uv run pytest
```

### Code Quality

This project uses:
- [Ruff](https://docs.astral.sh/ruff/) for linting and formatting
- [pre-commit](https://pre-commit.com/) for automated checks

```bash
# Run linter
uv run ruff check

# Run formatter
uv run ruff format

# Run all pre-commit hooks
uv run pre-commit run --all-files
```

## License

GPL-2.0-or-later

## Contact

For more information, contact us on chimera's discussion list:
https://groups.google.com/forum/#!forum/chimera-discuss

Bug reports and patches are welcome and can be sent over our GitHub page:
https://github.com/astroufsc/chimera-autoalign
