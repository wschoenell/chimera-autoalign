# Autoalign

Chimera controller for telescope auto-alignment via Zernike coefficients and hexapod

This is a plugin for the [Chimera observatory control system](https://github.com/astroufsc/chimera).

It characterizes the current optical system by measuring the Zernike
coefficients of out-of-focus (donut) stellar images and determines the
corrections to apply to the hexapod positions for focus (Z), coma (X and Y)
and astigmatism (U and V). Corrections are applied iteratively through the
configured focuser (hexapod) until the residual aberrations fall below the
thresholds.

The Zernike fitting relies on the external
[donut](https://github.com/tribeiro/donut) package, which is an optional
dependency: the plugin imports and runs without it, but the alignment itself
requires it.

## Installation

```bash
pip install -U chimera_autoalign
```

Or install from source:

```bash
pip install -U git+https://github.com/astroufsc/chimera-autoalign.git
```

To enable the Zernike fitting, install the `donut` extra:

```bash
pip install -U "chimera_autoalign[donut] @ git+https://github.com/astroufsc/chimera-autoalign.git"
```

## Configuration Example

Add the following to your `chimera.config` file:

```yaml
controllers:
    - name: autoalign
      type: AutoAlign
      camera: /Camera/0
      filterwheel: /FilterWheel/0
      focuser: /Focuser/0     # hexapod, must support X/Y/Z/U/V axes
      cfp: 10.0               # comma free point in mm
      d: 0.83                 # telescope aperture diameter in m
      eps: 0.42               # size of the central obscuration in m
      alambda: 0.8            # wavelength of observation in micron
      pixel: 0.55             # pixel scale
      ngrid: 64               # half-size of the computing grid
      thresh: 0.05            # relative threshold for fitted intensities
      nzer: 8                 # number of fitted Zernike terms
      mpi_use: true           # run donut through mpirun
      mpi_threads: 8
      align_focus: 0.0        # focuser position used to take alignment images
      sign_x: 1.0             # signs of the corrections applied to each axis
      sign_y: 1.0
      sign_u: 1.0
      sign_v: 1.0
```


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
