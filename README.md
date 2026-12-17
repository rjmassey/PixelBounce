# PixelBounce

PixelBounce experiments for measuring the impact of detector pixel-bounce
effects on weak-lensing shear estimates.

## Repository layout

- [science_flowdown](science_flowdown/) contains the three original weak-lensing
  experiments described below.
- [calibration](calibration/) is reserved for the Euclid charge-injection
  calibration and the serial overscan and corner-plot PDFs.
- [zane_original](zane_original/) preserves Zane Lentz’s original ArCTIc fitting
  workflow, tests and CTI calibration table for reference.

## Installation

From the repository root, install the two Python packages in editable mode
with `python -m pip install -e .`. Use `python -m pip install -e '.[science]'`
to include the scientific Python dependencies listed below. SHE_MetaCal,
the historical ArCTIc interface and SExtractor require separate setup.
The reference files in `zane_original` stay outside the installed packages.

## Science flowdown

The three command-line programs combine the original analysis notebooks.
Run the examples from the repository root.

- `euclid_galaxy_maker.py` generates paired Euclid-like FITS postage stamps.
- `shear_test_metacal.py` runs shear-recovery tests and PixelBounce parameter
  sweeps.
- `flux_test_metacal.py` runs flux-level tests and alpha/beta scans.

The stamp maker requires only NumPy, GalSim, astropy, and tqdm. The shear and
flux analysis scripts additionally expect input stamp folders, PSF FITS files,
and SExtractor configuration to be available in the working directory. They
write generated catalogues, CSV files, and plots to the directory passed with
`--outdir` (the current directory by default).

## Requirements

The scripts are designed for a research environment containing:

- Python 3
- NumPy, astropy, GalSim, and tqdm for stamp generation
- pandas and matplotlib for the analysis scripts
- [SHE_MetaCal](https://github.com/GalSim-developers/SHE_MetaCal) on
  `PYTHONPATH` or supplied with `--shemetacal-path`
- arcticpy with `pixel_bounce_new` on `PYTHONPATH` or supplied with
  `--arctic-path`
- SExtractor, unless `--skip-sextractor` is used

The default paths in the scripts are specific to the original analysis
environment. Prefer environment variables or command-line options when
running elsewhere:

```bash
export SHE_METACAL_PATH=/path/to/SHE_MetaCal/python
export ARCTIC_PATH=/path/to/arctic/python
```

## Usage

See the complete command-line help with:

```bash
python science_flowdown/euclid_galaxy_maker.py --help
python science_flowdown/shear_test_metacal.py --help
python science_flowdown/flux_test_metacal.py --help
```

Generate input stamps before running the analyses:

```bash
# Reproduce the 3x point-source notebook setup
python science_flowdown/euclid_galaxy_maker.py --preset 3x

# Generate detector-PSF galaxy stamps
python science_flowdown/euclid_galaxy_maker.py --preset detector

# Generate several flux levels with a fixed seed
python science_flowdown/euclid_galaxy_maker.py \
  --preset detector \
  --flux 1300 5200 13000 \
  --seed 1

# Generate one folder per input shear
python science_flowdown/euclid_galaxy_maker.py \
  --preset detector \
  --flux 1300 \
  --g1 0 0.005 -0.005 0.01 -0.01 0.02 -0.02
```

Each generated pair contains two FITS stamps with rotated galaxy orientations
and opposite noise realisations. The analysis scripts rely on consecutive
files being paired, so do not reorder or rename generated files. When multiple
flux or shear values are requested, `--out-dir` must contain the corresponding
`{flux}` and/or `{shear}` placeholder.

Typical commands:

```bash
# Shear recovery with the oversampled PSF
python science_flowdown/shear_test_metacal.py shear --psf-mode 3x

# Shear recovery with a selected input-folder pattern
python science_flowdown/shear_test_metacal.py shear \
  --psf-mode detector \
  --pattern "gal_stamps_1300_0*"

# PixelBounce sensitivity sweep
python science_flowdown/shear_test_metacal.py sweep --n-points 5 --n-files 100

# Flux tests
python science_flowdown/flux_test_metacal.py flux --psf-mode detector

# Alpha/beta scan
python science_flowdown/flux_test_metacal.py scan \
  --psf-mode detector \
  --alpha 0 0.5 1 \
  --beta -0.3 0 0.3 \
  --plots loglog 3d
```

The flux scan can recreate plots from an existing CSV without rerunning the
expensive simulation:

```bash
python science_flowdown/flux_test_metacal.py scan \
  --psf-mode detector \
  --plot-only pb_alpha_beta_dg1_vs_SN_detector.csv
```

Use `--skip-sextractor` only when the required source-extraction products
already exist. Use `--show` to display plots interactively; batch runs use a
non-interactive plotting backend by default.

## Input and output conventions

`euclid_galaxy_maker.py` produces folders such as
`gal_stamps_13000_0000` for the `3x` preset and `gal_stamps_5200` for the
`detector` preset. Supplying `--g1` creates shear-specific folders such as
`gal_stamps_1300_0005`, `gal_stamps_1300_0005n`, and
`gal_stamps_1300_001`. The `n` suffix marks negative shear. Standard labels
`0000`, `0005`, `001`, and `002` match the shear-test script; custom shear
values are reported by the generator and must be added to that script's
`SHEAR_MAP` before analysis.

Input folders for the analysis scripts follow the naming conventions used by
the source notebooks, including patterns such as `gal_stamps_<flux>_<shear>`
and `gal_stamps_<flux>_psf`. PSF filenames and the expected folder pattern vary
by `--psf-mode`; the selected mode is documented in each script's module
docstring.

Generated files can be numerous and data-dependent. Keep large FITS,
catalogue, and plot outputs out of version control unless they are deliberately
being published as an example or regression fixture.

## Development

The scripts intentionally lazy-load heavy scientific dependencies so that
`--help` works without the full analysis environment. Before submitting
changes, at minimum verify:

```bash
python science_flowdown/euclid_galaxy_maker.py --help
python science_flowdown/shear_test_metacal.py --help
python science_flowdown/flux_test_metacal.py --help
```

For changes that affect numerical results, record the input data, dependency
versions, command line, and output location so the result can be reproduced.

## License

This project is released under the [MIT License](LICENSE). The archived
ArCTIc files retain their [original licence](zane_original/license.txt).
