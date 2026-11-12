# PixelBounce

PixelBounce experiments for measuring the impact of detector pixel-bounce
effects on weak-lensing flux and shear estimates.

The repository contains two command-line Python programs that combine the
original MetaCal analysis notebooks:

- `shear_test_metacal.py` runs shear-recovery tests and PixelBounce parameter
  sweeps.
- `flux_test_metacal.py` runs flux-level tests and alpha/beta scans.

Both programs expect the input stamp folders, PSF FITS files, and SExtractor
configuration to be available in the working directory. They write generated
catalogues, CSV files, and plots to the directory passed with `--outdir`
(the current directory by default).

## Requirements

The scripts are designed for a research environment containing:

- Python 3
- NumPy, pandas, matplotlib, astropy, GalSim, and tqdm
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
python shear_test_metacal.py --help
python flux_test_metacal.py --help
```

Typical commands:

```bash
# Shear recovery with the oversampled PSF
python shear_test_metacal.py shear --psf-mode 3x

# Shear recovery with a selected input-folder pattern
python shear_test_metacal.py shear \
  --psf-mode detector \
  --pattern "gal_stamps_1300_0*"

# PixelBounce sensitivity sweep
python shear_test_metacal.py sweep --n-points 5 --n-files 100

# Flux tests
python flux_test_metacal.py flux --psf-mode detector

# Alpha/beta scan
python flux_test_metacal.py scan \
  --psf-mode detector \
  --alpha 0 0.5 1 \
  --beta -0.3 0 0.3 \
  --plots loglog 3d
```

The flux scan can recreate plots from an existing CSV without rerunning the
expensive simulation:

```bash
python flux_test_metacal.py scan \
  --psf-mode detector \
  --plot-only pb_alpha_beta_dg1_vs_SN_detector.csv
```

Use `--skip-sextractor` only when the required source-extraction products
already exist. Use `--show` to display plots interactively; batch runs use a
non-interactive plotting backend by default.

## Input and output conventions

Input folders follow the naming conventions used by the source notebooks,
including patterns such as `gal_stamps_<flux>_<shear>` and
`gal_stamps_<flux>_psf`. PSF filenames and the expected folder pattern vary by
`--psf-mode`; the selected mode is documented in each script's module
docstring.

Generated files can be numerous and data-dependent. Keep large FITS,
catalogue, and plot outputs out of version control unless they are deliberately
being published as an example or regression fixture.

## Development

The scripts intentionally lazy-load heavy scientific dependencies so that
`--help` works without the full analysis environment. Before submitting
changes, at minimum verify:

```bash
python shear_test_metacal.py --help
python flux_test_metacal.py --help
```

For changes that affect numerical results, record the input data, dependency
versions, command line, and output location so the result can be reproduced.

## License

This project is released under the [MIT License](LICENSE).
