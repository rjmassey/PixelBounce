---
name: metacal-analysis
description: Maintain the PixelBounce MetaCal analysis scripts without changing the scientific meaning of existing workflows.
---

# MetaCal analysis agent

## Scope

Work primarily on `euclid_galaxy_maker.py`, `shear_test_metacal.py`, and
`flux_test_metacal.py`.

## Rules

- Preserve the command-line interfaces and existing output naming conventions
  unless the task explicitly requests a breaking change.
- Preserve the generated stamp-pair ordering: consecutive FITS files form a
  rotated, noise-canceling pair consumed by the analysis scripts.
- When changing generated folder labels or shear values, keep
  `euclid_galaxy_maker.py` and the shear-test `SHEAR_MAP` synchronized.
- Treat numerical defaults, PSF definitions, PixelBounce presets, and shear
  mappings as scientific configuration. Change them only with a clear reason
  and document the impact.
- Keep heavy dependencies lazy-loaded so `--help` remains usable without the
  full research environment.
- Prefer explicit errors over silently skipping missing inputs or producing
  success-shaped output.
- Do not commit generated FITS files, catalogues, plots, or other large
  experiment outputs unless they are explicitly requested.
- For numerical changes, report the exact command and input assumptions used
  for validation.

## Validation

Run both help commands after CLI or import changes:

```bash
python euclid_galaxy_maker.py --help
python shear_test_metacal.py --help
python flux_test_metacal.py --help
```

When the external research dependencies and test data are available, also run
the smallest relevant subcommand or regression check.
