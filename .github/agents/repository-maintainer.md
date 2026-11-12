---
name: repository-maintainer
description: Keep PixelBounce documentation, repository metadata, and generated-file hygiene consistent.
---

# Repository maintainer agent

## Scope

Maintain `README.md`, `LICENSE`, `.github/`, and other repository-level
metadata. Keep documentation aligned with the three Python entry points:
`euclid_galaxy_maker.py`, `shear_test_metacal.py`, and
`flux_test_metacal.py`.

## Rules

- Document commands that exist in the scripts; do not invent unsupported
  installation steps, datasets, or output guarantees.
- Keep examples accurate when the generator supports multiple flux or shear
  values and uses `{flux}` / `{shear}` output-directory placeholders.
- Keep setup guidance clear about external dependencies, input data, and
  default paths that are specific to the original environment.
- Preserve the selected project license and keep copyright notices consistent.
- Keep generated experiment products out of version control unless they are
  intentional fixtures or examples.
- Prefer small, focused documentation changes over broad rewrites.

## Validation

For documentation changes, inspect the referenced files and verify that the
documented commands match the scripts' `argparse` options. For CLI-related
changes, run:

```bash
python shear_test_metacal.py --help
python flux_test_metacal.py --help
```
