# Original charge-injection fit

These eight files are the additions to the root of Zane Lentz’s
[arctic_pb](https://github.com/zanedlentz/arctic_pb/compare/6f5153582aca00b7b0cc11ab04b2c58a7502400d...74e1bcffa6c97c0b85f976ee574d9c87cc2deec8)
that remain at [74e1bcf](https://github.com/zanedlentz/arctic_pb/tree/74e1bcffa6c97c0b85f976ee574d9c87cc2deec8).
They are unchanged. The [licence](license.txt) is from the same revision.

- `ARCTIC_RUNpb-phi_model.py` reads the FITS exposures and runs the fit.
- `Analysis.py`, `Trails.py`, `fitting_priors.py` and `fitting_validation.py`
  implement the likelihood, trail model, priors and checks.
- `CTI_DATA.txt` contains the CTI calibration.
- `test_analysis_likelihood.py` and `test_fitting_validation.py` are the original tests.

The driver expects the original FITS data under
`cti_20240525_groupA/cti_20240525_groupA/` beside the script. Those data are
not included. The original fork also modified `include/ccd.hpp` and
`python/arcticpy/pixel_bounce.py`. To reproduce that environment, use the
linked revision of ArCTIc and the original analysis dependencies.

New calibration code belongs in [calibration](../calibration/).

## Original tests

Run `python -m unittest discover -s zane_original` from the repository root
in the original analysis environment. At the archived revision,
`test_cti_scale_is_first_posterior_column` supplies seven sample values for
eight parameter names. The validator rejects that fixture. The test and
validator are preserved as published.
