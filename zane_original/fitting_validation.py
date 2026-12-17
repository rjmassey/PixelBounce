import numpy as np


PARAMETER_BOUNDS = {
    "cti_scale": (0.0, 10.0),
    "xi": (0.0, 100.0),
    "phi": (0.0, 2*np.pi),
    "gamma": (0.01, 3.0),
    "omega": (0.1, np.pi),
    "alpha": (0.0, 5.0),
    "beta": (0.0, 5.0),
    "xi_units": (0.0, 1.0),
}


def validate_posterior_samples(samples, parameter_names):
    """Validate Emcee sample shape and every fitted parameter bound."""
    samples = np.asarray(samples)
    if samples.ndim != 2:
        raise ValueError(
            f"Expected a 2D posterior sample array, got shape {samples.shape}"
        )
    if samples.shape[1] != len(parameter_names):
        raise ValueError(
            f"Expected {len(parameter_names)} parameters, got {samples.shape}"
        )
    unknown_names = [name for name in parameter_names if name not in PARAMETER_BOUNDS]
    if unknown_names:
        raise ValueError(f"No prior bounds configured for parameters: {unknown_names}")
    if not np.all(np.isfinite(samples)):
        raise ValueError("Posterior samples contain non-finite values")

    out_of_bounds = []
    for column, name in enumerate(parameter_names):
        lower, upper = PARAMETER_BOUNDS[name]
        if np.any(samples[:, column] < lower) or np.any(samples[:, column] > upper):
            out_of_bounds.append(name)
    if out_of_bounds:
        raise ValueError(
            f"Posterior samples contain out-of-prior values for: {out_of_bounds}"
        )


def filter_posterior_samples(samples, parameter_names):
    """Return finite, in-bound posterior rows and their original indices."""
    samples = np.asarray(samples)
    if samples.ndim != 2 or samples.shape[1] != len(parameter_names):
        raise ValueError(
            f"Expected {len(parameter_names)} parameters, got {samples.shape}"
        )

    keep = np.all(np.isfinite(samples), axis=1)
    for column, name in enumerate(parameter_names):
        lower, upper = PARAMETER_BOUNDS[name]
        keep &= (samples[:, column] >= lower) & (samples[:, column] <= upper)
    return samples[keep], np.flatnonzero(keep)
