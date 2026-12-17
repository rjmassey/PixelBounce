import autofit as af
import logging
import numpy as np
from typing import List, Optional

logger = logging.getLogger(__name__)

PARAMETER_BOUNDS = {
    "cti_scale": (0.0, 3.0),
    "xi": (0.0, 0.5),
    "phi": (0.0, 2*np.pi),
    "gamma": (0.01, 5.0),
    "omega": (0.1, np.pi),
    "alpha": (0.0, 5.0),
    "beta": (0.0, 5.0),
    "xi_units": (1.0, 1.0),
}


class Analysis(af.Analysis):
    def __init__(
        self,
        signal_level,
        data: np.ndarray,
        noise_map: np.ndarray,
        cti_images: Optional[List[np.ndarray]] = None,
        parameter_bounds=None,
    ):
        """
        The `Analysis` class acts as an interface between the data and model in **PyAutoFit**.

        Its `log_likelihood_function` defines how the model is fitted to the data and it is
        called many times by the non-linear search fitting algorithm.

        In this example the `Analysis` `__init__` constructor only contains the `data`
        and `noise-map`, but it can be easily extended to include other quantities.

        Parameters
        ----------
        data
            A 1D numpy array containing the data (e.g. a noisy 1D signal) fitted in the
            workspace examples.
        noise_map
            A 1D numpy array containing the noise values of the data, used for computing
            the goodness of fit metric, the log likelihood.
        """
        super().__init__()

        self.data = data
        self.noise_map = noise_map
        self.signal_level= signal_level
        self.cti_images = cti_images or []
        self.parameter_bounds = parameter_bounds or PARAMETER_BOUNDS
        self.invalid_parameter_proposal_count = 0

        if data.shape != noise_map.shape:
            raise ValueError("data and noise_map must have identical shapes")
        if cti_images is not None and len(signal_level) != len(cti_images):
            raise ValueError("signal_level and cti_images must have matching lengths")
        if len(signal_level) != data.shape[0]:
            raise ValueError("signal_level, cti_images, and data must have matching lengths")
        if not np.all(np.isfinite(noise_map)) or np.any(noise_map <= 0):
            raise ValueError("noise_map must contain finite positive values")

    def log_likelihood_function(self, instance):
        invalid_parameters = []
        for name, (lower, upper) in self.parameter_bounds.items():
            value = getattr(instance, name)
            if not np.isfinite(value) or value < lower or value > upper:
                invalid_parameters.append(f"{name}={value}")

        if invalid_parameters:
            self.invalid_parameter_proposal_count += 1
            logger.debug(
                "Rejecting out-of-prior proposal: %s",
                ", ".join(invalid_parameters),
            )
            return -np.inf

        model_data = np.zeros_like(self.data)  # shape (8, N)

        for i in range(len(self.signal_level)):
            #trail = getattr(instance, f"trail_{i}")
            signal_levels = self.signal_level[i]
            model_row = instance.model_data_from(signal_levels)
            model_data[i, :] = model_row
            

        residual_map = self.data - model_data
        chi_squared_map = (residual_map / self.noise_map) ** 2.0
        chi_squared = np.sum(chi_squared_map)
        noise_norm = np.sum(np.log(2 * np.pi * self.noise_map ** 2.0))

        return -0.5 * (chi_squared + noise_norm)