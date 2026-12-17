import numpy as np
import autofit as af


class BoundedLogUniformPrior(af.LogUniformPrior):
    def log_prior_from_value(self, value, xp=np):
        in_bounds = (
            xp.isfinite(value)
            & (value >= self.lower_limit)
            & (value <= self.upper_limit)
        )
        safe_value = xp.maximum(value, self.lower_limit)
        log_normalization = np.log(np.log(self.upper_limit / self.lower_limit))
        log_density = -xp.log(safe_value) - log_normalization
        return xp.where(in_bounds, log_density, -xp.inf)
