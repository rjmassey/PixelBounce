import unittest
from types import SimpleNamespace

import numpy as np

from Analysis import Analysis
from fitting_priors import BoundedLogUniformPrior


class AnalysisLikelihoodTest(unittest.TestCase):
    def test_single_signal_uses_one_model_row(self):
        data = np.zeros((1, 29))
        noise_map = np.ones_like(data)
        analysis = Analysis(
            signal_level=[123.0],
            data=data,
            noise_map=noise_map,
        )
        evaluated_levels = []

        def model_data_from(signal_level):
            evaluated_levels.append(signal_level)
            return np.zeros(29)

        log_likelihood = analysis.log_likelihood_function(
            SimpleNamespace(
                cti_scale=1.0,
                xi=0.1,
                phi=1.0,
                gamma=1.0,
                omega=1.0,
                alpha=0.0,
                beta=0.0,
                xi_units=1.0,
                model_data_from=model_data_from,
            )
        )

        self.assertEqual(evaluated_levels, [123.0])
        self.assertAlmostEqual(log_likelihood, -0.5 * 29 * np.log(2 * np.pi))

    def test_rejects_negative_pixel_bounce_parameters_before_model_evaluation(self):
        analysis = Analysis(
            signal_level=[123.0],
            data=np.zeros((1, 29)),
            noise_map=np.ones((1, 29)),
        )
        instance = SimpleNamespace(
            cti_scale=1.0,
            xi=0.1,
            phi=1.0,
            gamma=-0.1,
            omega=1.0,
            alpha=0.0,
            beta=0.0,
            xi_units=1.0,
            model_data_from=lambda _: self.fail("Invalid proposal reached the model"),
        )

        log_likelihood = analysis.log_likelihood_function(instance)

        self.assertEqual(log_likelihood, -np.inf)
        self.assertEqual(analysis.invalid_parameter_proposal_count, 1)

    def test_log_uniform_prior_has_log_density_and_enforces_bounds(self):
        prior = BoundedLogUniformPrior(0.1, 10.0)
        expected = -np.log(1.0) - np.log(np.log(100.0))

        self.assertAlmostEqual(prior.log_prior_from_value(1.0), expected)
        self.assertEqual(prior.log_prior_from_value(0.0), -np.inf)
        self.assertEqual(prior.log_prior_from_value(11.0), -np.inf)


if __name__ == "__main__":
    unittest.main()
