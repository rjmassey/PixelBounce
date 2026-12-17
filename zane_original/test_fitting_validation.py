import unittest

import numpy as np

from fitting_validation import (
    PARAMETER_BOUNDS,
    filter_posterior_samples,
    validate_posterior_samples,
)


PARAMETER_NAMES = list(PARAMETER_BOUNDS)


class PosteriorValidationTest(unittest.TestCase):
    def test_accepts_values_at_and_inside_bounds(self):
        samples = np.array([
            [lower for lower, _ in PARAMETER_BOUNDS.values()],
            [upper for _, upper in PARAMETER_BOUNDS.values()],
        ])
        validate_posterior_samples(samples, PARAMETER_NAMES)

    def test_rejects_values_outside_each_bound(self):
        for column, name in enumerate(PARAMETER_NAMES):
            lower, upper = PARAMETER_BOUNDS[name]
            samples = np.array([
                [lower + (upper - lower) * 0.5 for lower, upper in PARAMETER_BOUNDS.values()]
            ])
            samples[0, column] = upper + max(1e-6, (upper - lower) * 1e-3)
            with self.assertRaisesRegex(ValueError, "out-of-prior"):
                validate_posterior_samples(samples, PARAMETER_NAMES)

    def test_rejects_nan_infinite_and_wrong_width(self):
        samples = np.zeros((2, len(PARAMETER_NAMES)))
        samples[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_posterior_samples(samples, PARAMETER_NAMES)

        with self.assertRaisesRegex(ValueError, "parameters"):
            validate_posterior_samples(np.zeros((2, 5)), PARAMETER_NAMES)

    def test_filters_nan_and_out_of_bound_rows(self):
        samples = np.array([
            [middle for middle, _ in PARAMETER_BOUNDS.values()],
            [np.nan for _ in PARAMETER_NAMES],
        ])
        filtered, indices = filter_posterior_samples(samples, PARAMETER_NAMES)
        self.assertEqual(filtered.shape[0], 1)
        np.testing.assert_array_equal(indices, np.array([0]))

    def test_cti_scale_is_first_posterior_column(self):
        samples = np.array([[
            0.5,
            0.05,
            1.0,
            1.5,
            0.5,
            1.0,
            0.5,
        ]])
        validate_posterior_samples(samples, PARAMETER_NAMES)


if __name__ == "__main__":
    unittest.main()
