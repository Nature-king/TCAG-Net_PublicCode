import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tcag import alignment, data, extension, transfer


class Workflow(unittest.TestCase):
    def test_leakage(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            data.synthetic(p)
            frame = data.validate(p)
            frame.loc[0, "split"] = "test"
            frame.to_csv(p / "feature_index.csv", index=False)
            with self.assertRaisesRegex(ValueError, "leakage"):
                data.validate(p)

    def test_thresholds(self):
        np.testing.assert_array_equal(
            extension.decide(
                np.array([0.55, 0.55, 0.54, 0.1]), np.array([0.2, 0.19, 0.49, 0.5])
            ),
            [True, False, False, True],
        )

    def test_imputation(self):
        np.testing.assert_array_equal(
            alignment.impute_visual(np.full((2, 885), np.nan), np.ones(885)),
            np.ones((2, 885)),
        )

    def test_bridge(self):
        rng = np.random.default_rng(42)
        x, z = rng.uniform(0, 3, (2, 32, 9))
        y = np.arange(32) % 24
        w = transfer.reliability(rng.uniform(0, 3, (2, 24, 2, 9)))
        np.testing.assert_allclose(w.sum(0), 1)
        state = transfer.fit_bridge(x, z, y, rng.integers(0, 4, (32, 8)), w)
        a = transfer.bridge(x, z, y, state)
        self.assertTrue(((a >= 0) & (a <= 24)).all())
        np.testing.assert_allclose(a[:1], transfer.bridge(x[:1], z[:1], y[:1], state))
