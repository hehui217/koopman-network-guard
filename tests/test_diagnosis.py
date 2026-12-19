import unittest
import numpy as np
import torch
from diagnose import Multi, combine


class DiagnosisTests(unittest.TestCase):
    def test_future_cannot_change_history(self):
        x = np.random.default_rng(12).normal(size=(28, 5, 12)).astype('f')
        m = Multi(np.eye(5), 12, device='cpu', epochs=1)
        seq = m.samples(x[:16])
        np.testing.assert_array_equal(seq[-1].numpy(), x[12:16])
        self.assertEqual(tuple(seq.shape), (13,4,5,12))
        m.fit(x[:16])
        orig = m.score(x)
        x[23:] += 100
        np.testing.assert_array_equal(orig[:23], m.score(x)[:23])

    def test_scaling_uses_calibration_only(self):
        r = np.arange(20.)+1
        d = r**2
        cal = slice(5,10)
        expected = combine(r,d,cal)
        np.testing.assert_allclose(expected,combine(r*37,d/5,cal))
        d[10:] = 1e9
        np.testing.assert_array_equal(expected[:10],combine(r,d,cal)[:10])
