import unittest
import numpy as np
from detect.rolling_operator import operator_spectra, radius_trigger


class RollingOperatorTests(unittest.TestCase):
    def test_future_states_do_not_alter_history(self):
        rng=np.random.default_rng(8)
        z=rng.normal(size=(30,6,4))
        K=rng.normal(size=(4,4))
        e=operator_spectra(z,K,12,width=5)
        changed=z.copy(); changed[18:]+=20
        e2=operator_spectra(changed,K,12,width=5)
        np.testing.assert_allclose(e[:18],e2[:18])
        self.assertTrue(np.isfinite(e[4:]).all())
        self.assertTrue(np.isnan(e[:4]).all())

    def test_calibration_sets_trigger(self):
        rng=np.random.default_rng(7)
        z=np.r_[rng.normal(size=(12,5,3)),rng.normal(size=(12,5,3))+2]
        K=np.eye(3)*.9
        radii,trigger,info=radius_trigger(z,K,12,np.arange(4,12),np.arange(16,24))
        self.assertAlmostEqual(info['center'],float(np.median(radii[4:12])))
        self.assertEqual(info['limit'],float(np.quantile(abs(radii[4:12]-info['center']),.95)))
        np.testing.assert_array_equal(trigger, np.abs(radii-info['center'])>info['limit'])
