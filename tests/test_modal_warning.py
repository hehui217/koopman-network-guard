import unittest
import numpy as np
from detect.modal_attribution import modal_scores
from detect.spectral_warning import drift_series


class ModalWarning(unittest.TestCase):
    def test_non_normal_projection(self):
        K = np.array([[.8, .4], [0., .5]])
        z = np.array([[[1., 2.]], [[2., 1.]]])
        nodes, modes = modal_scores(z, K)
        _, V = np.linalg.eig(K)
        expected = np.abs(np.linalg.solve(V, (z[1,0]-K@z[0,0])))**2
        np.testing.assert_allclose(nodes[1,0],expected.sum())
        np.testing.assert_allclose(modes[1].sum(),nodes[1].sum())

    def test_future_changes_do_not_rewrite_warning(self):
        z = np.random.default_rng(42).normal(size=(30,4,2))
        K = np.eye(2)*.8
        a = drift_series(z,K,10)
        z[20:] *= 100
        b = drift_series(z,K,10)
        np.testing.assert_array_equal(a[:20],b[:20])
        self.assertTrue(np.isfinite(b).all())


if __name__=='__main__':
    unittest.main()
