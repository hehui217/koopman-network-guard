import unittest
import numpy as np
from drift_control import causal_threshold, operating_metrics


class DriftControlTests(unittest.TestCase):
    def test_future_scores_do_not_change_history(self):
        s=np.linspace(.1,.9,20)
        alarms,tau=causal_threshold(s,5,.6,alpha=.1,width=6)
        changed=s.copy(); changed[12:]=1000
        a2,t2=causal_threshold(changed,5,.6,alpha=.1,width=6)
        np.testing.assert_array_equal(alarms[:12],a2[:12])
        np.testing.assert_array_equal(tau[:12],t2[:12])
        self.assertFalse(np.array_equal(tau[12:],t2[12:]))

    def test_initial_threshold_is_used_before_update(self):
        s=np.array([1.,2.,100.,3.])
        alarms,tau=causal_threshold(s,1,.9,alpha=.1,width=3,history=[0.])
        self.assertEqual(tau[1],.9)
        self.assertTrue(alarms[1])
        self.assertAlmostEqual(tau[2],.9*.9+.1*np.quantile([0.,2.],.95))

    def test_trigger_only_affects_future_threshold(self):
        s=np.array([1.,2.,3.,4.,5.])
        trig=np.zeros(5,bool); trig[2]=True
        _,t0=causal_threshold(s,1,2.,alpha=.1,width=4,trigger=np.zeros(5,bool))
        _,t1=causal_threshold(s,1,2.,alpha=.1,width=4,trigger=trig,alpha_high=.5)
        np.testing.assert_allclose(t0[:3],t1[:3])
        self.assertGreater(t1[3],t0[3])

    def test_metrics_use_actual_operating_point(self):
        y=np.array([False,False,True,True]); s=np.array([.1,.5,.2,.9])
        out=operating_metrics(y,s,np.array([False,False,False,True]),np.array([0,1,2,3]))
        self.assertEqual((out['tp'],out['fp'],out['fn'],out['tn']),(1,0,1,2))
        self.assertAlmostEqual(out['f1'],2/3)
        self.assertAlmostEqual(out['recall_at_5fpr'],.5)
