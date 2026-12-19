import unittest
from pathlib import Path
import numpy as np
from data.split import prepare, prepare_demo
from evaluate.study_metrics import detection, warning, localization, episodes


class Protocol(unittest.TestCase):
    def setUp(self):
        self.y = np.array([0]*5+[2,2,3,0])

    def test_missing_real_data_never_falls_back(self):
        root = Path('outputs/protocol-test')
        with self.assertRaises(FileNotFoundError):
            prepare(root,root)
        d = prepare_demo(root)
        self.assertFalse(d['labels'][:d['ntrain']].any())
        self.assertTrue(np.isfinite(d['X']).all())

    def test_no_late_detection_credit(self):
        self.assertEqual(episodes(self.y),[(5,7,2),(7,8,3)])
        r = detection(self.y,np.arange(9),6)
        self.assertEqual((r['detected'],r['fp'],r['tp']),(1,1,1))

    def test_prewarning_requires_new_crossing_and_clean_history(self):
        warn = np.array([0,0,0,1,1,1,0,1,0],bool)
        stats, rows = warning(self.y,warn,self.y>0)
        self.assertEqual(rows[0]['lead'],1)
        late = np.arange(len(self.y)) == 4
        self.assertIsNone(warning(self.y,late,self.y>0)[1][0]['lead'])
        self.assertFalse(rows[1]['eligible'])
        self.assertEqual(stats[0]['fpr'],2/6)

    def test_random_expected_and_misses(self):
        rows = localization(self.y,self.y==2,[{0:['a','b']}]*9,[{'a'}]*9,{})
        self.assertEqual(rows[0]['conditional'],.5)
        self.assertEqual(rows[0]['end_to_end'],1/3)
        self.assertEqual(rows[1]['conditional'],1)


if __name__=='__main__':
    unittest.main()
