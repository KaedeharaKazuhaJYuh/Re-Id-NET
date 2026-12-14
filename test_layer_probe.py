import unittest
import numpy as np
from layer_probe import stats,compare,evaluate

class LayerTest(unittest.TestCase):
    def test_exclude(self):
        ids=([1],[0],[-1,1,2,1],[1,0,0,1])
        ranks,ap=stats(np.ones((1,4)),ids)
        self.assertEqual((ranks[0],ap),(2,.5))
    def test_edges(self):
        loc=np.array([1,2,5,6,20,21,50,51])-1
        ids=(loc,np.zeros(8),np.arange(51),np.ones(51))
        a=np.zeros((8,51))
        b=a.copy()
        b[np.arange(8),loc]=1
        z=compare(dict(stage3=a,stage2=b),ids)
        self.assertEqual(z['stage3']['bins'],[1,2,2,2,1])
        self.assertEqual((z['stage2']['wins'],z['stage2']['wins_beyond50'],z['stage2']['recovered50']),(7,1,1))
    def test_missing(self):
        with self.assertRaises(ValueError):stats(np.ones((1,1)),([1],[0],[1],[0]))
    def test_grid(self):
        t={'stage2':np.ones((1,16,160)),'stage3':np.ones((1,16,320))}
        z=evaluate(dict(scores=dict(equal=np.ones((1,1))),tokens=t),t,([0],[0],[0],[1]))
        self.assertTrue(all(a['mAP']==1 for a in z.values()))
