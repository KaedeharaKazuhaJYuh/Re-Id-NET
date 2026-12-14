import unittest
import numpy as np
from market_boundary import metrics,evaluate,summarize
class MarketTest(unittest.TestCase):
    def test_filtered(self):
        ids=(np.array([1]),np.array([0]),np.array([1]+[2]*49+[1]),np.array([0]+[1]*50))
        self.assertEqual(metrics(np.ones((1,51)),ids).tolist(),[[0,1/50,0,1]])
    def test_sparse(self):
        rng=np.random.default_rng(42)
        for tie in (False,True):
            f=lambda shape:np.ones(shape,dtype='f') if tie else rng.normal(size=shape).astype('f')
            t=lambda n:{k:f((n,16,8)) for k in ('stage2','stage3')}
            x,d=evaluate(dict(scores=dict(equal=f((8,100))),tokens=t(8)),t(100),(np.arange(8),np.zeros(8),np.arange(100)%8,np.ones(100)))
            self.assertEqual(d,0)
            z=summarize(dict.fromkeys(range(4),x),100)
            self.assertEqual(z['sparse'],z['band'])
