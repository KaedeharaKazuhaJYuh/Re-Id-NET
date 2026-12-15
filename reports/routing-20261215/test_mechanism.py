import unittest
import numpy as np
from transfer_grid import PH,nearest,norm,evaluate,summarize
from market_mechanism import audit,summary,plans
from mechanism_report import verify

class Mechanism(unittest.TestCase):
    def test_parity(self):
        rng=np.random.default_rng(311)
        g=np.arange(190)%10
        ids=(np.arange(10),np.zeros(10),g,np.arange(190)//10)
        edges=nearest(rng.normal(size=(190,32)))
        gt=norm(rng.normal(size=(190,8,10)))
        data={};ref={};counts={}
        for ph in PH:
            a,b=rng.random((2,10,190))
            v=dict(scores=dict(equal=(a+b)/2,backbone=a,fusion=b),tokens=dict(stage3=rng.normal(size=(10,8,10))))
            ref[ph]=evaluate(v,gt,edges,ids)
            data[ph],counts[ph]=audit(v,gt,edges,ids)
            for key,x in data[ph].items():
                if key.endswith('/one') or key=='base':
                    np.testing.assert_allclose(x,ref[ph][key.replace('/one','/pure')][:,[0,1,2,4]])
        z=dict(n=120,gallery=1859,seed=29,step=120,results=summary(data,50),counts=counts)
        for r in counts.values():
            for c in r.values():
                for key in c:c[key]*=12
        self.assertEqual(len(verify(z,summarize(ref,50))),220)
    def test_guard(self):
        x=np.arange(180)
        scores=dict.fromkeys(['backbone','fusion','equal'],-x)
        for k,a,m,order,pool,e in plans(scores,x,dict(fixed=[set()]*180,mutual=[set()]*180)):
            np.testing.assert_array_equal(np.sort(order),x)
            if m=='guard':np.testing.assert_array_equal(order,e)
            if m=='two':np.testing.assert_array_equal(order[:2],pool[::-1][:2])
