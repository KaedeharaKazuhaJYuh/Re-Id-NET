import unittest
import numpy as np
from market_route import collect,compare,PH
from market_mechanism import audit,summary
from route_report import verify
from routing_grid import grid

class TestRoute(unittest.TestCase):
    def test_replay(self):
        rng=np.random.default_rng(14)
        g=np.arange(240)%120
        ids=(np.arange(120),np.zeros(120),g,np.arange(240)//120)
        gt=rng.normal(size=(240,8,4))
        ref={};rows=[]
        for ph in PH:
            a,b=rng.random((2,120,240))
            b[:40]=a[:40]
            v=dict(scores=dict(equal=(a+b)/2,backbone=a,fusion=b),tokens=dict(stage3=rng.normal(size=(120,8,4))))
            ref[ph],_=audit(v,gt,dict(fixed=[set()]*240,mutual=[set()]*240),ids)
            rows.append(collect(v,gt,ids))
        x,f=map(np.stack,zip(*rows))
        result=compare(x,f,100)
        r=summary(ref,100)
        verify(dict(n=120,gallery=1859,seed=29,step=120,results=result),r)
        self.assertEqual(len(list(grid(r))),160)
        self.assertTrue(result['guard']['pooled']['mean'][2]<result['adaptive']['pooled']['mean'][2])
    def test_constant(self):
        x=np.ones((4,20,3,3))
        for r in compare(x,np.zeros((4,20),bool),100).values():
            self.assertEqual(r['pooled']['upper_tail'],[1,1])
