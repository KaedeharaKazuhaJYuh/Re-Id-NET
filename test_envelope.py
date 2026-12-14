import unittest
from fractions import Fraction as F
from itertools import combinations
import numpy as np
from rank_envelope import audit,reachable

def brute(a,b,pos):
    points={F(0),F(1)}
    for i,j in combinations(range(len(a)),2):
        x,y=a[i]-a[j],b[i]-b[j]
        if x!=y and 0<=F(x,x-y)<=1:points.add(F(x,x-y))
    pts=sorted(points)
    for t in pts+[(x+y)/2 for x,y in zip(pts,pts[1:])]:
        if pos[max(range(len(a)),key=lambda i:a[i]*(1-t)+b[i]*t)]:return True
    return False

class Check(unittest.TestCase):
    def test_interior(self):
        z=audit(np.array([[4,0,3]]),np.array([[0,4,3]]),([1],[0],[2,3,1],[1]*3))
        self.assertEqual((z['both_wrong'],z['interior_only']),(1,1))
    def test_ties(self):
        for p,ans in [(0,True),(2,False)]:
            a,b=[4,0],[0,4]
            a.insert(p,2);b.insert(p,2)
            self.assertEqual(reachable(np.array(a),np.array(b),np.arange(3)==p),ans)
    def test_filter(self):
        z=audit(np.array([[10,11,3,1]]),np.array([[9,12,1,3]]),([1],[0],[1,-1,1,2],[0,1,1,1]))
        self.assertEqual((z['raw_change'],z['losses']),(0,1))
    def test_swaps(self):
        z=audit(np.array([[2,1]]),np.array([[1,2]]),([1],[1],[1,1],[2,3]))
        self.assertEqual((z['same_identity'],z['oracle_extra']),(1,0))
    def test_reference(self):
        rng=np.random.default_rng(20261214)
        for _ in range(2000):
            a,b=rng.integers(-4,5,(2,6)).tolist()
            p=rng.integers(0,2,6).astype(bool)
            self.assertEqual(reachable(np.array(a),np.array(b),p),brute(a,b,p))
