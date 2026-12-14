import unittest,json
import numpy as np
from deep_ablation import graph,suppress,evaluate,scores
class Deep(unittest.TestCase):
 def test_permutation(self):
    rng=np.random.default_rng(47)
    a,b=graph(rng.normal(size=(256,32)))
    for i in range(256):
        self.assertNotIn(i,a[i])
        self.assertEqual(b[i],{j for j in a[i] if i in a[j]})
    for edges in a,b:
        order=rng.permutation(256)
        r,_=suppress(order,edges,edges is b)
        self.assertEqual(sorted(r),list(range(256)))
        np.testing.assert_equal(r[:10],order[:10])
        np.testing.assert_equal(r[200:],order[200:])
 def test_attribution(self):
    e=[set() for _ in range(200)];e[0]={11}
    for blocker,cam,expected in [(2,1,[0,0,1]),(1,0,[0,1,0]),(1,1,[1,0,0])]:
        gi=np.full(200,2);gi[11]=1;gi[0]=blocker
        gc=np.ones(200);gc[0]=cam
        r=evaluate({'global_only':-np.arange(200)[None,:]},(e,e),([1],[0],gi,gc))['global_only_fixed']
        self.assertEqual(r['dropped_positive_by_blocker'],expected)
        self.assertEqual(r['suppression_lost_queries'],int(not expected[0]))
 def test_visibility(self):
    rng=np.random.default_rng(12)
    q,g=rng.normal(size=(3,8,4)),rng.normal(size=(200,8,4))
    a=scores(np.zeros((3,200)),q,g,np.ones((3,8)))
    np.testing.assert_allclose(a['grid'],a['visible'])
    vis=np.ones((3,8));vis[:,0]=0
    x=scores(a['grid'],q,g,vis)
    q[:,0]*=-1
    y=scores(a['grid'],q,g,vis)
    np.testing.assert_equal(x['visible'],y['visible'])
    self.assertFalse(np.allclose(x['grid'],y['grid']))
    arms=evaluate(x,graph(g.reshape(200,-1)),(np.arange(3),np.zeros(3),np.arange(200)%3,np.ones(200)))
    self.assertEqual(len(arms),12)
    json.dumps(arms,allow_nan=False)
 def test_no_leak(self):
    s=-np.arange(200)[None,:];gi=np.zeros(200);gi[[0,50]]=1
    gc=np.ones(200);gc[0]=0
    e=[set() for _ in range(200)]
    a=evaluate({'global_only':s},(e,e),([1],[0],gi,gc))['global_only_none']['mean']
    self.assertEqual(a[0],0)
    self.assertAlmostEqual(a[4],1/50)
if __name__=='__main__':unittest.main()
