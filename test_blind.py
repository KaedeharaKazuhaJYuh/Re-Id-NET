import numpy as np,unittest,json
from blind_match import aggregate,paired
from blind_match import blind_scores
class Blind(unittest.TestCase):
 def test_trim(self):
    a=np.arange(24).reshape(1,8,3)
    grid,trim=aggregate(a)
    np.testing.assert_equal(trim,a[:,2:].mean(1))
    np.testing.assert_equal(grid,a.mean(1))
    np.testing.assert_equal(trim,aggregate(a[:,::-1])[1])
 def test_blind(self):
    rng=np.random.default_rng(1)
    q=rng.normal(size=(5,8,320));g=rng.normal(size=(200,8,320))
    x,y=blind_scores(np.zeros((5,200)),q,g)
    self.assertTrue(np.all(y>=x-1e-6))
    z=paired(dict(grid=x,trim=y),(np.arange(5),np.zeros(5),np.arange(200)%5,np.ones(200)))
    self.assertEqual(z['grid']['diff'],[0.,0.,0.])
    json.dumps(z,allow_nan=False)
 def test_metrics(self):
    a=-np.arange(200)[None,:]
    gi=np.zeros(200);gi[[0,50]]=1
    gc=np.ones(200);gc[0]=0
    z=paired({'grid':a},([1],[0],gi,gc))
    self.assertEqual(z['grid']['mean'],[0.,.02,0.])
