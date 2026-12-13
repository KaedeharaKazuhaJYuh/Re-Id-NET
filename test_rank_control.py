import json,unittest
from rank_controller import mine,fit,evaluate
import numpy as np
from rank_eval import inputs
class Controller(unittest.TestCase):
 def test_near(self):
    a=np.array([[200.,2.,3.,2.5,1.,0.,-1.,-2.]])
    ids=([0],[0],[0,0,1,2,3,4,5,6],[0,1,1,1,1,1,1,1])
    x,m,d=mine(a,a,np.ones((1,16)),ids)
    np.testing.assert_allclose(m*a.std(),[[-1,-.5,1,2,3]])
    self.assertFalse(d.any())
 def test_fit(self):
    rng=np.random.default_rng(7)
    a=rng.normal(size=(30,60));b=a+rng.normal(size=a.shape)*.1
    ids=(np.arange(30),np.ones(30),np.arange(60)%30,np.zeros(60))
    w=rng.random((30,16))
    m=fit([mine(a,b,w,ids)])
    self.assertEqual(m['pairs'],150)
    out=evaluate(a,b,w,ids,m)
    json.dumps(out,allow_nan=False)
    self.assertTrue(0<out['learned']['gate']<1)
 def test_identity(self):
    ids=(np.arange(8),np.ones(8),np.arange(8),np.zeros(8))
    a=np.eye(8);w=np.ones((8,16))
    m=fit([mine(a,a,w,ids)])
    self.assertEqual(evaluate(a,a,w,ids,m)['learned']['mean'],[1.,1.,1.])
 def test_tokens(self):
    rng=np.random.default_rng(2)
    q=rng.random((8,16,323));g=rng.random((30,16,323))
    a,b,w=inputs(np.zeros((8,30)),q,g)
    self.assertEqual(w.shape,(8,16))
    g[:,:,320:]=0
    np.testing.assert_equal(b,inputs(np.zeros((8,30)),q,g)[1])
