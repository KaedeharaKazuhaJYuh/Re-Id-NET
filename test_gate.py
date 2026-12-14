import numpy as np,unittest,json
from gate_probe import routing,diagnose
class Gate(unittest.TestCase):
    def test_ends(self):
        a=np.array([[1.,0.],[0.,1.]],dtype=np.float32)
        b=a[:,::-1]
        out,g=routing(a,b,np.array([[.4,.4],[0.,1.]],dtype=np.float32))
        np.testing.assert_equal(g,[0.,1.])
        np.testing.assert_equal(out['gated'],[a[0],b[1]])
        np.testing.assert_equal(out['protect'].argmax(1),a.argmax(1))
    def test_error(self):
        a=np.array([[1.,0.],[1.,0.]])
        b=a[:,::-1]
        d=diagnose(a,b,np.array([[.3,.3],[0.,1.]]),([0,1],[0,0],[0,1],[1,1]),a)
        self.assertEqual(d['ensemble']['losses'],1)
        self.assertEqual(d['gated']['repaired'],1)
        self.assertEqual(d['gated']['retained_gains'],1)
        self.assertEqual(d['protect']['retained_gains'],0)
        json.dumps(d,allow_nan=False)
    def test_invalid(self):
        a=np.ones((1,3))
        self.assertRaises(ValueError,routing,a,a,a*2)
