import unittest,torch,numpy as np
from visibility_eval import pack,compare
from visibility_head import placebo
from visibility_head import head
def mask(n):
    x=torch.ones(n,1,256,128);x[:,:,25:153,20:116]=0;return x
from types import SimpleNamespace
def vertical(h,w,seq):
    v=torch.ones(len(seq),1,h,w)
    for j in seq:
        l=(0,40,80)[j%3];v[j,:,:,l:l+48]=0
    return v
class Soft(unittest.TestCase):
    def test_control(self):
        for ph,m in [('rect',mask(120)),('vertical',vertical(256,128,range(120)))]:
            x=torch.nn.functional.adaptive_avg_pool2d(m,(4,4))
            y=placebo(x,ph)
            self.assertTrue(torch.equal(x.sum((2,3)),y.sum((2,3))))
            self.assertTrue((x!=y).flatten(1).any(1).all())
        self.assertRaises(ValueError,placebo,x[:,:,:,:2],'vertical')
    @torch.inference_mode()
    def test_pipeline(self):
        x=torch.randn(3,3,256,128,device='cpu')
        f=torch.randn(3,320,16,8,device='cpu')
        nets=[head().eval() for _ in range(3)]
        z=pack(f,x,nets);self.assertEqual(z.shape,(3,16,323))
        self.assertTrue(torch.equal(z[:,:,320:],pack(-f,x,nets)[:,:,320:]))
        g=np.tile(z.cpu().numpy(),(20,1,1))
        dense=SimpleNamespace(vertical_mask=vertical)
        out=compare(dense,None,g,{'vertical':(np.zeros((3,60)),z.cpu().numpy())},(np.arange(3),np.zeros(3),np.arange(60)%3,np.ones(60)))
        self.assertEqual(len(out['vertical']),8)
        self.assertGreater(out['vertical']['shift']['mae'],0)
