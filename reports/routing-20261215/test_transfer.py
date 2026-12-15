from transfer_grid import *
from transfer_report import check
import unittest
class Transfer(unittest.TestCase):
    def test_end(self):
        rng=np.random.default_rng(7)
        g=np.arange(190)%10
        q=np.arange(10)
        ids=(q,np.zeros(10),g,np.arange(190)//10)
        edges=nearest(rng.normal(size=(190,32)))
        gt=norm(rng.normal(size=(190,8,10)))
        data={};ref={}
        for ph in PH:
            a,b=rng.random((2,10,190))
            x=dict(scores=dict(equal=(a+b)/2,backbone=a,fusion=b),tokens=dict(stage3=rng.normal(size=(10,8,10))))
            d=evaluate(x,gt,edges,ids)
            data[ph]=d
            ref[ph]={label:dict(mean=d[key].mean(0)[[0,1,5]]) for key,label in [('base','global_only'),('quarter_full','grid')]}
            for i in range(10):
                order=np.argsort(-x['scores']['equal'][i],kind='stable')
                keep=order[order!=i]
                self.assertEqual(int(d['base'][i,0]),int(g[keep[0]]==i))
                self.assertAlmostEqual(ap(g[keep]==i),d['base'][i,1])
        z=json.loads(json.dumps(summarize(data,100),allow_nan=False))
        self.assertEqual(len(check(z,ref,10)),180)
    def test_stable(self):
        s=dict.fromkeys(('equal','backbone','fusion'),np.ones(200))
        for key,order,pool in select_orders(s,np.ones((8,3)),np.ones((200,8,3)),dict(fixed=[set()]*200,mutual=[set()]*200)):
            self.assertEqual(order.tolist(),list(range(200)))
