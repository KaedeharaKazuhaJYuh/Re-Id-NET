import unittest
from promotion import *
class TestPromotion(unittest.TestCase):
    def test_tail(self):
        x=np.array([5,3,1,0,4,2])
        for w in x:
            y=promote(x,w)
            self.assertEqual(y[0],w)
            self.assertEqual(y[1:].tolist(),x[x!=w].tolist())
    def test_ties(self):
        self.assertEqual(verify(np.ones(6),np.ones((8,3)),np.ones((6,8,3)),np.array([4,1,2])),(1,1))
    def test_paired(self):
        rng=np.random.default_rng(29)
        g=np.arange(250)%10
        d=dict(query_ids=np.arange(10),gallery_ids=g)
        qt={}
        for ph in PH:
            a,b=rng.random((2,10,250))
            a[0]=b[0]
            d[ph]=dict(backbone=a,fusion=b,equal=(a+b)/2)
            qt[ph]=rng.random((10,8,10))
        r=evaluate(d,nearest(rng.random((250,30))),rng.random((250,8,10)),qt)
        z=report({'A':r,'B':r},100)
        json.dumps(z,allow_nan=False)
        for ph in PH:
            self.assertEqual(len(z[ph]),48)
            for k,x in z[ph].items():
                self.assertEqual(x['net'],x['wins']-x['losses'])
                self.assertLessEqual(x['extra_correct'],x['wins'])
                if k.startswith('adaptive'):
                    self.assertTrue(np.array_equal(r[ph][k][0],r[ph][k.replace('adaptive','5')][0]))
                    self.assertLess(x['deep'],20)
    def test_pool_indices(self):
        e=np.array([6,4,7,5,0,3,1,2])
        a=np.arange(8);b=a[::-1]
        u=choose(a,b,e,2,{})['union']
        self.assertEqual(u.tolist(),[6,7,0,1])
    def test_parity(self):
        from variable_k import audit
        rng=np.random.default_rng(4)
        d=dict(query_ids=np.arange(7),gallery_ids=np.arange(350)%7)
        for ph in PH:
            a,b=rng.random((2,7,350))
            d[ph]=dict(backbone=a,fusion=b,equal=(a+b)/2)
        edges=nearest(rng.random((350,20)))
        old=audit(d,edges,DEPTH)
        r=evaluate(d,edges,rng.random((350,8,10)),dict.fromkeys(PH,rng.random((7,8,10))))
        for ph in PH:
            for x in old[ph]['rows']:
                for arm in ARMS:
                    y=r[ph][str(x['k'])+'/'+arm+'/grid']
                    self.assertEqual(y[:,0].sum(),x['slots'])
                    self.assertEqual(y[:,2].sum(),x['pool_hits'] if arm=='union' else x['arms'][arm]['hits'])
