import unittest
import promotion as old
from verifier_scan import *
from scan_report import check
class Scan(unittest.TestCase):
    def test_classify(self):
        pos=np.array([False,True,False])
        for second,expected in [([0,2,1],'local_wins'),([0,3,4],'interior'),([0,1,4],'other_block'),([2,2,4],'incumbent_block')]:
            self.assertEqual(classify(np.array([4.,3.,0]),np.array(second),pos),expected)
    def test_all(self):
        rng=np.random.default_rng(29)
        g=np.arange(220)%9
        d=dict(query_ids=np.arange(9),gallery_ids=g)
        qt={}
        for ph in PH:
            a,b=rng.random((2,9,220),dtype=np.float32)
            d[ph]=dict(backbone=a,fusion=b,equal=(a+b)/2)
            qt[ph]=rng.normal(size=(9,8,480)).astype('f')
        gt=rng.normal(size=(220,8,480)).astype('f')
        edges=nearest(rng.normal(size=(220,8)))
        before=old.evaluate(d,edges,gt[:,:,160:].copy(),{k:v[:,:,160:].copy() for k,v in qt.items()})
        after=evaluate(d,edges,gt,qt)
        ref=old.report(dict(a=before,b=before),100)
        z=json.loads(json.dumps(report(dict(a=after,b=after)),allow_nan=False))
        self.assertEqual(len(check(z,ref,18)),864)
