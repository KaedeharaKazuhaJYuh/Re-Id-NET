import unittest
from prcc_sweep import *
class Audit(unittest.TestCase):
    def setUp(self):
        self.d=dict(gallery_ids=np.arange(120)%2,query_ids=np.arange(2))
        for ph in PH:
            a=np.zeros((2,120));a[0,0]=1;a[1,1]=1
            if ph=='rect':a[0,1:21:2]=2
            self.d[ph]=dict.fromkeys(('equal','backbone','fusion'),a)
    def test_profile(self):
        v=profile(self.d)['rect']
        self.assertEqual([x['D'] for x in v],[1,1,0,0,0])
        self.assertEqual(v[0]['duplicate_negative_slots_on_D'],4)
        self.assertEqual(v[2]['recovered_from_D5'],1)
    def test_draws(self):
        v=matched(dict.fromkeys(('A\u2192B','B\u2192A'),self.d),4)
        self.assertEqual(v['gallery'],120)
        self.assertEqual(v['phases']['rect']['ab_pct'],50)
        self.assertEqual(v['phases']['rect']['gap_pp'],0)
    def test_bad(self):
        self.d['rect']['equal'][0,0]=np.nan
        with self.assertRaises(ValueError):profile(self.d)
