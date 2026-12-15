import unittest
from budget_audit import envelope,holm,run,Path

class Budget(unittest.TestCase):
    def test_mix(self):
        p={0:(0,.3),5:(4,.2),20:(10,.7)}
        self.assertAlmostEqual(envelope(p,5)[0],.5)
        self.assertEqual(envelope(p,10)[0],.7)
        self.assertEqual(envelope(p,0)[0],.3)
    def test_holm(self):
        self.assertEqual(holm(dict(a=.01,b=.011,c=.9)),dict(a=.03,b=.03,c=.9))
    def test_archive(self):
        rows=run(Path(__file__).resolve().parent)
        self.assertEqual(len(rows),20)
        self.assertEqual(sum(bool(row[7]) for row in rows),4)
