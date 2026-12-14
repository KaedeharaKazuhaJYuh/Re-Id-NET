from split_probe import split
import numpy as np
import unittest
class SplitTests(unittest.TestCase):
    def test_random_ties(self):
        rng=np.random.default_rng(29)
        a,b=rng.integers(0,7,size=(2,100,67))
        for k in (1,5,50,67):
            lock,local=split(a,b,k)
            for x,y,z,t in zip(a,b,lock,local):
                old=sorted(range(len(x)),key=lambda j:(-x[j],j))
                new=sorted(range(len(y)),key=lambda j:(-y[j],j))
                self.assertEqual(list(np.argsort(-z)),old[:1]+[j for j in new if j!=old[0]])
                self.assertEqual(list(np.argsort(-t)),[j for j in new if j in old[:k]]+old[k:])
    def test_bad(self):
        a=np.ones((1,51))
        with self.assertRaises(ValueError):split(a,a,52)
        with self.assertRaises(ValueError):split(a,a*np.nan)
