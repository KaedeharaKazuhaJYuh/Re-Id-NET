import unittest
import torch
from data import evaluate_reid


class RetrievalRegression(unittest.TestCase):
    def test_ties_junk_and_invalid_queries(self):
        result = evaluate_reid(torch.ones(3, 2), [1, -1, 7], [0]*3,
                               torch.ones(6, 2), [-1, 1, 2, 1, 3, 1], [1, 0, 0, 1, 1, 2])
        self.assertEqual(result, {"valid_queries": 1, "rank1": 0., "mAP": .5})

    def test_bad_metadata(self):
        for value in (float("nan"), float("inf"), 1.5):
            with self.assertRaisesRegex(ValueError, "labels"):
                evaluate_reid([[1]], [1], [value], [[1]], [1], [0])

    def test_no_valid_match(self):
        with self.assertRaisesRegex(ValueError, "No query"):
            evaluate_reid([[1]], [1], [1], [[1]], [1], [1])

    def test_scalar_oracle_across_chunks(self):
        gen = torch.Generator().manual_seed(29)
        # One-hot features give exact ties and deterministic cosine scores.
        q, g = [torch.randint(4, (size,), generator=gen).tolist() for size in (259, 93)]
        qp, qc, gp, gc = [torch.randint(-1, high, (size,), generator=gen).tolist()
                          for size, high in [(259, 17), (259, 4), (93, 14), (93, 4)]]
        ap, top = [], []
        for i, pid in enumerate(qp):
            if pid == -1:
                continue
            order = sorted(range(len(g)), key=lambda j: g[j] != q[i])
            valid = [j for j in order if gp[j] != -1 and (gp[j], gc[j]) != (pid, qc[i])]
            ranks = [r for r, j in enumerate(valid, 1) if gp[j] == pid]
            if ranks:
                ap.append(sum(k/r for k, r in enumerate(ranks, 1))/len(ranks))
                top.append(ranks[0] == 1)
        result = evaluate_reid(torch.eye(4)[q], qp, qc, torch.eye(4)[g], gp, gc)
        self.assertEqual(result["valid_queries"], len(ap))
        self.assertEqual(result["rank1"], sum(top)/len(top))
        self.assertAlmostEqual(result["mAP"], sum(ap)/len(ap), places=12)
