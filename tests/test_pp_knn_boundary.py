"""Regression: K non-self neighbours are defined even when N = K + 1."""
import math
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metric import compute_pprecision_precall
from metric.pp_pr import get_average_of_knn_distance


def reference(real, fake, k, a=1.2):
    """Direct scalar implementation of returned P-precision/P-recall."""
    def score(support, queries):
        radii = [
            sorted(math.dist(point, other) for j, other in enumerate(support) if j != i)[k-1]
            for i, point in enumerate(support)
        ]
        R = a * sum(radii) / len(radii)
        return sum(
            1 - math.prod(min(1., math.dist(q, p) / R) for p in support)
            for q in queries
        ) / len(queries)
    return score(real, fake), score(fake, real)


class TestPPKnnBoundary(unittest.TestCase):
    def test_last_legal_neighbour(self):
        dist = np.array([[0., 2., 9.], [2., 0., 7.], [9., 7., 0.]])
        self.assertAlmostEqual(get_average_of_knn_distance(dist, kth=2), (9+7+9)/3)

    def test_public_api_default_on_five_embeddings(self):
        real = np.array([[0.,1.],[2.,0.],[1.,4.],[6.,1.],[8.,3.]])
        fake = real[::-1] + [0.25, 1.5]
        np.testing.assert_allclose(compute_pprecision_precall(real, fake), reference(real, fake, 4))

    def test_minimum_and_unequal_sample_counts(self):
        real = np.array([[1.], [8.]])
        fake = np.array([[3.], [4.], [12.]])
        np.testing.assert_allclose(compute_pprecision_precall(real, fake, kth=1), reference(real, fake, 1))

    def test_interior_ranks_and_tied_distances(self):
        real = np.array([[0.], [1.], [2.], [3.], [4.]])
        fake = np.array([[1.], [2.], [2.], [5.], [6.]])
        for k in (1,2,3):
            with self.subTest(k=k):
                np.testing.assert_allclose(compute_pprecision_precall(real, fake, kth=k), reference(real, fake, k))


if __name__ == '__main__':
    unittest.main()
