import unittest

import numpy as np
import torch

from scripts.evaluate_triplet import compare, haversine_m
from scripts.finetune import metric_loss, mine


class TripletTests(unittest.TestCase):
    def test_contrastive_margins_are_independent(self):
        a = torch.tensor([[1.0, 0.0]]).repeat(4, 1)
        other = torch.tensor([0.0, 1.0])
        p = torch.stack([a[0], other, a[0], other])
        n = torch.stack([other, other, a[0], a[0]])
        torch.testing.assert_close(
            metric_loss(a, p, n, "contrastive"), torch.tensor([0., 0.55, 0.75, 1.30])
        )
        torch.testing.assert_close(
            metric_loss(a, p, n, "triplet"), torch.tensor([0., 0.1, 0.1, 1.1])
        )

    def test_mining_excludes_same_original_and_ambiguous_distance(self):
        # View 1 is identical but belongs to the same panorama as view 0.
        # View 3 is in the ignored zone, and view 5 is the harder negative.
        angles = torch.tensor([0.0, 0.0, 0.6, 0.1, 1.2, 0.4])
        features = torch.stack([angles.cos(), angles.sin()], dim=1)
        gps = torch.zeros(6, 2, dtype=torch.float64)
        gps[:, 0] = torch.tensor([0, 0, 10, 25, 50, 60]) / 111195
        result = mine(features, gps, [2, 1, 1, 1, 1])
        self.assertEqual(result[result[:, 0] == 0].tolist(), [[0, 2, 5]])

    def test_mining_rejects_unrelated_nearby_view(self):
        features = torch.eye(3)
        gps = torch.tensor([[0, 0], [0, 0], [0.001, 0]], dtype=torch.float64)
        self.assertEqual(mine(features, gps, [1, 1, 1]).shape, (0, 3))

    def test_paired_distances_and_counts(self):
        gps = np.array([[0, 0], [0, 0], [0, 0]])
        pred = np.array([[0, 0], [0, 0.001], [0, 0.0001]])
        errors = haversine_m(pred, gps)
        np.testing.assert_allclose(errors, [0, 111.195, 11.1195], atol=0.001)
        result = compare(errors, errors[::-1])
        self.assertEqual(result["improved"], 1)
        self.assertEqual(result["unchanged"], 1)
        self.assertEqual(result["worsened"], 1)
        self.assertEqual(result["frozen"]["over_100m"], 1)
