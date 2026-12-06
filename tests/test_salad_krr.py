import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn

from scripts.model import FEATURE_DIM, Model
from scripts.preprocess import COLUMNS, load_samples, training_batches, view_count
from scripts.train import DEFAULT_YAW_COUNT, fit_head


class JointTrainingTests(unittest.TestCase):
    def test_saved_head_matches_per_original_weighted_kernel_ridge(self):
        features = torch.zeros(3, FEATURE_DIM)
        features[:, :3] = torch.nn.functional.normalize(
            torch.tensor([[1.0, 0.2, -0.3], [0.3, 0.9, 0.1], [-0.2, 0.4, 0.8]])
        )
        gps = torch.tensor(
            [[39.951, -75.192], [39.951, -75.192], [39.9515, -75.1905]],
            dtype=torch.float64,
        )
        width, ridge = 0.4, 0.05
        state = fit_head(features, gps, [2, 1], kernel_width=width, ridge=ridge)
        model = Model(encoder=nn.Identity())
        model.load_state_dict(state)

        origin = gps.numpy().mean(axis=0)
        scale = (
            np.deg2rad(1.0) * 6_371_000 * np.array([1.0, np.cos(np.deg2rad(origin[0]))])
        )
        targets = np.column_stack(((gps.numpy() - origin) * scale, np.ones(len(gps))))
        gram = (features @ features.T).double().numpy()
        kernel = np.exp((gram - 1) / width)
        np.fill_diagonal(kernel, 1)
        weights = np.array([0.75, 0.75, 1.5])
        expected = np.linalg.solve(kernel + np.diag(ridge / weights), targets)
        np.testing.assert_allclose(
            model.coefficients.numpy(), expected, rtol=1e-11, atol=1e-11
        )
        torch.testing.assert_close(model.reference_features, features)

        query = torch.nn.functional.normalize(features[:1] + features[1:2])
        weights = np.exp(((query @ features.T).double().numpy() - 1) / width)
        fitted = weights @ expected
        prediction = fitted[:, :2] / fitted[:, 2:3] / scale + origin
        np.testing.assert_allclose(
            model.predict_descriptors(query).numpy(), prediction, rtol=0, atol=1e-12
        )

        model.coefficients[:, 2] = -1
        fallback = (weights @ gps.numpy()) / weights.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(
            model.predict_descriptors(query).numpy(), fallback, rtol=0, atol=1e-12
        )


class TrainingDataTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "train.csv"
        self.rows = [
            ("Joanne", "first.png", "photo", 39.9511, -75.1931),
            ("Kaede", "scene.png", "panorama", 39.9522, -75.1922),
            ("Kevine", "last.png", "photo", 39.9533, -75.1913),
        ]
        for i, row in enumerate(self.rows):
            Image.new("RGB", (128, 64), (i * 100, 15, 30)).save(self.root / row[1])

    def write_manifest(self, rows):
        with self.manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(COLUMNS)
            writer.writerows(rows)

    def test_mixed_views_preserve_image_and_gps_order_across_batches(self):
        self.write_manifest(self.rows)
        samples = load_samples(self.manifest)
        self.assertEqual([view_count(sample) for sample in samples], [1, 48, 1])
        with patch("scripts.preprocess.PANORAMA_SIZES", {(128, 64)}):
            batches = list(training_batches(samples, 13))
        self.assertEqual([len(images) for images, _ in batches], [13, 13, 13, 11])
        pixels = torch.cat([images for images, _ in batches])
        self.assertEqual(tuple(pixels.shape), (50, 3, 224, 224))
        self.assertEqual(pixels.dtype, torch.uint8)
        self.assertEqual(pixels[:, 0, 100, 100].tolist(), [0] + [100] * 48 + [200])
        labels = torch.cat([gps for _, gps in batches])
        expected = torch.tensor([row[-2:] for row in self.rows], dtype=torch.float64)
        torch.testing.assert_close(
            labels, expected[[0] + [1] * 48 + [2]], atol=0, rtol=0
        )

    def test_default_panorama_sampling_keeps_equal_total_weight(self):
        self.write_manifest(self.rows)
        samples = load_samples(self.manifest)
        counts = [view_count(sample, DEFAULT_YAW_COUNT) for sample in samples]
        self.assertEqual(counts, [1, 48, 1])
        with patch("scripts.preprocess.PANORAMA_SIZES", {(128, 64)}):
            batches = list(training_batches(samples, 8, DEFAULT_YAW_COUNT))
        gps = torch.cat([labels for _, labels in batches])
        self.assertEqual(len(gps), sum(counts))
        # With orthogonal descriptors each fitted mass is 1 / (1 + ridge / weight).
        state = fit_head(torch.eye(len(gps)), gps, counts)
        mass = state["coefficients"][:, 2]
        weights = mass / (1 - mass)
        totals = torch.stack([w.sum() for w in weights.split(counts)])
        torch.testing.assert_close(totals, totals.mean().expand_as(totals))

    def test_missing_contributor_is_rejected(self):
        self.write_manifest(self.rows[:-1])
        with self.assertRaises(ValueError):
            load_samples(self.manifest)

    def test_duplicate_source_is_rejected(self):
        duplicate = ("Joanne", "./first.png", "photo", 39.9511, -75.1931)
        self.write_manifest([*self.rows, duplicate])
        with self.assertRaises(ValueError):
            load_samples(self.manifest)


if __name__ == "__main__":
    unittest.main()
