"""Regression checks for prototype fitting, matching and baseline parity."""

import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from models import build_insid3
from models.insid3 import INSID3
from models.mp_insid3 import (
    MPINSID3,
    aggregate_clusters,
    backward_candidates,
    forward_candidates,
    spherical_prototypes,
)


class SyntheticEncoder(nn.Module):
    def get_intermediate_layers(self, x, n=1, reshape=True):
        return [F.avg_pool2d(x, 4)]


class MPINSID3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def test_spherical_prototypes(self):
        features = torch.eye(2).repeat_interleave(8, dim=0)
        expected = F.normalize(features.mean(dim=0, keepdim=True), dim=1)
        torch.testing.assert_close(spherical_prototypes(features, 1), expected)

        prototypes = spherical_prototypes(features, 2)
        torch.testing.assert_close(
            (features @ prototypes.T).max(dim=1).values,
            torch.ones(len(features)),
        )
        diverse = torch.eye(8).repeat_interleave(4, dim=0)
        self.assertEqual(len(spherical_prototypes(diverse, 8)), 8)
        self.assertEqual(len(spherical_prototypes(diverse[:16], 8)), 4)
        self.assertEqual(len(spherical_prototypes(features[:1], 8)), 1)
        self.assertEqual(len(spherical_prototypes(torch.ones(16, 2), 8)), 1)
        self.assertEqual(len(spherical_prototypes(features[:0], 8)), 0)
        self.assertTrue(torch.isfinite(spherical_prototypes(torch.zeros(16, 2), 8)).all())

    def test_backward_uses_background(self):
        reference = torch.eye(2)
        mask = torch.tensor([True, False])
        actual = backward_candidates(reference, reference, mask, chunk_size=1)
        torch.testing.assert_close(actual, mask)

    def test_forward_fallback(self):
        scores = torch.tensor([-2.0, -1.0, -0.5])
        torch.testing.assert_close(
            forward_candidates(scores), torch.tensor([False, False, True]),
        )
        self.assertFalse(forward_candidates(torch.zeros(10)).any())

    def test_region_score_is_max_of_mean(self):
        # Two orthogonal patches in one region score 0.5, whereas
        # selecting the best prototype independently per patch gives 1.0.
        query = torch.eye(2)
        prediction = aggregate_clusters(
            query, query, torch.zeros(2, dtype=torch.long),
            torch.ones(2, dtype=torch.bool), torch.eye(2), 0.75,
        )
        self.assertFalse(prediction.any())

    def test_public_api_experiment_selection(self):
        kwargs = dict(image_size=32, svd_components=0, device="cpu")
        with patch("models._build_encoder", side_effect=lambda _: SyntheticEncoder()):
            self.assertIs(type(build_insid3(**kwargs)), INSID3)
            for experiment, count in (("B1", 1), ("M2", 2), ("M4", 4), ("M8", 8)):
                model = build_insid3(experiment=experiment, **kwargs)
                self.assertIsInstance(model, MPINSID3)
                self.assertEqual(model.prototype_count, count)
                image = torch.rand(3, 32, 32)
                model.set_reference(image, torch.ones(32, 32))
                model.set_target(image)
                self.assertEqual(model.segment().shape, (32, 32))

    def test_prediction_parity_and_mp_variants(self):
        kwargs = dict(image_size=32, svd_components=0,
                      resize_to_orig_size=False, device="cpu")
        official = INSID3(SyntheticEncoder(), **kwargs)
        baseline = MPINSID3(SyntheticEncoder(), prototype_count=1, **kwargs)
        variants = [
            MPINSID3(SyntheticEncoder(), prototype_count=k, **kwargs)
            for k in (2, 4, 8)
        ]
        generator = torch.Generator().manual_seed(42)
        for episode in range(30):
            reference = torch.randn(1, 3, 32, 32, generator=generator)
            query = torch.randn(1, 3, 32, 32, generator=generator)
            mask = torch.rand(1, 32, 32, generator=generator) > 0.5
            with self.subTest(episode=episode):
                expected = official.predict_mask(reference, mask, query)
                actual = baseline.predict_mask(reference, mask, query)
                torch.testing.assert_close(actual, expected)
                for model in variants:
                    prediction = model.predict_mask(reference, mask, query)
                    self.assertEqual(prediction.shape, (32, 32))
                    self.assertEqual(prediction.dtype, torch.bool)
                    diagnostics = model.last_diagnostics
                    self.assertGreaterEqual(diagnostics["k_eff"], 1)
                    self.assertLessEqual(diagnostics["k_eff"], model.prototype_count)
                    self.assertEqual(sum(diagnostics["cluster_sizes"]),
                                     diagnostics["foreground_patches"])

        empty = variants[0].predict_mask(reference, torch.zeros_like(mask), query)
        self.assertFalse(empty.any())
        self.assertEqual(variants[0].last_diagnostics["k_eff"], 0)


if __name__ == "__main__":
    unittest.main()
