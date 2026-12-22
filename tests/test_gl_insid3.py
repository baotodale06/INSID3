"""Regression checks for global/local prototype scoring and filtering."""

import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from models import GLOBAL_LOCAL_WEIGHTS, build_insid3
from models.gl_insid3 import GLINSID3
from models.mp_insid3 import aggregate_clusters, pool_prototype_scores


class SyntheticEncoder(nn.Module):
    def get_intermediate_layers(self, x, n=1, reshape=True):
        return [F.avg_pool2d(x, 4)]


class GLINSID3Tests(unittest.TestCase):
    def test_score_blending(self):
        scores = torch.tensor([[0.2, 0.8, 0.4], [0.6, 0.3, 0.2]])
        torch.testing.assert_close(pool_prototype_scores(scores, 0.0), scores[:, -1])
        torch.testing.assert_close(pool_prototype_scores(scores, 1.0), torch.tensor([0.8, 0.6]))
        torch.testing.assert_close(pool_prototype_scores(scores, 0.25), torch.tensor([0.5, 0.3]))

    def test_region_score_blends_max_of_mean(self):
        query = torch.eye(2)
        global_prototype = F.normalize(query.mean(dim=0, keepdim=True), dim=1)
        prototypes = torch.cat([query, global_prototype])
        args = (query, query, torch.zeros(2, dtype=torch.long),
                torch.ones(2, dtype=torch.bool), prototypes, 0.6)
        self.assertTrue(aggregate_clusters(*args, local_weight=0.5).all())
        self.assertFalse(aggregate_clusters(*args, local_weight=1.0).any())

    def test_small_clusters_and_fallback(self):
        model = GLINSID3(SyntheticEncoder(), image_size=32, svd_components=0,
                         device='cpu', prototype_count=4)
        foreground = torch.eye(3).repeat_interleave(torch.tensor([8, 8, 1]), dim=0)
        prototypes = model._fit_prototypes(foreground)
        self.assertEqual(len(prototypes), 2)
        self.assertTrue((prototypes[:, 2] == 0).all())
        small = torch.eye(3)
        torch.testing.assert_close(model._fit_prototypes(small),
                                   F.normalize(small.mean(dim=0, keepdim=True), dim=1))

    def test_public_experiments_and_empty_mask(self):
        with patch('models._build_encoder', side_effect=lambda _: SyntheticEncoder()):
            for experiment, weight in GLOBAL_LOCAL_WEIGHTS.items():
                model = build_insid3(experiment=experiment, image_size=32,
                                     svd_components=0, device='cpu')
                self.assertIsInstance(model, GLINSID3)
                self.assertEqual(model.local_weight, weight)
                image = torch.rand(3, 32, 32)
                model.set_reference(image, torch.ones(32, 32))
                model.set_target(image)
                self.assertEqual(model.segment().shape, (32, 32))
                self.assertEqual(model.last_diagnostics['local_weight'], weight)
                model.set_reference(image, torch.zeros(32, 32))
                model.set_target(image)
                self.assertFalse(model.segment().any())


if __name__ == '__main__':
    unittest.main()
