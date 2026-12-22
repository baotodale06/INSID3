"""Multi-prototype INSID3 for training-free one-shot segmentation."""

import torch
import torch.nn.functional as F

from models.insid3 import INSID3
from utils.clustering import agglomerative_clustering, compute_cluster_prototypes
from utils.data import downsample_mask


@torch.no_grad()
def spherical_prototypes(features: torch.Tensor, count: int) -> torch.Tensor:
    """Fit deterministic spherical K-means on foreground patches (N, D).

    Use at most one prototype per four foreground patches on average.
    Drop empty or degenerate centers and fit in FP32.
    """
    if features.shape[0] == 0:
        return features.new_empty((0, features.shape[1]))

    global_proto = F.normalize(features.mean(dim=0, keepdim=True), dim=1)
    count = min(count, max(1, len(features) // 4))
    if count == 1:
        return global_proto

    x = F.normalize(features.float(), dim=1)
    first = (x @ global_proto.float().T).flatten().argmax()
    centers = [x[first]]
    closest = x @ centers[0]
    for _ in range(1, count):
        index = closest.argmin()
        if closest[index] >= 1 - 1e-6:
            break
        centers.append(x[index])
        closest = torch.maximum(closest, x @ centers[-1])

    prototypes = torch.stack(centers)
    previous_labels = None
    for _ in range(20):
        labels = (x @ prototypes.T).argmax(dim=1)
        if previous_labels is not None and torch.equal(labels, previous_labels):
            break
        means = torch.stack([x[labels == k].sum(dim=0) for k in range(len(prototypes))])
        valid = means.norm(dim=1) > 1e-8
        if not valid.any():
            return global_proto
        previous_labels = labels if valid.all() else None
        prototypes = F.normalize(means[valid], dim=1)

    if len(prototypes) == 1:
        return global_proto
    return prototypes.to(features.dtype)


def backward_candidates(query: torch.Tensor, reference: torch.Tensor,
                        ref_mask: torch.Tensor, chunk_size: int = 256) -> torch.Tensor:
    """Match each query patch to the complete reference patch bank (FG and BG)."""
    matches = []
    for chunk in query.split(chunk_size):
        nearest = (chunk @ reference.T).argmax(dim=1)
        matches.append(ref_mask[nearest])
    return torch.cat(matches)


def forward_candidates(patch_scores: torch.Tensor) -> torch.Tensor:
    """Apply the original positive-score gate and strict quantile fallback."""
    mask = patch_scores > 0
    if not mask.any():
        mask = patch_scores > torch.quantile(patch_scores.float(), 0.9)
    return mask


def pool_prototype_scores(scores: torch.Tensor, local_weight: float | None = None) -> torch.Tensor:
    """Pool local similarities, optionally blending a final global prototype column."""
    if local_weight is None:
        return scores.max(dim=-1).values
    local = scores[..., :-1].max(dim=-1).values
    global_score = scores[..., -1]
    return (1.0 - local_weight) * global_score + local_weight * local


def aggregate_clusters(original: torch.Tensor, debiased: torch.Tensor,
                       labels: torch.Tensor, candidates: torch.Tensor,
                       prototypes: torch.Tensor, threshold: float,
                       local_weight: float | None = None) -> torch.Tensor:
    """Select a single seed and merge clusters using max-of-mean cross scores."""
    matched = candidates & (labels >= 0)
    if not matched.any():
        return candidates

    num_clusters = int(labels.max().item()) + 1
    valid = labels >= 0
    sizes = torch.bincount(labels[valid], minlength=num_clusters)
    votes = torch.bincount(labels[matched], minlength=num_clusters)
    area_weights = votes.float() / sizes.clamp_min(1)
    matched_ids = torch.where(votes > 0)[0]

    cluster_protos = compute_cluster_prototypes(debiased, labels, num_clusters)
    seed_scores = pool_prototype_scores(cluster_protos[matched_ids] @ prototypes.T, local_weight)
    seed = matched_ids[seed_scores.argmax()]

    original_protos = compute_cluster_prototypes(original, labels, num_clusters)
    intra = torch.einsum('c,kc->k', original_protos[seed], original_protos)

    # Average scores for each prototype within each cluster before taking the max.
    patch_scores = debiased @ prototypes.T
    cross = patch_scores.new_zeros(num_clusters)
    for cluster in torch.where(sizes > 0)[0]:
        cross[cluster] = pool_prototype_scores(patch_scores[labels == cluster].mean(dim=0), local_weight)

    area_weights[seed] = 1.0
    combined = cross * intra
    combined *= area_weights
    prediction = torch.zeros_like(candidates)
    prediction[valid] = combined[labels[valid]] > threshold
    return prediction


class MPINSID3(INSID3):
    """B1 (K=1) and MP-INSID3 (K=2, 4, 8), sharing the original encoder."""

    def __init__(self, *args, prototype_count: int = 4, **kwargs):
        if prototype_count not in (1, 2, 4, 8):
            raise ValueError('prototype_count must be 1, 2, 4 or 8')
        super().__init__(*args, **kwargs)
        self.prototype_count = prototype_count
        self.local_weight = None
        self.last_diagnostics = {}

    def _fit_prototypes(self, foreground: torch.Tensor) -> torch.Tensor:
        return spherical_prototypes(foreground, self.prototype_count)

    def _scoring_prototypes(self, foreground: torch.Tensor, local: torch.Tensor) -> torch.Tensor:
        return local

    @torch.no_grad()
    def predict_mask(self, ref_images: torch.Tensor, ref_masks: torch.Tensor,
                     tgt_image: torch.Tensor) -> torch.Tensor:
        if len(ref_images) != 1 or len(ref_masks) != 1:
            raise ValueError('MP-INSID3 experiments require exactly one reference image and mask')

        self.last_diagnostics = {}
        images = torch.cat([ref_images, tgt_image], dim=0).unsqueeze(0)
        features = F.normalize(self._extract_features(images), p=2, dim=2)
        debiased = self._debias_features(features)
        _, _, dim, h, w = features.shape

        # A truly empty reference mask has no concept prototype.
        if not ref_masks.any():
            self.last_diagnostics = {'k_eff': 0, 'foreground_patches': 0, 'cluster_sizes': []}
            empty = torch.zeros((h, w), dtype=torch.bool, device=features.device)
            return self._finalize_mask(empty, tgt_image)

        ref_mask = downsample_mask(ref_masks.unsqueeze(1), h, w).flatten()
        reference = debiased[0, 0].reshape(dim, -1).T
        query = debiased[0, 1].reshape(dim, -1).T
        original = features[0, 1].reshape(dim, -1).T
        foreground = reference[ref_mask]
        prototypes = self._fit_prototypes(foreground)
        support_scores = foreground.float() @ prototypes.float().T
        best_scores, assignments = support_scores.max(dim=1)
        self.last_diagnostics = {
            'k_eff': len(prototypes),
            'foreground_patches': len(foreground),
            'cluster_sizes': torch.bincount(assignments, minlength=len(prototypes)).tolist(),
            'heterogeneity': (1 - foreground.float().mean(dim=0).norm()).item(),
            'quantization_error': (1 - best_scores).mean().item(),
        }

        scoring_prototypes = self._scoring_prototypes(foreground, prototypes)
        if self.local_weight is not None:
            self.last_diagnostics['local_weight'] = self.local_weight
            blended_support = pool_prototype_scores(
                foreground.float() @ scoring_prototypes.float().T, self.local_weight,
            )
            self.last_diagnostics['blended_quantization_error'] = (1 - blended_support).mean().item()

        patch_scores = pool_prototype_scores(query @ scoring_prototypes.T, self.local_weight)
        candidates = forward_candidates(patch_scores) & backward_candidates(query, reference, ref_mask)
        if not candidates.any():
            return self._finalize_mask(candidates.reshape(h, w), tgt_image)

        labels = agglomerative_clustering(original, self.tau)
        prediction = aggregate_clusters(
            original, query, labels, candidates, scoring_prototypes, self.merge_threshold,
            self.local_weight,
        )
        return self._finalize_mask(prediction.reshape(h, w), tgt_image)
