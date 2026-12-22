"""Global and local reference prototypes for one-shot INSID3."""

import torch

from models.mp_insid3 import MPINSID3, spherical_prototypes


class GLINSID3(MPINSID3):
    """Blend the global prototype with sufficiently supported local prototypes."""

    def __init__(self, *args, local_weight: float = 0.5, **kwargs):
        if not 0.0 <= local_weight <= 1.0:
            raise ValueError('local_weight must be between 0 and 1')
        super().__init__(*args, **kwargs)
        self.local_weight = local_weight

    def _fit_prototypes(self, foreground: torch.Tensor) -> torch.Tensor:
        local = super()._fit_prototypes(foreground)
        assignments = (foreground.float() @ local.float().T).argmax(dim=1)
        counts = torch.bincount(assignments, minlength=len(local))
        supported = local[counts >= 4]
        if len(supported) == 0:
            return spherical_prototypes(foreground, 1)
        return supported

    def _scoring_prototypes(self, foreground: torch.Tensor, local: torch.Tensor) -> torch.Tensor:
        global_prototype = spherical_prototypes(foreground, 1)
        return torch.cat([local, global_prototype], dim=0)
