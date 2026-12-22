"""Model construction utilities for INSID3."""

import torch

from models.insid3 import INSID3
from models.mp_insid3 import MPINSID3
from models.gl_insid3 import GLINSID3

EXPERIMENT_PROTOTYPES = {"B1": 1, "M2": 2, "M4": 4, "M8": 8}
GLOBAL_LOCAL_WEIGHTS = {"G4-025": 0.25, "G4-050": 0.5, "G4-075": 0.75, "G4-100": 1.0}
EXPERIMENTS = ("B0", *EXPERIMENT_PROTOTYPES, *GLOBAL_LOCAL_WEIGHTS)

_HUB_NAMES = {
    "small": "dinov3_vits16",
    "base": "dinov3_vitb16",
    "large": "dinov3_vitl16",
}

_WEIGHTS = {
    "small": "pretrain/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
    "base": "pretrain/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
    "large": "pretrain/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
}


def _build_encoder(model_size: str = "large"):
    return torch.hub.load(
        "facebookresearch/dinov3",
        _HUB_NAMES[model_size],
        weights=_WEIGHTS[model_size],
    )


def build_insid3(
    *,
    model_size: str = "large",
    image_size: int = 1024,
    svd_components: int = 500,
    tau: float = 0.6,
    merge_threshold: float = 0.2,
    mask_refiner: str = "bilinear",
    crf_size: int = 640,
    resize_to_orig_size: bool = True,
    device: str = "cuda",
    experiment: str = "B0",
    encoder: torch.nn.Module | None = None,
):
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {experiment}")
    if encoder is None:
        encoder = _build_encoder(model_size)
    if experiment in GLOBAL_LOCAL_WEIGHTS:
        model_class = GLINSID3
        prototype_args = {"prototype_count": 4, "local_weight": GLOBAL_LOCAL_WEIGHTS[experiment]}
    elif experiment in EXPERIMENT_PROTOTYPES:
        model_class = MPINSID3
        prototype_args = {"prototype_count": EXPERIMENT_PROTOTYPES[experiment]}
    else:
        model_class = INSID3
        prototype_args = {}
    model = model_class(
        encoder=encoder,
        image_size=image_size,
        svd_components=svd_components,
        tau=tau,
        merge_threshold=merge_threshold,
        mask_refiner=mask_refiner,
        crf_size=crf_size,
        resize_to_orig_size=resize_to_orig_size,
        device=device,
        **prototype_args,
    )
    for param in model.parameters():
        param.requires_grad = False
    return model


def build_insid3_from_args(args):
    experiment = getattr(args, "experiment", "B0")
    if experiment != "B0" and getattr(args, "shots", 1) != 1:
        raise ValueError("Prototype experiments require --shots 1")
    return build_insid3(
        model_size=args.model_size,
        image_size=args.image_size,
        svd_components=int(args.svd_comps),
        tau=args.tau,
        merge_threshold=args.merge_thresh,
        mask_refiner='crf' if getattr(args, 'crf_mask_refinement', False) else 'bilinear',
        crf_size=args.crf_size,
        resize_to_orig_size=False,
        device=args.device,
        experiment=experiment,
    )
