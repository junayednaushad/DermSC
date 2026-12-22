from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import v2 as T

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
_INTERP = {"bilinear": InterpolationMode.BILINEAR, "bicubic": InterpolationMode.BICUBIC}


@dataclass(frozen=True)
class ImageSpec:
    """Per-model input contract: square side, normalisation and resize interpolation."""

    size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    interpolation: str = "bilinear"

    @classmethod
    def from_config(cls, cfg: Any) -> "ImageSpec":
        return cls(int(cfg.size), tuple(cfg.mean), tuple(cfg.std), str(cfg.interpolation))


class RandomRot90(T.Transform):
    """Rotate by a random multiple of 90 degrees; no interpolation, no fill."""

    def make_params(self, flat_inputs):
        return {"k": int(torch.randint(0, 4, (1,)))}

    def transform(self, inpt, params):
        return T.functional.rotate(inpt, 90 * params["k"]) if params["k"] else inpt


def build_transform(spec: ImageSpec, train: bool) -> T.Compose:
    """Same geometry for dermoscopic and clinical images.

    Train: random resized crop (mild), flips, 90-degree rotations, small brightness/contrast jitter.
    Eval: shortest-edge resize then center crop. Hue/saturation, grayscale, blur, erasing and
    free-angle rotation are deliberately excluded because colour and fine structure are diagnostic.
    """
    interp = _INTERP[spec.interpolation]
    if train:
        geo = [
            T.RandomResizedCrop(spec.size, scale=(0.7, 1.0), ratio=(0.9, 1.1), interpolation=interp, antialias=True),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            RandomRot90(),
            T.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    else:
        geo = [T.Resize(spec.size, interpolation=interp, antialias=True), T.CenterCrop(spec.size)]
    return T.Compose([*geo, T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(spec.mean, spec.std)])


def denormalize(x: torch.Tensor, spec: ImageSpec) -> np.ndarray:
    """(3, H, W) normalised tensor -> uint8 HWC array for plotting."""
    mean = torch.tensor(spec.mean).view(3, 1, 1)
    std = torch.tensor(spec.std).view(3, 1, 1)
    img = (x.detach().cpu() * std + mean).clamp(0, 1)
    return (img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
