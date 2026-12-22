from pathlib import Path
from typing import Any

import torch
from torch import nn


class Backbone(nn.Module):
    """HuggingFace image encoder returning one pooled feature vector per image."""

    def __init__(self, hf_id: str, source: str, pooling: str, feature_dim: int):
        super().__init__()
        assert pooling in ("cls", "pooler", "visual"), pooling
        if source == "open_clip":
            import open_clip

            visual = open_clip.create_model(f"hf-hub:{hf_id}").visual
            visual.proj = None  # keep the pre-projection pooled token, not the CLIP contrastive space
            model = visual
        elif source == "transformers":
            from transformers import AutoModel, logging

            logging.set_verbosity_error()

            kwargs = {"add_pooling_layer": False} if pooling == "cls" else {}
            try:
                model = AutoModel.from_pretrained(hf_id, **kwargs)
            except TypeError:
                model = AutoModel.from_pretrained(hf_id)
            model = getattr(model, "vision_model", model)
        else:
            raise NotImplementedError(f"{hf_id}: source={source!r} is not supported")
        self.model = model
        self.pooling = pooling
        self.feature_dim = feature_dim

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if self.pooling == "visual":  # open_clip's visual tower pools internally
            return self.model(pixel_values)
        out = self.model(pixel_values=pixel_values)
        if self.pooling == "cls":
            return out.last_hidden_state[:, 0]
        return out.pooler_output.flatten(1)


class Classifier(nn.Module):
    def __init__(self, backbone: Backbone, num_classes: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.feature_dim, num_classes)

    def features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.backbone(pixel_values)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(pixel_values))


def build_model(model_cfg: Any, num_classes: int) -> Classifier:
    backbone = Backbone(model_cfg.hf_id, model_cfg.source, model_cfg.pooling, int(model_cfg.feature_dim))
    return Classifier(backbone, num_classes)


def load_checkpoint(path: Path, model_cfg: Any, device: torch.device) -> tuple[Classifier, dict]:
    """Rebuild the classifier saved by `scripts/finetune.py` and load its weights; returns (model, checkpoint dict)."""
    from omegaconf import OmegaConf

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    saved = OmegaConf.create(ckpt["cfg"]).model
    assert saved.hf_id == model_cfg.hf_id, f"checkpoint was trained with {saved.hf_id}, config says {model_cfg.hf_id}"
    model = build_model(model_cfg, len(ckpt["classes"]))
    model.load_state_dict(ckpt["model"], strict=True)
    return model.to(device).eval(), ckpt
