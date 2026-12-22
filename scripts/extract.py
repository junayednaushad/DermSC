import json
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from dermsc.data import EMBED_SETS, ImageSpec, build_dataset
from dermsc.models import build_model, load_checkpoint
from dermsc.train import extract_features, make_loader, seed_everything


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    seed_everything(cfg.seed, cfg.train.deterministic)
    tag = cfg.tag or "default"
    rel = Path(cfg.shift.name) / cfg.model.name / f"seed{cfg.seed}" / tag
    ckpt_path = Path(cfg.ckpt) if cfg.ckpt else Path(cfg.ckpt_root) / rel / "best.pt"
    out_dir = Path(cfg.embed_root) / rel
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    e = cfg.extract

    spec = ImageSpec.from_config(cfg.model.image)
    train_ds = build_dataset(cfg, spec, *EMBED_SETS["train"], train=False)
    if cfg.frozen:  # pretrained backbone, no finetuning; only its embeddings are used
        classes = train_ds.classes
        model = build_model(cfg.model, len(classes)).to(device).eval()
        ckpt = {"epoch": None, "metrics": None}
        print(f"frozen {cfg.model.hf_id} (no checkpoint) device={device} out={out_dir}")
    else:
        model, ckpt = load_checkpoint(ckpt_path, cfg.model, device)
        classes = tuple(ckpt["classes"])
        print(f"ckpt={ckpt_path} epoch={ckpt['epoch']} device={device} out={out_dir}")

    info = {"ckpt": None if cfg.frozen else str(ckpt_path), "frozen": bool(cfg.frozen),
            "epoch": ckpt["epoch"], "val_metrics": ckpt["metrics"], "classes": classes,
            "holdout_classes": tuple(getattr(train_ds, "holdout_classes", ())), "sets": {}}  # labels the model never sees
    for name, (split, view) in EMBED_SETS.items():
        ds = build_dataset(cfg, spec, split, view, train=False)
        if len(ds) == 0:  # e.g. a Derm12345 baseline with nothing held out
            print(f"{name:10s} split={split} view={view} empty, skipped")
            continue
        loader = make_loader(ds, e.batch_size, False, e.num_workers, cfg.seed)
        feats, meta = extract_features(model, loader, device, e.amp, e.limit_batches)
        meta.insert(0, "set", name)
        np.save(out_dir / f"{name}.npy", feats)
        meta.to_csv(out_dir / f"{name}.csv", index=False)
        info["sets"][name] = {"split": split, "view": view, "n": len(meta), "dim": int(feats.shape[1])}
        print(f"{name:10s} split={split} view={view} n={len(meta)} dim={feats.shape[1]}")
    (out_dir / "meta.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
