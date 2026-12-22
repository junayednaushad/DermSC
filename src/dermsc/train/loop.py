from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from dermsc.eval.metrics import classification_metrics
from dermsc.models import Classifier

_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}


def autocast(amp: str, device: torch.device):
    dtype = _DTYPES[amp]
    return torch.autocast(device.type, dtype=dtype, enabled=dtype is not None and device.type == "cuda")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp: str,
    accum_steps: int,
    log_step: Callable[[dict], None],
    limit_batches: int | None = None,
) -> dict[str, float]:
    """One epoch of training; returns mean loss and macro_f1 / balanced_acc / acc of the (augmented) training predictions."""
    model.train()
    total, n, preds, labels = 0.0, 0, [], []
    optimizer.zero_grad(set_to_none=True)
    for i, batch in enumerate(loader):
        if limit_batches is not None and i >= limit_batches:
            break
        x = batch["image"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        with autocast(amp, device):
            out = model(x)
            loss = criterion(out, y)
        scaler.scale(loss / accum_steps).backward()
        preds.append(out.detach().argmax(1).cpu())
        labels.append(y.cpu())
        if (i + 1) % accum_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            log_step({"train/loss": loss.item(), "train/lr": scheduler.get_last_lr()[0]})
        total += loss.item() * len(y)
        n += len(y)
    metrics = classification_metrics(torch.cat(labels).numpy(), torch.cat(preds).numpy())
    return {"loss": total / max(n, 1), **metrics}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp: str,
    limit_batches: int | None = None,
) -> dict[str, float]:
    model.eval()
    logits, labels = [], []
    for i, batch in enumerate(loader):
        if limit_batches is not None and i >= limit_batches:
            break
        with autocast(amp, device):
            out = model(batch["image"].to(device, non_blocking=True))
        logits.append(out.float().cpu())
        labels.append(batch["label"])
    logits, labels = torch.cat(logits), torch.cat(labels)
    metrics = classification_metrics(labels.numpy(), logits.argmax(1).numpy())
    metrics["loss"] = criterion(logits, labels).item()
    metrics["loss_unweighted"] = nn.functional.cross_entropy(logits, labels).item()
    return metrics


def save_checkpoint(path: Path, model: nn.Module, epoch: int, metrics: dict, classes: tuple, cfg_yaml: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "epoch": epoch, "metrics": metrics, "classes": classes, "cfg": cfg_yaml}, path)


@torch.no_grad()
def extract_features(
    model: Classifier,
    loader: DataLoader,
    device: torch.device,
    amp: str,
    limit_batches: int | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Backbone embeddings and the per-sample metadata (every non-image batch key) in loader order."""
    model.eval()
    feats, meta = [], []
    for i, batch in enumerate(loader):
        if limit_batches is not None and i >= limit_batches:
            break
        with autocast(amp, device):
            f = model.features(batch["image"].to(device, non_blocking=True))
        feats.append(f.float().cpu().numpy())
        meta.append(pd.DataFrame({k: (v.tolist() if torch.is_tensor(v) else list(v)) for k, v in batch.items() if k != "image"}))
    return np.concatenate(feats), pd.concat(meta, ignore_index=True)
