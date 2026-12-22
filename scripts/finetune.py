from pathlib import Path

import hydra
import numpy as np
import torch
import wandb
from omegaconf import DictConfig, OmegaConf
from torch import nn

from dermsc.data import ImageSpec, build_datasets
from dermsc.models import build_model
from dermsc.train import effective_number_weights, evaluate, make_loader, param_groups, save_checkpoint, seed_everything, train_one_epoch


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    seed_everything(cfg.seed, cfg.train.deterministic)
    tag = cfg.tag or "default"
    run_name = f"{cfg.shift.name}_{cfg.model.name}_{cfg.seed}" + (f"_{cfg.tag}" if cfg.tag else "")
    ckpt_dir = Path(cfg.ckpt_root) / cfg.shift.name / cfg.model.name / f"seed{cfg.seed}" / tag
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t = cfg.train

    spec = ImageSpec.from_config(cfg.model.image)
    train_ds, val_ds = build_datasets(cfg, spec)
    train_loader = make_loader(train_ds, t.batch_size, True, t.num_workers, cfg.seed)
    val_loader = make_loader(val_ds, t.batch_size, False, t.num_workers, cfg.seed)
    classes = train_ds.classes
    counts = np.bincount(train_ds.labels().numpy(), minlength=len(classes))
    weights = effective_number_weights(counts, t.loss.beta)
    print(f"run={run_name} device={device} train={len(train_ds)} val={len(val_ds)} classes={len(classes)}")
    print("class counts:", dict(zip(classes, counts.tolist())))
    print("class weights:", dict(zip(classes, weights.numpy().round(3).tolist())))

    model = build_model(cfg.model, len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    val_criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(param_groups(model, t.weight_decay), lr=t.lr)
    steps_per_epoch = (t.limit_batches or len(train_loader)) // t.accum_steps
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=t.lr, total_steps=t.epochs * steps_per_epoch,
        pct_start=t.onecycle.pct_start, div_factor=t.onecycle.div_factor, final_div_factor=t.onecycle.final_div_factor,
    )
    scaler = torch.amp.GradScaler(device.type, enabled=(t.amp == "fp16" and device.type == "cuda"))

    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    run = wandb.init(
        project=cfg.wandb.project, entity=cfg.wandb.entity, mode=cfg.wandb.mode, group=cfg.wandb.group,
        name=run_name, tags=[cfg.shift.name, cfg.model.name], config=cfg_dict,
    )
    wandb.define_metric("step")
    wandb.define_metric("epoch")
    wandb.define_metric("train/*", step_metric="step")
    wandb.define_metric("val/*", step_metric="epoch")
    step = 0

    def log_step(d: dict) -> None:
        nonlocal step
        step += 1
        wandb.log({**d, "step": step})

    best_f1, best_epoch = -1.0, -1
    cfg_yaml = OmegaConf.to_yaml(cfg, resolve=True)
    for epoch in range(1, t.epochs + 1):
        tr = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, device, t.amp, t.accum_steps, log_step, t.limit_batches)
        val = evaluate(model, val_loader, val_criterion, device, t.amp, t.limit_batches)
        wandb.log({"epoch": epoch, "train/loss_epoch": tr["loss"], **{f"train/{k}": v for k, v in tr.items() if k != "loss"}, **{f"val/{k}": v for k, v in val.items()}, "step": step})
        fmt = lambda d: " ".join(f"{k} {d[k]:.4f}" for k in ("loss", "macro_f1", "balanced_acc", "acc"))
        print(f"epoch {epoch:3d} | train {fmt(tr)} | val {fmt(val)}")
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch = val["macro_f1"], epoch
            save_checkpoint(ckpt_dir / "best.pt", model, epoch, val, classes, cfg_yaml)
    run.summary["best_val_macro_f1"] = best_f1
    run.summary["best_epoch"] = best_epoch
    run.summary["ckpt_dir"] = str(ckpt_dir)
    if device.type == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    print(f"best val macro_f1 {best_f1:.4f} at epoch {best_epoch}; checkpoints in {ckpt_dir}")
    run.finish()


if __name__ == "__main__":
    main()
