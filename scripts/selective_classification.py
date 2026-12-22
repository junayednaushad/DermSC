import json
from pathlib import Path

import hydra
import joblib
import numpy as np
import pandas as pd
import wandb
from omegaconf import DictConfig, OmegaConf

from dermsc.eval import selective_metrics
from dermsc.probe import probe_outputs
from dermsc.scorers import build_scorers
from dermsc.train import seed_everything


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    seed_everything(cfg.seed, deterministic=False)
    scfg = cfg.scorer
    space = ("l2" if scfg.normalize else "raw") + (f"_{cfg.probe.class_weight}" if cfg.probe.class_weight else "")
    tag = cfg.tag or "default"
    run_name = f"{cfg.shift.name}_{cfg.model.name}_{cfg.seed}" + (f"_{cfg.tag}" if cfg.tag else "") + f"_{space}"
    rel = Path(cfg.shift.name) / cfg.model.name / f"seed{cfg.seed}" / tag
    emb_dir, probe_dir, out_dir = Path(cfg.embed_root) / rel, Path(cfg.probe_root) / rel / space, Path(cfg.sc_root) / rel / space
    out_dir.mkdir(parents=True, exist_ok=True)

    def embeddings(name: str) -> np.ndarray:
        x = np.load(emb_dir / f"{name}.npy").astype(np.float64)
        return x / np.linalg.norm(x, axis=1, keepdims=True) if scfg.normalize else x

    y_train = pd.read_csv(emb_dir / "train.csv")["label"].to_numpy()
    scorers = {name: s.fit(embeddings("train"), y_train) for name, s in build_scorers(scfg, scfg.normalize).items()}
    print(f"space={space} scorers={list(scorers)} metrics={list(scfg.metrics)} weightings={list(scfg.weightings)}")
    metric_kw = {"metrics": tuple(scfg.metrics), "weightings": tuple(scfg.weightings), "beta": cfg.train.loss.beta}

    def logits(name: str, x: np.ndarray, n_classes: int) -> np.ndarray:
        if (probe_dir / f"{name}_logits.npy").exists():
            return np.load(probe_dir / f"{name}_logits.npy")
        clf = joblib.load(probe_dir / "probe.joblib")["clf"]  # probe dirs written before logits were saved
        return probe_outputs(clf, x.astype(np.float32), n_classes)[0]

    def load(name: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, np.ndarray]:
        x = embeddings(name)
        probs = np.load(probe_dir / f"{name}_probs.npy")
        df = pd.read_csv(probe_dir / f"{name}_preds.csv")
        return x, probs, df, logits(name, x, probs.shape[1])

    names = [n for n in ("val", "test_id", "test_shift") if (emb_dir / f"{n}.npy").exists()]
    scored = {}
    for name in names:
        x, probs, df, z = load(name)
        pred = df["pred"].to_numpy()
        for csf, s in scorers.items():
            df[csf] = s.score(x, probs, pred, z)
        df.to_csv(out_dir / f"scores_{name}.csv", index=False)
        scored[name] = df
    id_correct = scored["test_id"][scored["test_id"]["correct"]]

    sh, groups = scored["test_shift"], cfg.shift.shifted.get("groups") or {}
    # with `groups`, each sub-group of the held-out labels is evaluated separately and the pooled mixture of groups is
    # not reported (it would average over shifts of different severity)
    targets = {g: sh[sh["fine_label"].isin(list(labels))] for g, labels in groups.items()} if groups else {"shift": sh}
    # shift / group rows: shifted target + correct ID predictions; combined rows: full ID test set + shifted target,
    # classes balanced within each set and each set carrying half of the total weight
    evals = {"id": scored["test_id"]} | {ev: pd.concat([t, id_correct], ignore_index=True) for ev, t in targets.items()}
    combined = {"combined" + ("" if ev == "shift" else f"_{ev}"): pd.concat([scored["test_id"], t], ignore_index=True)
                for ev, t in targets.items()}
    evals |= combined
    if "val" in scored:  # ID validation set, scored like `id`: input to CSF selection without test data
        evals["val"] = scored["val"]
    rows = [
        {"eval": ev, "csf": csf, **selective_metrics(df[csf].to_numpy(), df["correct"].to_numpy(), df["label"].to_numpy(), **metric_kw,
                                                     shifted=(df["set"] == "test_shift").to_numpy() if ev in combined else None)}
        for ev, df in evals.items() for csf in scorers
    ]
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    info = {"space": space, "scorer": OmegaConf.to_container(scfg, resolve=True), "n_id_correct": int(len(id_correct)),
            "evals": {ev: {"n": int(len(df)), "n_shift": int((df["set"] == "test_shift").sum())} for ev, df in evals.items()},
            "metrics": rows}
    (out_dir / "metrics.json").write_text(json.dumps(info, indent=2))

    cols = [c for c in metrics.columns if c not in ("eval", "csf", "n")]
    for ev, df in evals.items():
        n_shift = (df["set"] == "test_shift").sum()
        print(f"\n{ev}: n={len(df)} (test_shift: {n_shift}, test_id: {len(df) - n_shift}), metrics x100")
        print((metrics[metrics["eval"] == ev].set_index("csf")[cols] * 100).to_string(float_format=lambda v: f"{v:.2f}"))

    run = wandb.init(
        project=cfg.wandb.project, entity=cfg.wandb.entity, mode=cfg.wandb.mode, group=cfg.wandb.group, job_type="sc",
        name=run_name, tags=[cfg.shift.name, cfg.model.name, "sc", space], config=OmegaConf.to_container(cfg, resolve=True),
    )
    for r in rows:
        for k in cols:
            run.summary[f"{r['eval']}/{r['csf']}/{k}"] = r[k]
    run.log({"metrics": wandb.Table(dataframe=metrics)})
    run.finish()
    print(f"\nsaved to {out_dir}")


if __name__ == "__main__":
    main()
