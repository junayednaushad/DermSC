import json
from pathlib import Path

import hydra
import joblib
import numpy as np
import pandas as pd
import wandb
from omegaconf import DictConfig, OmegaConf
from sklearn.linear_model import LogisticRegression

from dermsc.data import EMBED_SETS
from dermsc.eval import classification_metrics, per_class_metrics
from dermsc.probe import probe_outputs
from dermsc.train import effective_number_weights, seed_everything


def _load(emb_dir: Path, name: str, normalize: bool) -> tuple[np.ndarray, pd.DataFrame]:
    x = np.load(emb_dir / f"{name}.npy")
    if normalize:
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
    return x, pd.read_csv(emb_dir / f"{name}.csv")


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    seed_everything(cfg.seed, deterministic=False)
    tag = cfg.tag or "default"
    p = cfg.probe
    space = ("l2" if p.normalize else "raw") + (f"_{p.class_weight}" if p.class_weight else "")
    run_name = f"{cfg.shift.name}_{cfg.model.name}_{cfg.seed}" + (f"_{cfg.tag}" if cfg.tag else "") + f"_{space}"
    rel = Path(cfg.shift.name) / cfg.model.name / f"seed{cfg.seed}" / tag
    emb_dir, out_dir = Path(cfg.embed_root) / rel, Path(cfg.probe_root) / rel / space
    out_dir.mkdir(parents=True, exist_ok=True)

    info = json.loads((emb_dir / "meta.json").read_text())
    classes = tuple(info["classes"])
    names = classes + tuple(info.get("holdout_classes", ()))  # unseen classes (new-class shift) sit after the probe's
    sets = {name: _load(emb_dir, name, p.normalize) for name in EMBED_SETS if (emb_dir / f"{name}.npy").exists()}
    x_train, y_train = sets["train"][0], sets["train"][1]["label"].to_numpy()
    x_val, y_val = sets["val"][0], sets["val"][1]["label"].to_numpy()

    class_weight = p.class_weight
    if class_weight == "effective_number":  # same Cui et al. weights the finetuning loss uses
        w = effective_number_weights(np.bincount(y_train, minlength=len(classes)), cfg.train.loss.beta).numpy()
        class_weight = {int(c): float(w[c]) for c in np.unique(y_train)}

    search, clfs = [], {}
    for c in p.C_grid:
        clf = LogisticRegression(C=float(c), max_iter=p.max_iter, class_weight=class_weight, random_state=cfg.seed).fit(x_train, y_train)
        m = classification_metrics(y_val, clf.predict(x_val))
        search.append({"C": float(c), **{f"val_{k}": v for k, v in m.items()}, "n_iter": int(clf.n_iter_.max())})
        clfs[float(c)] = clf
        print(f"C={c:<8g} val macro_f1 {m['macro_f1']:.4f} bal_acc {m['balanced_acc']:.4f} acc {m['acc']:.4f}")
    search = pd.DataFrame(search)
    best_c = float(search.loc[search[f"val_{p.select_metric}"].idxmax(), "C"])
    clf = clfs[best_c]
    search.to_csv(out_dir / "c_search.csv", index=False)
    joblib.dump({"clf": clf, "classes": classes, "normalize": bool(p.normalize)}, out_dir / "probe.joblib")
    print(f"selected C={best_c:g} by val {p.select_metric} (features={space})")

    results = {"C": best_c, "select_metric": p.select_metric, "normalize": bool(p.normalize), "classes": classes, "sets": {}}
    for name, (x, meta) in sets.items():
        logits, probs = probe_outputs(clf, x, len(classes))
        pred = probs.argmax(1)
        y = meta["label"].to_numpy()
        np.save(out_dir / f"{name}_logits.npy", logits)
        np.save(out_dir / f"{name}_probs.npy", probs)
        out = meta.assign(pred=pred, label_name=[names[i] for i in y], pred_name=[classes[i] for i in pred], confidence=probs.max(1), correct=(pred == y))
        out.to_csv(out_dir / f"{name}_preds.csv", index=False)
        results["sets"][name] = {**classification_metrics(y, pred), "n": int(len(y)), "per_class": per_class_metrics(y, pred, classes)}
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))

    rows = {n: {k: r[k] for k in ("macro_f1", "balanced_acc", "acc", "n")} for n, r in results["sets"].items()}
    print("\n" + pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.4f}"))
    for name in ("test_id", "test_shift"):
        if name not in results["sets"]:
            continue
        pc = pd.DataFrame(results["sets"][name]["per_class"]).T[["f1", "recall", "precision", "support"]]
        print(f"\n{name} per-class:\n" + pc.to_string(float_format=lambda v: f"{v:.4f}"))

    run = wandb.init(
        project=cfg.wandb.project, entity=cfg.wandb.entity, mode=cfg.wandb.mode, group=cfg.wandb.group, job_type="probe",
        name=run_name, tags=[cfg.shift.name, cfg.model.name, "probe", space], config=OmegaConf.to_container(cfg, resolve=True),
    )
    run.summary["C"] = best_c
    for name, r in results["sets"].items():
        for k in ("macro_f1", "balanced_acc", "acc"):
            run.summary[f"{name}/{k}"] = r[k]
        for c, m in r["per_class"].items():
            run.summary[f"{name}/f1/{c}"], run.summary[f"{name}/recall/{c}"] = m["f1"], m["recall"]
    run.log({"c_search": wandb.Table(dataframe=search)})
    run.finish()
    print(f"\nsaved to {out_dir}")


if __name__ == "__main__":
    main()
