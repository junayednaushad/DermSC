from typing import Any

from omegaconf import OmegaConf

from dermsc.scorers.base import Scorer
from dermsc.scorers.entropy import PredictiveEntropy
from dermsc.scorers.mahalanobis import Mahalanobis
from dermsc.scorers.mls import MLS
from dermsc.scorers.msr import MSR
from dermsc.scorers.trustscore import TrustScore

_SCORERS = {"msr": ("MSR", MSR), "pe": ("PE", PredictiveEntropy), "mls": ("MLS", MLS), "ts": ("TS", TrustScore),
            "md": ("MD", Mahalanobis), "rmd": ("RMD", Mahalanobis)}
CSF_NAMES = tuple(name for name, _ in _SCORERS.values())  # display names without the `++` suffix


def build_scorers(scorer_cfg: Any, normalize: bool) -> dict[str, Scorer]:
    """Unfitted scorers keyed by display name (`CSF_NAMES`, with a `++` suffix when `normalize`).
    A config key set to null disables that scorer."""
    out = {}
    for key, (name, cls) in _SCORERS.items():
        params = scorer_cfg.get(key)
        if params is None:
            continue
        out[name + ("++" if normalize else "")] = cls(**OmegaConf.to_container(params, resolve=True))
    return out


__all__ = ["Scorer", "MSR", "PredictiveEntropy", "MLS", "TrustScore", "Mahalanobis", "build_scorers", "CSF_NAMES"]
