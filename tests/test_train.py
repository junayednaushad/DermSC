import numpy as np
import torch

from dermsc.eval.metrics import classification_metrics
from dermsc.train.utils import effective_number_weights, param_groups


def test_effective_number_weights():
    counts = np.array([27, 1513, 100])
    beta = 0.999
    raw = (1 - beta) / (1 - beta ** counts)
    expected = raw / raw.sum() * 3
    w = effective_number_weights(counts, beta)
    assert np.allclose(w.numpy(), expected, atol=1e-6)
    assert abs(w.sum().item() - 3) < 1e-5
    assert w[0] > w[2] > w[1]
    assert 25 < (w[0] / w[1]).item() < 35
    assert torch.allclose(effective_number_weights(counts, 0.0), torch.ones(3))


def test_metrics():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 0, 1, 0, 2, 1])
    m = classification_metrics(y, p)
    assert abs(m["acc"] - 4 / 6) < 1e-9
    assert abs(m["balanced_acc"] - (1 + 0.5 + 0.5) / 3) < 1e-9
    assert 0 < m["macro_f1"] < 1


def test_param_groups():
    m = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm(4))
    groups = param_groups(m, 0.05)
    assert groups[0]["weight_decay"] == 0.05 and len(groups[0]["params"]) == 1  # linear weight only
    assert groups[1]["weight_decay"] == 0.0 and len(groups[1]["params"]) == 3  # linear bias + LN weight/bias


def test_vit_backbone():
    from omegaconf import OmegaConf

    from dermsc.models import build_model

    cfg = OmegaConf.load("configs/model/vit_b16.yaml")
    model = build_model(cfg, 10).eval()
    x = torch.zeros(2, 3, 224, 224)
    with torch.no_grad():
        assert model.features(x).shape == (2, 768)
        assert model(x).shape == (2, 10)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
