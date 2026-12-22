import numpy as np

from dermsc.eval import classification_metrics, per_class_metrics


def test_per_class_metrics():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 2, 0])
    m = per_class_metrics(y, p, ("a", "b", "c", "d"))
    assert m["a"]["recall"] == 0.5 and m["a"]["precision"] == 0.5 and m["a"]["support"] == 2
    assert m["b"]["recall"] == 1.0 and abs(m["b"]["precision"] - 2 / 3) < 1e-9
    assert m["c"]["recall"] == 0.5 and m["c"]["precision"] == 1.0
    assert m["d"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
    g = classification_metrics(y, p)
    assert abs(g["balanced_acc"] - np.mean([0.5, 1.0, 0.5])) < 1e-9 and abs(g["acc"] - 4 / 6) < 1e-9


if __name__ == "__main__":
    test_per_class_metrics()
    print("ok")
