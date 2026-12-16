import subprocess
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import os, sys

TORCH_PYTHON = os.environ.get("TORCH_PYTHON", sys.executable)


def predict(points, checkpoint):
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        np.save(folder / "points.npy", points)
        subprocess.run(
            [TORCH_PYTHON, str(ROOT / "experiments" / "infer.py"), str(folder), str(checkpoint)],
            check=True,
        )
        probs = np.load(folder / "probs.npy")
    assert probs.shape == (len(points), 3) and np.isfinite(probs).all()
    np.testing.assert_allclose(probs.sum(1), 1, atol=1e-06)
    return probs


def select_points(points, trunk, ground, t, g, cfg, name, probs):
    assert cfg.selector == "edgeconv_b"
    cls = probs.argmax(1)
    ranks = []
    for label in (0, 1):
        pool = np.flatnonzero(cls == label)
        ranks.append(pool[np.argsort(-probs[pool, label], kind="stable")])
    budget = cfg.mapcorr_max_points
    takes = [min(len(indices), budget // 2) for indices in ranks]
    for j in (0, 1):
        takes[j] += min(budget - sum(takes), len(ranks[j]) - takes[j])
    selected = np.concatenate([idx[:n] for (idx, n) in zip(ranks, takes)])
    side = name.split("/")[0]
    np.savez(
        Path(cfg.selection_dir) / f"{side}_selection.npz",
        points=points,
        probabilities=probs,
        selected=selected,
        selected_class=cls[selected] + 1,
    )
    if len(selected) < budget:
        raise ValueError(f"Insufficient predicted trunk/ground points: {side} {takes} < {budget}")
    return points[selected]
