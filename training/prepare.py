"""Rebuild and verify every training tensor from the six archived labeled regions."""

from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))
from terrain import height
from lfa import neighborhoods

T = np.loadtxt(ROOT / "S08_reference.txt")
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    rows = []
    for j in range(1, 4):
        for k, side in enumerate(("TLS", "ULS")):
            with np.load(ROOT / f"R{j}_{side}.npz") as region:
                p, labels = region["xyz"], region["label"]
            # Train neighborhoods in each sensor's native axes, without cross-platform neighbors.
            native = (p - T[:3, 3]) @ np.linalg.inv(T[:3, :3]).T if k == 0 else p
            for rep in range(4):
                cells = np.floor(native / 0.35 + rng.random(3)).astype(int)
                _, inv = np.unique(cells, return_inverse=True, axis=0)
                counts = np.bincount(inv)
                pts = np.column_stack([np.bincount(inv, weights=col) / counts for col in native.T])
                votes = np.stack([np.bincount(inv, weights=(labels == i)) for i in range(4)], 1)
                y = votes.argmax(1)
                ids = np.flatnonzero((y > 0) & (votes.max(1) >= 0.60 * counts))
                r, m, kn = neighborhoods(cKDTree(pts), pts, pts[ids])
                rows.append((r, m, kn, height(pts)[ids, None], y[ids] - 1))
    arr = dict(zip(("r", "mask", "k", "z", "y"), map(np.concatenate, zip(*rows))))
    print(np.bincount(arr["y"]), flush=True)
    with np.load(ROOT / "training.npz") as expected:
        for key, data in arr.items():
            np.testing.assert_array_equal(data, expected[key])
    print("All five tensors match the archived training input.")
