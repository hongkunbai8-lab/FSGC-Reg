import sys
import time
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from edgeconv import EdgeFrontend
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from terrain import height

if __name__ == "__main__":
    folder, checkpoint = map(Path, sys.argv[1:])
    torch.set_num_threads(2)
    start = time.perf_counter()
    points = np.load(folder / "points.npy")
    model = EdgeFrontend()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    tree = cKDTree(points)
    hag = height(points)
    predictions = []
    with torch.inference_mode():
        for i in range(0, len(points), 256):
            center = points[i : i + 256]
            _, idx = tree.query(center, k=16)
            patch = (points[idx] - center[:, None]).astype("f")
            assert np.all(patch[:, 0] == 0)
            logits = model(torch.from_numpy(patch), torch.from_numpy(hag[i : i + 256, None]))
            predictions.append(logits.softmax(1).numpy())
    np.save(folder / "probs.npy", np.concatenate(predictions))
    print(
        f"EdgeConv forward including height and neighbors: {time.perf_counter() - start:.3f}s",
        flush=True,
    )
