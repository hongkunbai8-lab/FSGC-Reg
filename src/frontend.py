import numpy as np
from scipy.spatial import cKDTree

from lfa import neighborhoods
from terrain import height


def predict(points, checkpoint):
    def encode(x, prefix):
        h = np.maximum(0, x @ weights[prefix + "0.weight"].T + weights[prefix + "0.bias"])
        return np.maximum(0, h @ weights[prefix + "2.weight"].T + weights[prefix + "2.bias"])

    with np.load(checkpoint) as archive:
        weights = dict(archive)
    tree = cKDTree(points)
    hag = height(points)
    outputs = []
    for start in range(0, len(points), 256):
        centers = points[start : start + 256]
        r, mask, k = neighborhoods(tree, points, centers)
        a = np.where(mask[..., None], encode(r, "radius."), -np.inf).max(1)
        b = encode(k, "nearest.").max(1)
        joined = np.column_stack((a, b, hag[start : start + len(centers)]))
        h = np.maximum(0, joined @ weights["head.0.weight"].T + weights["head.0.bias"])
        logits = h @ weights["head.2.weight"].T + weights["head.2.bias"]
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        outputs.append(exp / exp.sum(axis=1, keepdims=True))
    return np.vstack(outputs)


def spatial_rank(points, pool, scores):
    if not len(pool):
        return pool
    grid = np.floor((points[pool, :2] - points[:, :2].min(0)) / 3).astype(int)
    _, cell = np.unique(grid, axis=0, return_inverse=True)
    order = np.lexsort((-scores[pool], cell))
    first = np.r_[True, np.diff(cell[order]) != 0]
    layer = np.arange(len(order)) - np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
    return pool[order[np.lexsort((-scores[pool[order]], layer))]]


def select_indices(points, classes, trunk, ground, budget):
    ranks = [
        spatial_rank(points, np.flatnonzero(classes == i), score)
        for i, score in [(0, trunk), (1, ground)]
    ]
    takes = [min(budget // 2, len(r)) for r in ranks]
    for i in range(2):
        takes[i] += min(budget - sum(takes), len(ranks[i]) - takes[i])
    ids = np.concatenate([r[:n] for r, n in zip(ranks, takes)])
    if len(np.unique(ids)) != budget:
        raise ValueError("Insufficient LFA MapCorr candidates")
    return ids
