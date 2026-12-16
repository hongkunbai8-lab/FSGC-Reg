import numpy as np
from scipy.spatial import cKDTree


def height(points):
    xy = points[:, :2]
    cell = np.floor((xy - xy.min(0)) / 2.0).astype(int)
    keys, inv = np.unique(cell, axis=0, return_inverse=True)
    groups = np.split(np.argsort(inv), np.cumsum(np.bincount(inv))[:-1])
    centers = []
    surface = []
    for g in groups:
        if len(g) >= 5:
            centers.append(xy[g].mean(0))
            surface.append(np.quantile(points[g, 2], 0.05))
    tree = cKDTree(centers)
    _, i = tree.query(xy, k=min(5, len(centers)))
    i = i.reshape(len(xy), -1)
    return (points[:, 2] - np.median(np.asarray(surface)[i], axis=1)).astype("f")
