import numpy as np


def neighborhoods(tree, points, centers):
    """Two metric neighborhoods, padded radius slots masked during pooling."""
    d, ids = tree.query(centers, k=40, distance_upper_bound=0.8)
    mask = np.isfinite(d)
    radius_xyz = points[np.where(mask, ids, 0)] - centers[:, None]
    radius_xyz[~mask] = 0
    _, near = tree.query(centers, k=min(16, len(points)))
    near = np.asarray(near).reshape(len(centers), -1)
    return radius_xyz.astype("f"), mask, (points[near] - centers[:, None]).astype("f")
