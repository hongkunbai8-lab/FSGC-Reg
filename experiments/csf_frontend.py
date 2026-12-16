from pathlib import Path
import numpy as np
import CSF


def select_points(points, trunk_mask, cfg, name):
    cloth = CSF.CSF()
    cloth.setPointCloud(np.ascontiguousarray(points, dtype=np.float64))
    (ground_ids, other_ids) = (CSF.VecInt(), CSF.VecInt())
    cloth.do_filtering(ground_ids, other_ids)
    ground_ids = np.asarray(list(ground_ids), dtype=np.int64)
    other_ids = np.asarray(list(other_ids), dtype=np.int64)
    assert np.array_equal(np.sort(np.r_[ground_ids, other_ids]), np.arange(len(points)))
    ground = np.zeros(len(points), dtype=bool)
    ground[ground_ids] = True
    trunk = trunk_mask & ~ground
    pool = np.flatnonzero(ground | trunk)
    ids = np.random.default_rng(42).choice(pool, cfg.mapcorr_max_points, replace=False)
    side = name.split("/")[0]
    np.savez(
        Path(cfg.selection_dir) / f"{side}_selection.npz",
        points=points,
        csf_ground=ground,
        non_ground_trunk=trunk,
        selected=ids,
    )
    return points[ids]
