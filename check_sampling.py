"""Rebuild samples from normalized LAS or existing cropped PLY and check exact XYZ."""

import argparse
from pathlib import Path
from run import ROOT, forest, samples
import numpy as np


def sample_cloud(data, plot, side, count=180000):
    import laspy

    rng = np.random.default_rng(42 if side == "TLS" else 43)
    with laspy.open(data / plot / (side + "_norm.las")) as reader:
        ids = np.sort(rng.choice(reader.header.point_count, count, replace=False))
        parts, offset = [], 0
        for chunk in reader.chunk_iterator(500000):
            end = offset + len(chunk)
            local = ids[np.searchsorted(ids, offset) : np.searchsorted(ids, end)] - offset
            parts.append(np.column_stack((chunk.x[local], chunk.y[local], chunk.z[local])))
            offset = end
    return np.vstack(parts)


def check_ply(path, unit, side):
    import pandas as pd

    n = samples[unit]["full_" + side]
    targets = [
        (side + "_reg_original" if side == "TLS" else "ULS", 500000, 42 if side == "TLS" else 43)
    ]
    if side == "TLS":
        targets.append(("TLS_eval_original", 200000, 0))
    pairs = []
    for label, count, seed in targets:
        ids = np.sort(np.random.default_rng(seed).choice(n, min(n, count), replace=False))
        fixed = np.load(ROOT / "inputs/weiser" / unit / (label + ".npy"))
        pairs.append((ids, fixed))
    with path.open("rb") as f:
        header = []
        while True:
            line = f.readline().decode("ascii").strip()
            if not line:
                raise ValueError("Incomplete PLY")
            if line == "end_header":
                break
            header.append(line)
        assert f"element vertex {n}" in header
        props = [x for x in header if x.startswith("property ")]
        assert [x.split()[-1] for x in props][:3] == list("xyz")
        if "format binary_little_endian 1.0" in header:
            assert props == ["property double " + k for k in "xyz"]
            chunks = [np.memmap(path, dtype="<f8", mode="r", offset=f.tell(), shape=(n, 3))]
        else:
            assert "format ascii 1.0" in header
            chunks = (
                frame.to_numpy()
                for frame in pd.read_csv(
                    f,
                    sep=r"\s+",
                    header=None,
                    usecols=[0, 1, 2],
                    dtype=np.float64,
                    float_precision="round_trip",
                    chunksize=200000,
                )
            )
        pos = 0
        low = np.full(3, np.inf)
        high = -low
        for xyz in chunks:
            low = np.minimum(low, xyz.min(0))
            high = np.maximum(high, xyz.max(0))
            for ids, fixed in pairs:
                i, k = np.searchsorted(ids, [pos, pos + len(xyz)])
                np.testing.assert_array_equal(fixed[i:k], xyz[ids[i:k] - pos])
            pos += len(xyz)
        assert pos == n
        print(unit, side, "observed min/max", low, high, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=list(forest) + list(samples))
    parser.add_argument(
        "directory",
        type=Path,
        help="Parent of ForestReg plot folders or a single Weiser crop folder",
    )
    args = parser.parse_args()
    for side in ("TLS", "ULS"):
        if args.case in forest:
            a = sample_cloud(args.directory, args.case, side)
            np.testing.assert_array_equal(
                a, np.load(ROOT / "inputs/forestreg" / args.case / (side + ".npy"))
            )
        else:
            check_ply(args.directory / (side + "_" + args.case[-1] + ".ply"), args.case, side)
    print("Exact sample match.")
