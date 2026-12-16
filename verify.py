"""Validate the fixed sampled inputs and all 150 perturbations without registration."""
from run import ROOT, check, forest, samples, motions
import math
import random
import numpy as np


def verify_perturbations():
    rng = random.Random(2026)
    draws = [[3, -2, 45, 5, -4, 1]]
    while len(draws) < 10:
        v = [rng.uniform(-k, k) for k in (5, 5, 90, 10, 10, 2)]
        if abs(v[2]) >= 15 or math.hypot(*v[3:5]) >= 2:
            draws.append(v)
    assert len(samples) == 15 and len(motions) == 150
    for unit, info in samples.items():
        for name in ("TLS_reg_original", "TLS_eval_original", "ULS"):
            check(ROOT / "inputs/weiser" / unit / (name + ".npy"), info[name + "_sha256"])
        center = np.array(info["TLS_centroid"])
        for i, expected in enumerate(draws, 1):
            p = motions[f"{unit}/trial{i:02}"]
            v = np.array([p[k] for k in ("rx_deg", "ry_deg", "rz_deg", "tx_m", "ty_m", "tz_m")])
            assert p["fsgc_seed"] == 42 and p["perturbation_seed"] == 2026
            np.testing.assert_allclose(v, expected, atol=5.1e-11, rtol=0)
            ca, cb, cc = np.cos(np.deg2rad(v[:3]))
            sa, sb, sc = np.sin(np.deg2rad(v[:3]))
            rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
            ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
            rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
            rot = rz @ ry @ rx
            motion = np.eye(4)
            motion[:3, :3] = rot
            motion[:3, 3] = center + v[3:] - rot @ center
            np.testing.assert_allclose(motion, p["T_pert"], atol=1e-8, rtol=0)
            np.testing.assert_allclose(
                np.array(p["T_gt"]) @ p["T_pert"], np.eye(4), atol=1e-9, rtol=0
            )


if __name__ == "__main__":
    if not (ROOT / "inputs/weiser").is_dir() or not (ROOT / "inputs/forestreg").is_dir():
        raise SystemExit("Extract FSGC-Reg-inputs.zip and FSGC-Reg-Minimal.zip into the same parent directory.")
    assert len(forest)==16 and "S06" in forest and "S08" not in forest
    for key, info in forest.items():
        for file, label in [("TLS.npy", "tls"), ("ULS.npy", "uls"), ("groundTruth.txt", "gt")]:
            check(ROOT / "inputs/forestreg" / key / file, info[label + "_sha256"])
    check(ROOT / "models/frontend.npz", "727d3ebb777e3dd46924a71fc8b2c384ba67a28291b3a91baabf3253abc367fd")
    check(ROOT / "models/edgeconv.pt", "21ff9578bc75db2f07b317673656e0be81f8c5bfa7adfb118bd4941293ddc4d9")
    check(ROOT / "training/training.npz", "d5e59fde96987361714df657ac63f44883a831b68c0e7665fd08419a0a070a0e")
    verify_perturbations()
    print("Verified model and training files, 16 ForestReg pairs, 15 Weiser crops and 150 perturbations.")
