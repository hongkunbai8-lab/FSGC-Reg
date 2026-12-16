from pathlib import Path
from functools import wraps
from time import perf_counter
import hashlib, json, sys
from dataclasses import asdict
import numpy as np

# Separate registration entry: accepts only the two cloud arrays and output folder.
import pipeline as f

official = Path(f.__file__)
model_hash = hashlib.sha256((official.parents[1] / "models/frontend.npz").read_bytes()).hexdigest()
assert model_hash == "727d3ebb777e3dd46924a71fc8b2c384ba67a28291b3a91baabf3253abc367fd"
src, tgt, out = map(Path, sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)
times = dict(LFA_time_s=0.0, MapCorr_time_s=0.0, FOCS_time_s=0.0, refinement_time_s=0.0)


def timed(name, stage):
    fn = getattr(f, name)

    @wraps(fn)
    def measured(*args, **kwargs):
        start = perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            times[stage] += perf_counter() - start

    setattr(f, name, measured)


for stage, names in dict(
    LFA_time_s=["extract_stable_structures", "extract_trunk_centers"],
    MapCorr_time_s=["run_mapcorr_coarse"],
    FOCS_time_s=[
        "forest_overlap_consistency_score",
        "pilot_refine_candidate",
        "candidate_prior_penalty",
        "fine_quality_penalty",
        "fine_quality_bonus",
    ],
    refinement_time_s=["multiscale_gicp"],
).items():
    for name in names:
        timed(name, stage)
cfg = f.Config(random_seed=42)
if len(sys.argv) > 4:
    cfg.mapcorr_topk = int(sys.argv[4])
    cfg.focs_dist = float(sys.argv[5])
    if (cfg.mapcorr_topk, cfg.focs_dist) not in (
        [(k, 1.0) for k in (4, 8, 12, 16, 24)] + [(16, t) for t in (0.5, 0.75, 1.0, 1.25, 1.5)]
    ):
        raise ValueError("Outside the archived sensitivity grid")
a, b = np.load(src), np.load(tgt)
start = perf_counter()
est, info = f.run_pipeline(a, b, cfg, str(out), str(out / "registration_log.txt"))
times["total_time_s"] = perf_counter() - start
np.savetxt(out / "final_transform.txt", est, fmt="%.17g")
np.savetxt(out / "before_refinement_transform.txt", info["coarse_transform_world"], fmt="%.17g")
f.save_json(str(out / "registration_summary.json"), info["summary"])
times.update(
    selected_candidate=info["summary"]["selected_coarse_method"],
    config=asdict(cfg),
    model_sha256=model_hash,
    source_sha256=hashlib.sha256(official.read_bytes()).hexdigest(),
)
(out / "timings.json").write_text(json.dumps(times, indent=2), encoding="utf8")
