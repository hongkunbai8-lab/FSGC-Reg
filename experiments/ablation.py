"""Historical ablation entry. The primary full model is run separately via run.py."""

import sys
import argparse, csv, hashlib, json, os, time
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
ROOT = Path(__file__).resolve().parents[1]
PLOTS = [f"S{i:02d}" for i in range(1, 18) if i != 8]
SELECTORS = {"random": "none", "csf": "csf_geometry", "edge": "edgeconv_b"}
MODES = [*SELECTORS, "wo_mapcorr", "wo_focs", "wo_suw_gicp"]


def register(plot, mode, dest):
    folder = ROOT / "inputs/forestreg" / plot
    out = dest / mode / plot
    out.mkdir(exist_ok=False, parents=True)
    cfg = f.Config(
        selector=SELECTORS.get(mode, "lfa_both"), selection_dir=str(out), mapcorr_max_points=2000
    )
    if mode == "random":
        cfg.ablation_mode = "no_frontend"
    if mode not in SELECTORS:
        cfg = f.apply_ablation_mode(cfg, mode)
    start = time.perf_counter()
    src, tgt = [np.load(folder / (side + ".npy")) for side in ("TLS", "ULS")]
    transform, info = f.run_pipeline(src, tgt, cfg, str(out), str(out / "registration.log"))
    elapsed = time.perf_counter() - start
    np.savetxt(out / "final_transform.txt", transform)
    np.savetxt(out / "before_refinement_transform.txt", info["coarse_transform_world"])
    s = info["summary"]
    save_json(str(out / "summary.json"), s)
    m = evaluate_with_gt(src, transform, str(folder / "groundTruth.txt"))
    re, te, pe = [m[k] for k in ("RE_deg", "TE_m", "PE_m")]
    assert np.isfinite([re, te, pe]).all()
    assert bool(s["mapcorr_stats"]) == cfg.enable_mapcorr
    assert bool(s["fine_stats"]["has_result"]) == cfg.enable_suw_gicp
    if mode == "wo_mapcorr":
        assert s["selected_coarse_method"] == "identity"
    if mode == "wo_suw_gicp":
        np.testing.assert_array_equal(transform, info["coarse_transform_world"])
    row = dict(
        plot=plot,
        mode=mode,
        RE_deg=re,
        TE_m=te,
        PE_m=pe,
        seconds=elapsed,
        success=re < 1 and te < 0.5 and pe < 0.5,
        candidate=s["selected_coarse_method"],
    )
    (out / "result.json").write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf8")
    print(row, flush=True)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--plot", choices=PLOTS)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/ablation")
    args = parser.parse_args()
    if args.mode == "random":
        os.environ["MKL_NUM_THREADS"] = "1"
    import numpy as np
    sys.path.insert(0, str(ROOT / "src"))
    import backend as f
    from pipeline import save_json, evaluate_with_gt

    dest = args.out.resolve()
    if args.mode == "edge":
        assert (
            hashlib.sha256((ROOT / "models/edgeconv.pt").read_bytes()).hexdigest()
            == "21ff9578bc75db2f07b317673656e0be81f8c5bfa7adfb118bd4941293ddc4d9"
        )
    elif args.mode not in SELECTORS:
        assert (
            hashlib.sha256((ROOT / "models/frontend.npz").read_bytes()).hexdigest()
            == "727d3ebb777e3dd46924a71fc8b2c384ba67a28291b3a91baabf3253abc367fd"
        )
    # Isolate auxiliary files written by CSF.
    (dest / args.mode).mkdir(parents=True, exist_ok=True)
    os.chdir(dest / args.mode)
    rows = [register(plot, args.mode, dest) for plot in ([args.plot] if args.plot else PLOTS)]
    with open((args.plot or "all") + ".csv", "w", newline="", encoding="utf8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("SR (%)", 100 * sum(q["success"] for q in rows) / len(rows))
