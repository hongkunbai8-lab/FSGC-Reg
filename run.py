"""Run the archived FSGC-Reg protocol. Each registration is an isolated process."""

import argparse, csv, hashlib, json, os, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

os.environ.update(
    OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", PYTHONIOENCODING="utf-8"
)
import numpy as np

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "protocol"
sys.path.insert(0, str(ROOT / "src"))
FIELDS = ("RE_deg", "TE_m", "PE_m")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def move(x, t):
    return x @ t[:3, :3].T + t[:3, 3]


def evaluate(case, est):
    # Ground truth is read here, after the registration subprocess exits.
    if "/" not in case:
        from pipeline import evaluate_with_gt

        folder = ROOT / "inputs/forestreg" / case
        m = evaluate_with_gt(
            np.load(folder / "TLS.npy"), est, str(folder / "groundTruth.txt")
        )
        re, te, pe = (float(m[k]) for k in FIELDS)
    else:
        unit, _ = case.split("/")
        p = motions[case]
        gt, motion = np.array(p["T_gt"]), np.array(p["T_pert"])
        assert abs(gt @ motion - np.eye(4)).max() < 1e-9
        evaluation = np.load(ROOT / "inputs/weiser" / unit / "TLS_eval_original.npy")
        ev = move(evaluation, motion)
        q = ev.mean(0)
        diff = move(ev, est) - move(ev, gt)
        re = float(
            np.rad2deg(
                np.arccos(
                    np.clip((np.trace(est[:3, :3] @ gt[:3, :3].T) - 1) / 2, -1, 1)
                )
            )
        )
        te = float(np.linalg.norm(move(q, est) - move(q, gt)))
        pe = float(np.linalg.norm(diff, axis=1).mean())
        np.testing.assert_allclose(
            te, np.linalg.norm(diff.mean(0)), rtol=1e-8, atol=3e-7
        )
        np.testing.assert_allclose(
            pe,
            np.linalg.norm(move(ev, est) - evaluation, axis=1).mean(),
            rtol=1e-8,
            atol=1e-7,
        )
    if not np.isfinite([re, te, pe]).all():
        raise ValueError(case)
    return dict(RE_deg=re, TE_m=te, PE_m=pe, success=re < 1 and te < 0.5 and pe < 0.5)


forest = {
    p["plot"]: p for p in read_csv(PROTOCOL / "forestreg.csv") if p["role"] == "test"
}
samples = {p["dataset_id"]: p for p in load(PROTOCOL / "sampling.json")}
motions = {
    p["dataset_id"] + "/" + p["trial_id"]: p
    for p in load(PROTOCOL / "perturbations.json")
}


def check(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Input checksum mismatch for " + str(path))


def run_case(case, dest, k=16, tau=1.0):
    out = dest / case
    out.mkdir(parents=True, exist_ok=False)
    if case in forest:
        folder = ROOT / "inputs/forestreg" / case
        for filename, key in [
            ("TLS.npy", "tls"),
            ("ULS.npy", "uls"),
            ("groundTruth.txt", "gt"),
        ]:
            check(folder / filename, forest[case][key + "_sha256"])
        source = folder / "TLS.npy"
    else:
        unit = case.split("/")[0]
        folder = ROOT / "inputs/weiser" / unit
        for name in ("TLS_reg_original", "TLS_eval_original", "ULS"):
            check(folder / (name + ".npy"), samples[unit][name + "_sha256"])
        motion = np.array(motions[case]["T_pert"])
        source = out / "TLS.npy"
        np.save(source, move(np.load(folder / "TLS_reg_original.npy"), motion))
        np.savetxt(out / "T_pert.txt", motion, fmt="%.17g")
    command = [
        sys.executable,
        ROOT / "src/register.py",
        source,
        folder / "ULS.npy",
        out,
        str(k),
        str(tau),
    ]
    with (out / "stdout.txt").open("wb") as stream:
        proc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if case not in forest:
        source.unlink()
    row = dict(
        case=case,
        K=k,
        tau_m=tau,
        status="no_estimate",
        RE_deg=None,
        TE_m=None,
        PE_m=None,
        success=False,
        candidate=None,
        seconds=None,
    )
    if proc.returncode:
        error = (out / "stdout.txt").read_text(encoding="utf8", errors="replace")
        if "No valid coarse transform was produced" not in error:
            raise RuntimeError(case + "\n" + error[-2500:])
    else:
        estimated = np.loadtxt(out / "final_transform.txt")
        stats = load(out / "timings.json")
        expected = dict(load(PROTOCOL / "config.json"), mapcorr_topk=k, focs_dist=tau)
        if stats["config"] != expected:
            raise ValueError("Configuration drift")
        row.update(
            status="completed",
            **evaluate(case, estimated),
            candidate=stats["selected_candidate"],
            seconds=stats["total_time_s"],
        )
    (out / "result.json").write_text(
        json.dumps(row, indent=2, allow_nan=False), encoding="utf8"
    )
    print(row, flush=True)
    return row


def batch(cases, dest, k=16, tau=1.0):
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(lambda c: run_case(c, dest, k, tau), cases))
    if all(case in forest for case in cases):
        for row in rows:
            counts = dict(
                Base_candidates=None,
                Expanded_candidates=None,
                Final_GICP_candidates=None,
            )
            if row["status"] == "completed":
                summary = load(dest / row["case"] / "registration_summary.json")
                counts["Base_candidates"] = len(
                    {item["base_id"] for item in summary["mapcorr_stats"]}
                )
                counts["Expanded_candidates"] = len(summary["mapcorr_stats"])
                counts["Final_GICP_candidates"] = len(
                    summary["final_candidate_rankings"]
                )
                assert counts["Base_candidates"] <= k
                assert counts["Final_GICP_candidates"] == min(
                    counts["Expanded_candidates"], 16
                )
            row.update(counts)
    write_csv(dest / "results.csv", rows)
    count = sum(r["success"] for r in rows)
    print(f"SR = {count}/{len(rows)} ({100 * count / len(rows):.4f}%)")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["forestreg", "weiser"])
    parser.add_argument("--case", help="S03, BR03_1/trial09 or BR03_1. Omit for all.")
    parser.add_argument("--out", type=Path, default=ROOT / "runs")
    parser.add_argument(
        "--k",
        type=int,
        choices=(4, 8, 12, 16, 24),
        default=16,
        help="ForestReg MapCorr top K (default 16). Keep tau at 1 m when changing K.",
    )
    parser.add_argument(
        "--tau",
        type=float,
        choices=(0.5, 0.75, 1.0, 1.25, 1.5),
        default=1.0,
        help="ForestReg FOCS distance in metres (default 1). Keep K at 16 when changing tau.",
    )
    args = parser.parse_args()
    if args.k != 16 and args.tau != 1.0:
        parser.error("The archived experiments varied only one parameter at a time.")
    dest = args.out.resolve() / args.dataset
    if (args.k, args.tau) != (16, 1.0):
        if args.dataset != "forestreg":
            parser.error("The sensitivity study covers ForestReg only.")
        dest = dest / f"K{args.k}_tau{args.tau:.2f}"
    cases = list(forest if args.dataset == "forestreg" else motions)
    if args.case:
        cases = [c for c in cases if c == args.case or c.startswith(args.case + "/")]
        if not cases:
            parser.error("Unknown test case")
    if not (ROOT / "inputs" / args.dataset).is_dir():
        parser.error("Extract FSGC-Reg-inputs.zip alongside the code first.")
    batch(cases, dest, args.k, args.tau)
