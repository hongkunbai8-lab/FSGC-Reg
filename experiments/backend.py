"""Archived structural-point ablation backend. Keep separate from the main pipeline."""

from pipeline import (
    TransformCandidate,
    TrunkCenterSet,
    candidate_prior_penalty,
    center_xy_by_target,
    estimate_ground_z_offset,
    estimate_normals,
    extract_trunk_centers,
    fine_quality_bonus,
    fine_quality_penalty,
    forest_overlap_consistency_score,
    grid_corr_candidates_for_yaw,
    log,
    make_pcd,
    save_points,
    voxel_downsample_np,
    world_from_centered,
    yaw_transform,
)

ABLATION_VARIANTS = {"wo_mapcorr", "wo_focs", "wo_suw_gicp"}


def extract_stable_structures(points, cfg, log_path, name, **kwargs):
    fn = {
        "edgeconv_b": edge_extract,
        "none": random_extract,
        "csf_geometry": csf_extract,
        "lfa_both": lfa_extract,
    }[cfg.selector]
    return fn(points, cfg, log_path, name, **kwargs)


import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


@dataclass
class Config:
    structure_voxel: float = 0.35
    refine_voxels: Tuple[float, ...] = (0.6, 0.3, 0.15)
    refine_dists: Tuple[float, ...] = (1.2, 0.6, 0.25)
    refine_iters: Tuple[int, ...] = (60, 40, 30)
    local_radius: float = 0.8
    local_max_nn: int = 40
    ground_z_max: float = 0.6
    trunk_z_min: float = 1.0
    trunk_z_max: float = 4.0
    canopy_z_min: float = 6.0
    min_structure_score: float = 0.35
    min_trunk_score: float = 0.45
    max_structure_points: int = 180000
    trunk_cluster_eps: float = 1.2
    trunk_cluster_min_points: int = 20
    min_trunk_height_span: float = 0.8
    max_trunks: int = 120
    relation_knn: int = 5
    min_compatible_matches: int = 3
    enable_mapcorr: bool = True
    mapcorr_voxel: float = 1.5
    mapcorr_yaw_step_deg: float = 5.0
    mapcorr_yaw_diversity_deg: float = 25.0
    mapcorr_topk: int = 16
    mapcorr_translation_topn: int = 2
    mapcorr_max_points: int = 2000
    mapcorr_max_grid: int = 420
    mapcorr_weak_trunk_shift_m: float = 6.0
    focs_eval_voxel: float = 0.5
    focs_dist: float = 1.0
    focs_min_stable_fit: float = 0.2
    focs_min_ground_fit: float = 0.2
    focs_max_ground_rmse: float = 2.5
    focs_max_pitch_roll_deg: float = 8.0
    pilot_voxel: float = 0.8
    pilot_dist: float = 1.8
    pilot_iters: int = 20
    final_candidate_topk: int = 16
    final_min_mid_scale_fitness: float = 0.45
    final_min_last_scale_fitness: float = 0.12
    final_max_last_scale_rmse: float = 0.35
    stable_max_refine_points: int = 180000
    random_seed: int = 42
    selector: str = "lfa_both"
    selection_dir: str = "."
    ablation_mode: str = "full"
    enable_focs: bool = True
    enable_suw_gicp: bool = True


@dataclass
class StructuralUnits:
    points: np.ndarray
    structure_score: np.ndarray
    trunk_score: np.ndarray
    ground_score: np.ndarray
    canopy_penalty: np.ndarray
    normals: np.ndarray
    eigvals: np.ndarray
    trunk_mask: np.ndarray
    ground_mask: np.ndarray


def apply_ablation_mode(cfg: Config, ablation_mode: str) -> Config:
    if ablation_mode not in ABLATION_VARIANTS:
        raise ValueError(f"Unknown ablation mode: {ablation_mode}")
    cfg.ablation_mode = ablation_mode
    cfg.enable_mapcorr = cfg.enable_mapcorr and ablation_mode != "wo_mapcorr"
    cfg.enable_focs = ablation_mode != "wo_focs"
    cfg.enable_suw_gicp = ablation_mode != "wo_suw_gicp"
    return cfg


def compute_local_pca(
    points: np.ndarray, radius: float, max_nn: int
) -> Tuple[np.ndarray, np.ndarray]:
    tree = cKDTree(points)
    normals = np.zeros_like(points)
    eigvals = np.zeros((len(points), 3), dtype=np.float64)
    for i, p in enumerate(points):
        idx = tree.query_ball_point(p, radius)
        if len(idx) > max_nn:
            (_, nn) = tree.query(p, k=max_nn)
            idx = np.atleast_1d(nn).tolist()
        if len(idx) < 5:
            normals[i] = np.array([0.0, 0.0, 1.0])
            eigvals[i] = np.array([1.0, 0.0, 0.0])
            continue
        q = points[idx]
        cov = np.cov((q - q.mean(axis=0)).T)
        (vals, vecs) = np.linalg.eigh(cov)
        order = np.argsort(vals)[::-1]
        vals = np.maximum(vals[order], 0.0)
        normal = vecs[:, order[-1]]
        if normal[2] < 0:
            normal = -normal
        normals[i] = normal
        eigvals[i] = vals
    return (normals, eigvals)


def sigmoid_interval(
    z: np.ndarray, z_min: float, z_max: float, softness: float = 0.25
) -> np.ndarray:
    left = 1.0 / (1.0 + np.exp(-(z - z_min) / max(softness, 1e-06)))
    right = 1.0 / (1.0 + np.exp((z - z_max) / max(softness, 1e-06)))
    return left * right


def local_shape_features(normals, eigvals):
    (l1, l2, l3) = eigvals.T
    scale = np.maximum(l1, 1e-12)
    return np.column_stack(
        (
            np.abs(normals[:, 2]),
            (l1 - l2) / scale,
            (l2 - l3) / scale,
            l3 / np.maximum(l1 + l2 + l3, 1e-12),
        )
    )


def rule_shape_scores(features):
    (normal_z, linearity, planarity, variation) = features.T
    cylindricality = np.clip(0.55 * linearity + 0.45 * (1 - variation), 0, 1)
    trunk = 0.55 * (1 - normal_z) + 0.45 * cylindricality
    ground = 0.6 * normal_z + 0.4 * planarity
    return np.column_stack((trunk, ground))


def geometry_components(pts, cfg):
    (normals, eigvals) = compute_local_pca(pts, cfg.local_radius, cfg.local_max_nn)
    (trunk_shape, ground_shape) = rule_shape_scores(local_shape_features(normals, eigvals)).T
    z = pts[:, 2]
    trunk_score = sigmoid_interval(z, cfg.trunk_z_min, cfg.trunk_z_max) * trunk_shape
    ground_score = ground_shape / (1.0 + np.exp((z - cfg.ground_z_max) / 0.2))
    return (normals, eigvals, trunk_score, ground_score)


def sample_refine_points(points: np.ndarray, max_pts: int, seed: int) -> np.ndarray:
    """Keep all points below the cap; otherwise sample uniformly without replacement."""
    if len(points) <= max_pts:
        return points
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(points), max_pts, replace=False)
    return points[idx]


def run_mapcorr_coarse(
    src_units: StructuralUnits,
    tgt_units: StructuralUnits,
    src_trunks: TrunkCenterSet,
    tgt_trunks: TrunkCenterSet,
    cfg: Config,
    log_path: Optional[str],
) -> List[TransformCandidate]:
    if not cfg.enable_mapcorr:
        return []
    sample_sets: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    trunk_support = min(len(src_trunks.centers), len(tgt_trunks.centers))
    (src_s, tgt_s) = (src_units.map_points, tgt_units.map_points)
    (src_sw, tgt_sw) = (np.ones(len(src_s)), np.ones(len(tgt_s)))
    if len(src_s) >= 1000 and len(tgt_s) >= 1000:
        sample_sets.append(("mapcorr", src_s, src_sw, tgt_s, tgt_sw))
    if not sample_sets:
        log(f"[MAPCORR] skipped: no usable samples", log_path)
        return []
    yaw_values = np.arange(-180.0, 180.0, max(cfg.mapcorr_yaw_step_deg, 1.0), dtype=np.float64)
    z_offset = estimate_ground_z_offset(src_units, tgt_units)
    raw = []
    for source_name, src_pts, src_w, tgt_pts, tgt_w in sample_sets:
        tgt_xy = tgt_pts[:, :2]
        source_raw = []
        for yaw in yaw_values:
            theta = math.radians(float(yaw))
            (c, s) = (math.cos(theta), math.sin(theta))
            R2 = np.array([[c, -s], [s, c]], dtype=np.float64)
            src_xy_rot = (R2 @ src_pts[:, :2].T).T
            for corr_score, t_xy in grid_corr_candidates_for_yaw(
                src_xy_rot, src_w, tgt_xy, tgt_w, cfg.mapcorr_voxel, cfg
            ):
                source_raw.append((corr_score, float(yaw), t_xy, source_name))
        source_raw.sort(key=lambda x: x[0], reverse=True)
        raw.extend(source_raw)
        if source_raw:
            log(
                f"[{source_name.upper()}] best_yaw={source_raw[0][1]:.1f}, best_corr={source_raw[0][0]:.4f}",
                log_path,
            )
    raw.sort(key=lambda x: x[0], reverse=True)
    bases = []
    seen = []
    for score, yaw, t_xy, source_name in raw:
        duplicate = False
        for old_source, old_yaw, old_t in seen:
            yaw_delta = abs((yaw - old_yaw + 180.0) % 360.0 - 180.0)
            if (
                source_name == old_source
                and yaw_delta < cfg.mapcorr_yaw_diversity_deg
                and (float(np.linalg.norm(t_xy - old_t)) < cfg.mapcorr_voxel * 3.0)
            ):
                duplicate = True
                break
        if duplicate:
            continue
        bases.append((score, yaw, t_xy, source_name))
        seen.append((source_name, yaw, t_xy))
        if len(bases) >= cfg.mapcorr_topk:
            break
    shift_offsets = [np.array([0.0, 0.0], dtype=np.float64)]
    if trunk_support < cfg.min_compatible_matches and cfg.mapcorr_weak_trunk_shift_m > 0:
        m = float(cfg.mapcorr_weak_trunk_shift_m)
        shift_offsets.extend(
            [
                np.array([0.0, m], dtype=np.float64),
                np.array([0.0, -m], dtype=np.float64),
                np.array([-0.5 * m, m], dtype=np.float64),
                np.array([0.5 * m, m], dtype=np.float64),
            ]
        )
    candidates = []
    for base_id, (score, yaw, t_xy, source_name) in enumerate(bases):
        for shift_id, offset in enumerate(shift_offsets):
            t_expanded = t_xy + offset
            suffix = "" if shift_id == 0 else f"_shift{shift_id}"
            T = yaw_transform(yaw, [float(t_expanded[0]), float(t_expanded[1]), z_offset])
            stats = {
                "fallback": source_name,
                "base_id": int(base_id),
                "shift_id": int(shift_id),
                "yaw_deg": float(yaw),
                "translation_xy": [float(t_expanded[0]), float(t_expanded[1])],
                "base_translation_xy": [float(t_xy[0]), float(t_xy[1])],
                "shift_xy": [float(offset[0]), float(offset[1])],
                "z_offset": float(z_offset),
                "corr_score": float(score),
                "weak_trunk_shift_enabled": bool(len(shift_offsets) > 1),
            }
            candidates.append(
                TransformCandidate(
                    name=f"{source_name}_{base_id}{suffix}", transform=T, stats=stats
                )
            )
    if candidates:
        best = candidates[0].stats
        log(
            f"[MAPCORR] bases={len(bases)}, candidates={len(candidates)}, weak_shift={len(shift_offsets) > 1}, best_yaw={best['yaw_deg']:.1f}, best_corr={best['corr_score']:.4f}, best_t=({best['translation_xy'][0]:.2f}, {best['translation_xy'][1]:.2f})",
            log_path,
        )
    else:
        log("[MAPCORR] no candidates", log_path)
    return candidates


def prepare_refine_cloud(
    units: StructuralUnits, voxel: float, cfg: Config, seed: int
) -> o3d.geometry.PointCloud:
    pts = sample_refine_points(units.points, cfg.stable_max_refine_points, seed)
    pts = voxel_downsample_np(pts, voxel)
    pcd = make_pcd(pts)
    estimate_normals(pcd, radius=max(voxel * 2.5, 0.3), max_nn=50)
    return pcd


def pilot_refine_candidate(
    src_units: StructuralUnits,
    tgt_units: StructuralUnits,
    T_init: np.ndarray,
    cfg: Config,
    log_path: Optional[str],
    name: str,
) -> Tuple[np.ndarray, Dict]:
    src = prepare_refine_cloud(src_units, cfg.pilot_voxel, cfg, cfg.random_seed + 501)
    tgt = prepare_refine_cloud(tgt_units, cfg.pilot_voxel, cfg, cfg.random_seed + 502)
    stats = {
        "enabled": True,
        "voxel": float(cfg.pilot_voxel),
        "max_corr_dist": float(cfg.pilot_dist),
        "max_iter": int(cfg.pilot_iters),
        "num_src": int(len(src.points)),
        "num_tgt": int(len(tgt.points)),
    }
    if len(src.points) < 1000 or len(tgt.points) < 1000:
        stats["skipped"] = True
        return (T_init.copy(), stats)
    result = o3d.pipelines.registration.registration_generalized_icp(
        src,
        tgt,
        cfg.pilot_dist,
        T_init,
        o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=cfg.pilot_iters),
    )
    stats.update(
        {
            "skipped": False,
            "fitness": float(result.fitness),
            "inlier_rmse": float(result.inlier_rmse),
        }
    )
    log(f"[PILOT] {name}: fitness={result.fitness:.4f}, rmse={result.inlier_rmse:.4f}", log_path)
    return (np.asarray(result.transformation, dtype=np.float64), stats)


def simple_candidate_raw_metric(name: str, stats: Dict) -> Tuple[float, str, bool]:
    if name.startswith("mapcorr"):
        return (float(stats.get("corr_score", 0.0)), "corr_score", True)
    return (0.0, "unknown", True)


def rank_candidates_without_focs(
    coarse_candidates: List[TransformCandidate], log_path: Optional[str]
) -> List[Tuple[float, str, np.ndarray, Dict, Dict]]:
    raw_rows = []
    for cand in coarse_candidates:
        (raw_value, metric_name, higher_is_better) = simple_candidate_raw_metric(
            cand.name, cand.stats
        )
        raw_rows.append((cand, float(raw_value), metric_name, higher_is_better))
    finite_values = [v for (_, v, _, _) in raw_rows if np.isfinite(v)]
    v_min = min(finite_values) if finite_values else 0.0
    v_max = max(finite_values) if finite_values else 1.0
    denom = max(v_max - v_min, 1e-12)
    scored = []
    for cand, raw_value, metric_name, higher_is_better in raw_rows:
        norm = (raw_value - v_min) / denom if np.isfinite(raw_value) else 0.0
        stats = dict(cand.stats)
        stats["candidate_name"] = cand.name
        stats["simple_metric"] = metric_name
        stats["simple_raw_value"] = float(raw_value)
        stats["simple_higher_is_better"] = bool(higher_is_better)
        stats["simple_normalized_score"] = float(norm)
        focs_placeholder = {
            "score": float(norm),
            "rank_score": float(norm),
            "failed": False,
            "failed_reasons": [],
            "reasonability": {},
            "support_mode": "focs_disabled",
            "trunk_support": 0,
            "weights": {},
            "stable_fit": 0.0,
            "stable_rmse": 0.0,
            "trunk_fit": 0.0,
            "trunk_rmse": 0.0,
            "ground_fit": 0.0,
            "ground_rmse": 0.0,
            "relation_score": 0.0,
            "canopy_conflict": 0.0,
        }
        scored.append((float(norm), cand.name, cand.transform, stats, focs_placeholder))
        log(
            f"[NO-FOCS] {cand.name}: metric={metric_name}, raw={raw_value:.6f}, normalized={norm:.4f}",
            log_path,
        )
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def multiscale_gicp(
    src_units: StructuralUnits,
    tgt_units: StructuralUnits,
    T_init: np.ndarray,
    cfg: Config,
    log_path: Optional[str],
) -> Tuple[np.ndarray, Dict]:
    T = T_init.copy()
    scales = []
    last_result = None
    for level, (voxel, dist, max_iter) in enumerate(
        zip(cfg.refine_voxels, cfg.refine_dists, cfg.refine_iters), start=1
    ):
        src = prepare_refine_cloud(src_units, voxel, cfg, cfg.random_seed + 100 + level)
        tgt = prepare_refine_cloud(tgt_units, voxel, cfg, cfg.random_seed + 200 + level)
        if len(src.points) < 1000 or len(tgt.points) < 1000:
            log(
                f"[GICP:L{level}] skipped: src={len(src.points):,}, tgt={len(tgt.points):,}",
                log_path,
            )
            continue
        result = o3d.pipelines.registration.registration_generalized_icp(
            src,
            tgt,
            dist,
            T,
            o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iter),
        )
        T = np.asarray(result.transformation, dtype=np.float64)
        last_result = result
        scales.append(
            {
                "level": int(level),
                "voxel": float(voxel),
                "max_corr_dist": float(dist),
                "max_iter": int(max_iter),
                "num_src": int(len(src.points)),
                "num_tgt": int(len(tgt.points)),
                "fitness": float(result.fitness),
                "inlier_rmse": float(result.inlier_rmse),
            }
        )
        log(
            f"[GICP:L{level}] voxel={voxel:.2f}, src={len(src.points):,}, tgt={len(tgt.points):,}, fitness={result.fitness:.4f}, rmse={result.inlier_rmse:.4f}",
            log_path,
        )
    return (
        T,
        {
            "enabled": True,
            "num_scales": len(scales),
            "scales": scales,
            "has_result": last_result is not None,
        },
    )


def run_pipeline(
    src_points: np.ndarray, tgt_points: np.ndarray, cfg: Config, out_dir: str, log_path: str
) -> Tuple[np.ndarray, Dict]:
    t_all = time.time()
    (src_c, tgt_c, T_shift, target_centroid) = center_xy_by_target(src_points, tgt_points)
    log(
        f"[CENTER] target XY centroid=({target_centroid[0]:.3f}, {target_centroid[1]:.3f}), keep Z",
        log_path,
    )
    src_units = extract_stable_structures(
        src_c,
        cfg,
        log_path,
        "TLS/source",
    )
    tgt_units = extract_stable_structures(
        tgt_c,
        cfg,
        log_path,
        "ULS/target",
    )
    src_trunks = extract_trunk_centers(src_units, cfg, log_path, "TLS/source")
    tgt_trunks = extract_trunk_centers(tgt_units, cfg, log_path, "ULS/target")
    save_points(os.path.join(out_dir, "stable_structure_tls.ply"), src_units.points)
    save_points(os.path.join(out_dir, "stable_structure_uls.ply"), tgt_units.points)
    np.savetxt(os.path.join(out_dir, "trunk_centers_tls.txt"), src_trunks.centers, fmt="%.6f")
    np.savetxt(os.path.join(out_dir, "trunk_centers_uls.txt"), tgt_trunks.centers, fmt="%.6f")
    coarse_candidates: List[TransformCandidate] = []
    mapcorr_candidates = run_mapcorr_coarse(
        src_units,
        tgt_units,
        src_trunks,
        tgt_trunks,
        cfg,
        log_path,
    )
    coarse_candidates.extend(mapcorr_candidates)
    if cfg.ablation_mode == "wo_mapcorr" and (not cfg.enable_mapcorr):
        coarse_candidates.append(
            TransformCandidate("identity", np.eye(4), {"fallback": "identity"})
        )
        log("[NO-MAPCORR] Fixed identity initialization", log_path)
    if not coarse_candidates:
        raise RuntimeError("No valid coarse transform was produced.")
    if cfg.enable_focs:
        scored = []
        for cand in coarse_candidates:
            init_focs = forest_overlap_consistency_score(
                cand.transform,
                src_units,
                tgt_units,
                src_trunks,
                tgt_trunks,
                cfg,
            )
            (T_pilot, pilot_stats) = pilot_refine_candidate(
                src_units, tgt_units, cand.transform, cfg, log_path, cand.name
            )
            pilot_focs = forest_overlap_consistency_score(
                T_pilot, src_units, tgt_units, src_trunks, tgt_trunks, cfg
            )
            if pilot_focs["rank_score"] >= init_focs["rank_score"]:
                T_rank = T_pilot
                focs = pilot_focs
                used_pilot = True
            else:
                T_rank = cand.transform
                focs = init_focs
                used_pilot = False
            cand_stats = dict(cand.stats)
            cand_stats["initial_focs"] = init_focs
            cand_stats["pilot_stats"] = pilot_stats
            cand_stats["used_pilot_for_ranking"] = bool(used_pilot)
            cand_stats["candidate_name"] = cand.name
            (prior_penalty, prior_reasons) = candidate_prior_penalty(cand.name, cand_stats, cfg)
            cand_stats["prior_penalty"] = float(prior_penalty)
            cand_stats["prior_reasons"] = prior_reasons
            rank_score = focs["rank_score"]
            rank_score_adjusted = rank_score - prior_penalty
            hard_fail = any(
                (
                    r
                    in {
                        "low_stable_overlap",
                        "low_ground_overlap",
                        "large_ground_rmse",
                        "no_stable_inliers",
                    }
                    for r in focs["failed_reasons"]
                )
            )
            sort_key = rank_score_adjusted - (0.6 if hard_fail else 0.0)
            scored.append((sort_key, cand.name, T_rank, cand_stats, focs))
            log(
                f"[FOCS] {cand.name}: rank={rank_score:.4f}, adj={rank_score_adjusted:.4f}, failed={focs['failed']}, reasons={(','.join(focs['failed_reasons']) if focs['failed_reasons'] else 'none')}, prior={(','.join(prior_reasons) if prior_reasons else 'none')}, stable_fit={focs['stable_fit']:.4f}, ground_fit={focs['ground_fit']:.4f}, ground_rmse={focs['ground_rmse']:.4f}, trunk_fit={focs['trunk_fit']:.4f}",
                log_path,
            )
        scored.sort(key=lambda x: x[0], reverse=True)
    else:
        log("[FOCS] skipped by ablation switch; using source-native candidate metrics", log_path)
        scored = rank_candidates_without_focs(coarse_candidates, log_path)
    candidate_rankings = [
        {
            "name": name,
            "sort_key": float(sort_key),
            "rank_score": float(focs["rank_score"]),
            "prior_penalty": float(stats.get("prior_penalty", 0.0)),
            "prior_reasons": stats.get("prior_reasons", []),
            "failed": bool(focs["failed"]),
            "failed_reasons": focs["failed_reasons"],
            "stable_fit": float(focs["stable_fit"]),
            "ground_fit": float(focs["ground_fit"]),
            "ground_rmse": float(focs["ground_rmse"]),
            "trunk_fit": float(focs["trunk_fit"]),
            "relation_score": float(focs["relation_score"]),
        }
        for (sort_key, name, _, stats, focs) in scored
    ]
    final_trials = []
    top_scored = scored[: max(1, min(cfg.final_candidate_topk, len(scored)))]
    if not cfg.enable_suw_gicp:
        top_scored = top_scored[:1]
    for sort_key, name, T_candidate, stats, focs in top_scored:
        log(f"[FINAL-TRY] {name}: pre_sort={sort_key:.4f}", log_path)
        if cfg.enable_suw_gicp:
            (T_trial_fine, trial_fine_stats) = multiscale_gicp(
                src_units, tgt_units, T_candidate, cfg, log_path
            )
        else:
            T_trial_fine = T_candidate.copy()
            trial_fine_stats = {
                "enabled": False,
                "reason": "disabled_by_ablation",
                "num_scales": 0,
                "scales": [],
                "has_result": False,
            }
            log(f"[GICP] skipped by ablation switch for {name}", log_path)
        if cfg.enable_focs:
            final_focs = forest_overlap_consistency_score(
                T_trial_fine, src_units, tgt_units, src_trunks, tgt_trunks, cfg
            )
            (fine_penalty, fine_reasons) = (
                fine_quality_penalty(trial_fine_stats, cfg) if cfg.enable_suw_gicp else (0.0, [])
            )
            quality_bonus = (
                fine_quality_bonus(trial_fine_stats)
                if cfg.enable_suw_gicp
                else {"bonus": 0.0, "mid_fitness": 0.0, "last_fitness": 0.0}
            )
        else:
            final_focs = dict(focs)
            (fine_penalty, fine_reasons) = (
                fine_quality_penalty(trial_fine_stats, cfg) if cfg.enable_suw_gicp else (0.0, [])
            )
            quality_bonus = (
                fine_quality_bonus(trial_fine_stats)
                if cfg.enable_suw_gicp
                else {"bonus": 0.0, "mid_fitness": 0.0, "last_fitness": 0.0}
            )
        final_focs["fine_penalty"] = float(fine_penalty)
        final_focs["fine_reasons"] = fine_reasons
        final_focs["fine_quality_bonus"] = quality_bonus
        final_focs["final_failed"] = bool(final_focs["failed"] or fine_reasons)
        final_sort = final_focs["rank_score"] - fine_penalty + quality_bonus["bonus"]
        if cfg.enable_focs and final_focs["failed"]:
            final_sort -= 1.0
        final_trials.append(
            {
                "sort_key": float(final_sort),
                "name": name,
                "coarse_transform": T_candidate,
                "fine_transform": T_trial_fine,
                "coarse_stats": stats,
                "coarse_focs": focs,
                "fine_stats": trial_fine_stats,
                "final_focs": final_focs,
            }
        )
        log(
            f"[FINAL-FOCS] {name}: rank={final_focs['rank_score']:.4f}, final_sort={final_sort:.4f}, failed={final_focs['final_failed']}, reasons={(','.join(final_focs['failed_reasons'] + fine_reasons) if final_focs['failed_reasons'] or fine_reasons else 'none')}, stable_fit={final_focs['stable_fit']:.4f}, ground_fit={final_focs['ground_fit']:.4f}, trunk_fit={final_focs['trunk_fit']:.4f}, fine_bonus={quality_bonus['bonus']:.4f}",
            log_path,
        )
    final_trials.sort(key=lambda x: x["sort_key"], reverse=True)
    best_trial = final_trials[0]
    best_score = best_trial["sort_key"]
    coarse_name = best_trial["name"]
    T_coarse_center = best_trial["coarse_transform"]
    T_fine_center = best_trial["fine_transform"]
    coarse_stats = best_trial["coarse_stats"]
    coarse_focs = best_trial["coarse_focs"]
    fine_stats = best_trial["fine_stats"]
    final_candidate_rankings = [
        {
            "name": item["name"],
            "sort_key": float(item["sort_key"]),
            "rank_score": float(item["final_focs"]["rank_score"]),
            "fine_penalty": float(item["final_focs"].get("fine_penalty", 0.0)),
            "fine_quality_bonus": item["final_focs"].get("fine_quality_bonus", {}),
            "fine_reasons": item["final_focs"].get("fine_reasons", []),
            "failed": bool(item["final_focs"].get("final_failed", item["final_focs"]["failed"])),
            "failed_reasons": item["final_focs"]["failed_reasons"]
            + item["final_focs"].get("fine_reasons", []),
            "stable_fit": float(item["final_focs"]["stable_fit"]),
            "ground_fit": float(item["final_focs"]["ground_fit"]),
            "ground_rmse": float(item["final_focs"]["ground_rmse"]),
            "trunk_fit": float(item["final_focs"]["trunk_fit"]),
            "relation_score": float(item["final_focs"]["relation_score"]),
        }
        for item in final_trials
    ]
    T_coarse_world = world_from_centered(T_coarse_center, T_shift)
    T_final_world = world_from_centered(T_fine_center, T_shift)
    summary = {
        "method": "FSGC-Reg ablation",
        "target_centroid_xyz": target_centroid.tolist(),
        "selected_coarse_method": coarse_name,
        "coarse_focs_score": float(best_score),
        "candidate_rankings": candidate_rankings,
        "final_candidate_rankings": final_candidate_rankings,
        "mapcorr_stats": [cand.stats for cand in mapcorr_candidates],
        "selected_coarse_stats": coarse_stats,
        "coarse_focs": coarse_focs,
        "fine_stats": fine_stats,
        "selected_final_failed": bool(best_trial["final_focs"].get("final_failed", False)),
        "selected_final_failed_reasons": best_trial["final_focs"].get("failed_reasons", [])
        + best_trial["final_focs"].get("fine_reasons", []),
        "num_src_units": int(len(src_units.points)),
        "num_tgt_units": int(len(tgt_units.points)),
        "num_src_trunks": int(len(src_trunks.centers)),
        "num_tgt_trunks": int(len(tgt_trunks.centers)),
        "runtime_sec": float(time.time() - t_all),
    }
    return (T_final_world, {"summary": summary, "coarse_transform_world": T_coarse_world})


def lfa_extract(
    points: np.ndarray,
    cfg: Config,
    log_path: Optional[str],
    name: str,
) -> StructuralUnits:
    t0 = time.time()
    pts = voxel_downsample_np(points, cfg.structure_voxel)
    if len(pts) > cfg.max_structure_points:
        rng = np.random.default_rng(cfg.random_seed)
        idx = rng.choice(len(pts), cfg.max_structure_points, replace=False)
        pts = pts[idx]
    from frontend import predict, select_indices
    from pathlib import Path

    canopy_penalty = 1.0 / (1.0 + np.exp(-(pts[:, 2] - cfg.canopy_z_min) / 0.35))
    checkpoint = Path(__file__).resolve().parents[1] / "models" / "frontend.npz"
    probs = predict(pts, checkpoint)
    classes = probs.argmax(axis=1)
    (trunk_score, ground_score) = probs[:, :2].T
    trunk_mask = classes == 0
    ground_mask = classes == 1
    keep = trunk_mask | ground_mask
    structure_score = trunk_score + ground_score
    ids = select_indices(pts, classes, trunk_score, ground_score, cfg.mapcorr_max_points)
    np.savez(
        Path(cfg.selection_dir) / (name.split("/")[0] + "_selection.npz"),
        points=pts,
        selected=ids,
        selected_class=classes[ids] + 1,
        trunk_score=trunk_score,
        ground_score=ground_score,
    )
    selected = pts[ids]
    normals = eigvals = np.zeros_like(pts)
    if np.count_nonzero(keep) < 1000:
        keep = np.ones(len(pts), dtype=bool)
    units = StructuralUnits(
        points=pts[keep],
        structure_score=structure_score[keep],
        trunk_score=trunk_score[keep],
        ground_score=ground_score[keep],
        canopy_penalty=canopy_penalty[keep],
        normals=normals[keep],
        eigvals=eigvals[keep],
        trunk_mask=trunk_mask[keep],
        ground_mask=ground_mask[keep],
    )
    units.map_points = selected
    log(
        f"[FRONTEND] {name}: raw={len(points):,}, units={len(units.points):,}, trunk={int(units.trunk_mask.sum()):,}, ground={int(units.ground_mask.sum()):,}, time={time.time() - t0:.1f}s",
        log_path,
    )
    return units


def random_extract(
    points: np.ndarray,
    cfg: Config,
    log_path: Optional[str],
    name: str,
) -> StructuralUnits:
    t0 = time.time()
    pts = voxel_downsample_np(points, cfg.structure_voxel)
    if len(pts) > cfg.max_structure_points:
        rng = np.random.default_rng(cfg.random_seed)
        idx = rng.choice(len(pts), cfg.max_structure_points, replace=False)
        pts = pts[idx]
    trunk_mask = np.zeros(len(pts), dtype=bool)
    ground_mask = np.zeros(len(pts), dtype=bool)
    units = StructuralUnits(
        points=pts,
        structure_score=np.ones(len(pts), dtype=np.float64),
        trunk_score=trunk_mask.astype(np.float64),
        ground_score=ground_mask.astype(np.float64),
        canopy_penalty=np.zeros(len(pts), dtype=np.float64),
        normals=np.zeros((len(pts), 3), dtype=np.float64),
        eigvals=np.zeros((len(pts), 3), dtype=np.float64),
        trunk_mask=trunk_mask,
        ground_mask=ground_mask,
    )
    seed = {"TLS/source": cfg.random_seed, "ULS/target": cfg.random_seed + 1}[name]
    rng = np.random.default_rng(seed)
    indices = np.arange(len(pts))
    if len(pts) > cfg.mapcorr_max_points:
        indices = np.sort(rng.choice(len(pts), cfg.mapcorr_max_points, replace=False))
    units.map_points = pts[indices]
    np.save(os.path.join(cfg.selection_dir, name.split("/")[0] + "_map_indices.npy"), indices)
    log(
        f"[NO-FRONTEND] {name}: raw={len(points):,}, voxel_units={len(units.points):,}, map={len(indices)}, trunk={int(units.trunk_mask.sum()):,}, ground={int(units.ground_mask.sum()):,}, time={time.time() - t0:.1f}s",
        log_path,
    )
    return units


def csf_extract(
    points: np.ndarray,
    cfg: Config,
    log_path: Optional[str],
    name: str,
) -> StructuralUnits:
    t0 = time.time()
    pts = voxel_downsample_np(points, cfg.structure_voxel)
    if len(pts) > cfg.max_structure_points:
        rng = np.random.default_rng(cfg.random_seed)
        idx = rng.choice(len(pts), cfg.max_structure_points, replace=False)
        pts = pts[idx]
    (normals, eigvals, trunk_score, ground_score) = geometry_components(pts, cfg)
    canopy_penalty = 1.0 / (1.0 + np.exp(-(pts[:, 2] - cfg.canopy_z_min) / 0.35))
    structure_score = np.clip(
        0.55 * trunk_score + 0.35 * ground_score + 0.1 * (1.0 - canopy_penalty), 0.0, 1.0
    )
    trunk_mask = trunk_score >= cfg.min_trunk_score
    ground_mask = ground_score >= max(0.4, cfg.min_structure_score)
    from csf_frontend import select_points

    selected = select_points(pts, trunk_mask, cfg, name)
    keep = (structure_score >= cfg.min_structure_score) | trunk_mask | ground_mask
    if np.count_nonzero(keep) < 1000:
        keep = np.ones(len(pts), dtype=bool)
    units = StructuralUnits(
        points=pts[keep],
        structure_score=structure_score[keep],
        trunk_score=trunk_score[keep],
        ground_score=ground_score[keep],
        canopy_penalty=canopy_penalty[keep],
        normals=normals[keep],
        eigvals=eigvals[keep],
        trunk_mask=trunk_mask[keep],
        ground_mask=ground_mask[keep],
    )
    units.map_points = selected
    log(
        f"[FRONTEND] {name}: raw={len(points):,}, units={len(units.points):,}, trunk={int(units.trunk_mask.sum()):,}, ground={int(units.ground_mask.sum()):,}, time={time.time() - t0:.1f}s",
        log_path,
    )
    return units


def edge_extract(
    points: np.ndarray,
    cfg: Config,
    log_path: Optional[str],
    name: str,
) -> StructuralUnits:
    t0 = time.time()
    pts = voxel_downsample_np(points, cfg.structure_voxel)
    if len(pts) > cfg.max_structure_points:
        rng = np.random.default_rng(cfg.random_seed)
        idx = rng.choice(len(pts), cfg.max_structure_points, replace=False)
        pts = pts[idx]
    from edge_frontend import predict, select_points
    from pathlib import Path

    canopy_penalty = 1.0 / (1.0 + np.exp(-(pts[:, 2] - cfg.canopy_z_min) / 0.35))
    checkpoint = Path(__file__).resolve().parents[1] / "models" / "edgeconv.pt"
    probs = predict(pts, checkpoint)
    classes = probs.argmax(axis=1)
    (trunk_score, ground_score) = probs[:, :2].T
    trunk_mask = classes == 0
    ground_mask = classes == 1
    keep = trunk_mask | ground_mask
    structure_score = trunk_score + ground_score
    selected = select_points(
        pts, trunk_mask, ground_mask, trunk_score, ground_score, cfg, name, probs
    )
    normals = eigvals = np.zeros_like(pts)
    if np.count_nonzero(keep) < 1000:
        keep = np.ones(len(pts), dtype=bool)
    units = StructuralUnits(
        points=pts[keep],
        structure_score=structure_score[keep],
        trunk_score=trunk_score[keep],
        ground_score=ground_score[keep],
        canopy_penalty=canopy_penalty[keep],
        normals=normals[keep],
        eigvals=eigvals[keep],
        trunk_mask=trunk_mask[keep],
        ground_mask=ground_mask[keep],
    )
    units.map_points = selected
    log(
        f"[FRONTEND] {name}: raw={len(points):,}, units={len(units.points):,}, trunk={int(units.trunk_mask.sum()):,}, ground={int(units.ground_mask.sum()):,}, time={time.time() - t0:.1f}s",
        log_path,
    )
    return units
