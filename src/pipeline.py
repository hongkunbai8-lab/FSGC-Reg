"""Paper pipeline for TLS-to-ULS registration.

The pilot refines retained structures. Final multiscale Open3D GICP uses
all preclassification voxels within the preprocessing cap. The archived
configuration calls this multiscale path suw_gicp.
"""

from pathlib import Path
from frontend import predict, select_indices
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import open3d as o3d
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree


@dataclass
class Config:
    structure_voxel: float = 0.35
    refine_voxels: Tuple[float, ...] = (0.6, 0.3, 0.15)
    refine_dists: Tuple[float, ...] = (1.2, 0.6, 0.25)
    refine_iters: Tuple[int, ...] = (60, 40, 30)
    canopy_z_min: float = 6.0
    max_structure_points: int = 180000
    trunk_cluster_eps: float = 1.2
    trunk_cluster_min_points: int = 20
    min_trunk_height_span: float = 0.8
    max_trunks: int = 120
    relation_knn: int = 5
    min_compatible_matches: int = 3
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
    trunk_weight: float = 4.0
    ground_weight: float = 2.0
    canopy_weight: float = 0.35
    stable_max_refine_points: int = 180000
    random_seed: int = 42
    variant: str = "A0_FULL"
    enable_focs: bool = True
    refinement_mode: str = "suw_gicp"
    save_intermediate_points: bool = True


@dataclass
class StructuralUnits:
    points: np.ndarray
    weights: np.ndarray
    structure_score: np.ndarray
    trunk_score: np.ndarray
    ground_score: np.ndarray
    canopy_penalty: np.ndarray
    full_points: np.ndarray
    full_weights: np.ndarray
    map_points: np.ndarray
    map_weights: np.ndarray
    trunk_mask: np.ndarray
    ground_mask: np.ndarray


@dataclass
class TrunkCenterSet:
    centers: np.ndarray
    descriptors: np.ndarray
    cluster_sizes: np.ndarray
    height_spans: np.ndarray
    scores: np.ndarray


@dataclass
class TransformCandidate:
    name: str
    transform: np.ndarray
    stats: Dict


def log(msg: str, log_path: Optional[str] = None) -> None:
    print(msg, flush=True)
    if log_path:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(str(msg) + "\n")


def make_pcd(points: np.ndarray) -> o3d.geometry.PointCloud:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    return pcd


def estimate_normals(pcd: o3d.geometry.PointCloud, radius: float, max_nn: int = 80) -> None:
    if len(pcd.points) == 0:
        return
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn))
    pcd.normalize_normals()


def pcd_points(pcd: o3d.geometry.PointCloud) -> np.ndarray:
    return np.asarray(pcd.points, dtype=np.float64)


def voxel_downsample_np(points: np.ndarray, voxel: float) -> np.ndarray:
    if voxel <= 0:
        return np.asarray(points, dtype=np.float64).copy()
    pcd = make_pcd(points)
    out = pcd.voxel_down_sample(voxel)
    pts = pcd_points(out)
    return pts if len(pts) > 0 else np.asarray(points, dtype=np.float64).copy()


def save_json(path: str, data: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def save_points(path: str, points: np.ndarray, colors: Optional[np.ndarray] = None) -> None:
    pcd = make_pcd(points)
    if colors is not None and len(colors) == len(points):
        pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(path, pcd, compressed=True)


def make_translation(t: Sequence[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = np.asarray(t, dtype=np.float64)
    return T


def center_xy_by_target(
    src: np.ndarray, tgt: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    centroid = tgt.mean(axis=0, dtype=np.float64)
    shift = np.array([-centroid[0], -centroid[1], 0.0], dtype=np.float64)
    T_shift = make_translation(shift)
    src_shift = (
        shift.astype(src.dtype, copy=False) if np.issubdtype(src.dtype, np.floating) else shift
    )
    tgt_shift = (
        shift.astype(tgt.dtype, copy=False) if np.issubdtype(tgt.dtype, np.floating) else shift
    )
    return (src + src_shift, tgt + tgt_shift, T_shift, centroid)


def world_from_centered(T_center: np.ndarray, T_shift: np.ndarray) -> np.ndarray:
    return np.linalg.inv(T_shift) @ T_center @ T_shift


def extract_stable_structures(
    points: np.ndarray, cfg: Config, log_path: Optional[str], name: str
) -> StructuralUnits:
    t0 = time.time()
    pts = voxel_downsample_np(points, cfg.structure_voxel)
    if len(pts) > cfg.max_structure_points:
        rng = np.random.default_rng(cfg.random_seed)
        idx = rng.choice(len(pts), cfg.max_structure_points, replace=False)
        pts = pts[idx]
    model = Path(__file__).resolve().parents[1] / "models" / "frontend.npz"
    probs = predict(pts, model)
    classes = probs.argmax(axis=1)
    (trunk_score, ground_score) = probs[:, :2].T
    structure_score = trunk_score + ground_score
    trunk_mask = classes == 0
    ground_mask = classes == 1
    selected = select_indices(pts, classes, trunk_score, ground_score, cfg.mapcorr_max_points)
    canopy_penalty = 1.0 / (1.0 + np.exp(-(pts[:, 2] - cfg.canopy_z_min) / 0.35))
    map_scores = np.clip(
        0.45 * structure_score + 0.35 * ground_score + 0.2 * trunk_score - 0.15 * canopy_penalty,
        0.02,
        None,
    )
    if log_path:
        np.savez(
            Path(log_path).parent / (name.split("/")[0] + "_selection.npz"),
            selected=selected,
            selected_points=pts[selected],
            map_weights=map_scores[selected],
        )
    weights = np.clip(
        1.0
        + cfg.trunk_weight * trunk_score
        + cfg.ground_weight * ground_score
        - cfg.canopy_weight * canopy_penalty,
        0.05,
        None,
    )
    keep = trunk_mask | ground_mask
    if np.count_nonzero(keep) < 1000:
        keep = np.ones(len(pts), dtype=bool)
    units = StructuralUnits(
        points=pts[keep],
        weights=weights[keep],
        structure_score=structure_score[keep],
        trunk_score=trunk_score[keep],
        ground_score=ground_score[keep],
        canopy_penalty=canopy_penalty[keep],
        full_points=pts,
        full_weights=weights,
        map_points=pts[selected],
        map_weights=map_scores[selected],
        trunk_mask=trunk_mask[keep],
        ground_mask=ground_mask[keep],
    )
    log(
        f"[LFA] {name}: raw={len(points):,}, units={len(units.points):,}, trunk={int(units.trunk_mask.sum()):,}, ground={int(units.ground_mask.sum()):,}, time={time.time() - t0:.1f}s",
        log_path,
    )
    return units


def extract_trunk_centers(
    units: StructuralUnits, cfg: Config, log_path: Optional[str], name: str
) -> TrunkCenterSet:
    trunk_pts = units.points[units.trunk_mask]
    trunk_scores = units.trunk_score[units.trunk_mask]
    if len(trunk_pts) < cfg.trunk_cluster_min_points:
        log(f"[TRUNK] {name}: too few trunk points, centers=0", log_path)
        return TrunkCenterSet(
            np.empty((0, 3)), np.empty((0, 0)), np.empty(0), np.empty(0), np.empty(0)
        )

    def cluster_points(
        pts: np.ndarray, scores_in: np.ndarray, eps: float, min_points: int, min_span: float
    ) -> Tuple[List[np.ndarray], List[int], List[float], List[float]]:
        xy0 = np.c_[pts[:, 0], pts[:, 1], np.zeros(len(pts))]
        xy_pcd = make_pcd(xy0)
        labels = np.asarray(
            xy_pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False)
        )
        out_centers = []
        out_sizes = []
        out_spans = []
        out_scores = []
        for label_id in sorted(set(labels.tolist())):
            if label_id < 0:
                continue
            idx = np.where(labels == label_id)[0]
            if len(idx) < min_points:
                continue
            q = pts[idx]
            span = float(np.percentile(q[:, 2], 95) - np.percentile(q[:, 2], 5))
            if span < min_span:
                continue
            center = np.array(
                [np.median(q[:, 0]), np.median(q[:, 1]), np.median(q[:, 2])], dtype=np.float64
            )
            out_centers.append(center)
            out_sizes.append(len(idx))
            out_spans.append(span)
            out_scores.append(
                float(np.mean(scores_in[idx]) * math.log1p(len(idx)) * min(span, 4.0))
            )
        return (out_centers, out_sizes, out_spans, out_scores)

    (centers, sizes, spans, scores) = cluster_points(
        trunk_pts,
        trunk_scores,
        cfg.trunk_cluster_eps,
        cfg.trunk_cluster_min_points,
        cfg.min_trunk_height_span,
    )
    if not centers:
        relaxed_min_points = max(8, int(math.ceil(0.6 * cfg.trunk_cluster_min_points)))
        relaxed_eps = max(cfg.trunk_cluster_eps, 1.5)
        relaxed_span = max(0.4, 0.5 * cfg.min_trunk_height_span)
        if len(trunk_pts) >= relaxed_min_points:
            (centers, sizes, spans, scores) = cluster_points(
                trunk_pts, trunk_scores, relaxed_eps, relaxed_min_points, relaxed_span
            )
            if centers:
                log(
                    f"[TRUNK] {name}: relaxed low-density clustering used (eps={relaxed_eps:.2f}, min_points={relaxed_min_points}, min_span={relaxed_span:.2f})",
                    log_path,
                )
    if not centers:
        log(f"[TRUNK] {name}: centers=0 after filtering", log_path)
        return TrunkCenterSet(
            np.empty((0, 3)), np.empty((0, 0)), np.empty(0), np.empty(0), np.empty(0)
        )
    centers = np.asarray(centers, dtype=np.float64)
    sizes = np.asarray(sizes, dtype=np.float64)
    spans = np.asarray(spans, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(scores)[::-1][: cfg.max_trunks]
    centers = centers[order]
    sizes = sizes[order]
    spans = spans[order]
    scores = scores[order]
    descriptors = build_trunk_descriptors(centers, sizes, spans, cfg.relation_knn)
    log(f"[TRUNK] {name}: centers={len(centers)}, top_score={float(scores[0]):.3f}", log_path)
    return TrunkCenterSet(centers, descriptors, sizes, spans, scores)


def build_trunk_descriptors(
    centers: np.ndarray, sizes: np.ndarray, spans: np.ndarray, knn: int
) -> np.ndarray:
    if len(centers) == 0:
        return np.empty((0, 0), dtype=np.float64)
    xy = centers[:, :2]
    tree = cKDTree(xy)
    k = min(knn + 1, len(centers))
    (dists, _) = tree.query(xy, k=k)
    dists = np.atleast_2d(dists)
    if dists.shape[1] > 1:
        rel = dists[:, 1:]
    else:
        rel = np.zeros((len(centers), knn))
    if rel.shape[1] < knn:
        pad = (
            np.repeat(rel[:, -1:], knn - rel.shape[1], axis=1)
            if rel.shape[1]
            else np.zeros((len(centers), knn))
        )
        rel = np.hstack([rel, pad])
    rel = rel[:, :knn]
    rel_shape = rel / np.maximum(np.median(rel, axis=1, keepdims=True), 1e-06)
    rel_abs = np.clip(rel / 20.0, 0.0, 2.0)
    desc = np.column_stack(
        [
            rel_shape,
            0.5 * rel_abs,
            np.clip(spans / 4.0, 0.0, 2.0),
            np.clip(np.log1p(sizes) / 10.0, 0.0, 2.0),
            np.clip(centers[:, 2] / 10.0, -2.0, 2.0),
        ]
    )
    return desc


def transform_points(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    return (T[:3, :3] @ points.T).T + T[:3, 3]


def yaw_transform(yaw_deg: float, translation: Sequence[float]) -> np.ndarray:
    theta = math.radians(float(yaw_deg))
    (c, s) = (math.cos(theta), math.sin(theta))
    T = np.eye(4, dtype=np.float64)
    T[0, 0] = c
    T[0, 1] = -s
    T[1, 0] = s
    T[1, 1] = c
    T[:3, 3] = np.asarray(translation, dtype=np.float64)
    return T


def weighted_sample_points(
    points: np.ndarray, weights: np.ndarray, max_pts: int, seed: int
) -> np.ndarray:
    if len(points) <= max_pts:
        return points
    weights = np.asarray(weights, dtype=np.float64)
    weights = np.maximum(weights, 1e-09)
    weights = weights / weights.sum()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(points), max_pts, replace=False, p=weights)
    return points[idx]


def estimate_ground_z_offset(src_units: StructuralUnits, tgt_units: StructuralUnits) -> float:
    src_z = src_units.points[:, 2]
    tgt_z = tgt_units.points[:, 2]
    if len(src_z) >= 100 and len(tgt_z) >= 100:
        src_low = float(np.percentile(src_z, 1.0))
        tgt_low = float(np.percentile(tgt_z, 1.0))
        return tgt_low - src_low
    return float(np.median(tgt_z) - np.median(src_z))


def make_topdown_grid(
    points_xy: np.ndarray,
    weights: np.ndarray,
    origin: np.ndarray,
    shape: Tuple[int, int],
    voxel: float,
) -> np.ndarray:
    ij = np.floor((points_xy - origin[None, :]) / max(voxel, 1e-06)).astype(np.int64)
    cols = ij[:, 0]
    rows = ij[:, 1]
    mask = (rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1])
    grid = np.zeros(shape, dtype=np.float32)
    if np.any(mask):
        np.add.at(grid, (rows[mask], cols[mask]), weights[mask].astype(np.float32))
    grid = np.log1p(grid)
    mean = float(grid.mean())
    std = float(grid.std())
    if std > 1e-06:
        grid = (grid - mean) / std
    else:
        grid = grid - mean
    return grid


def grid_corr_candidates_for_yaw(
    src_xy_rot: np.ndarray,
    src_weights: np.ndarray,
    tgt_xy: np.ndarray,
    tgt_weights: np.ndarray,
    voxel: float,
    cfg: Config,
) -> List[Tuple[float, np.ndarray]]:
    margin = 20.0
    xy_min = np.minimum(src_xy_rot.min(axis=0), tgt_xy.min(axis=0)) - margin
    xy_max = np.maximum(src_xy_rot.max(axis=0), tgt_xy.max(axis=0)) + margin
    extent = np.maximum(xy_max - xy_min, voxel)
    eff_voxel = max(voxel, float(np.max(extent) / max(cfg.mapcorr_max_grid - 2, 1)))
    shape_xy = np.ceil(extent / eff_voxel).astype(int) + 1
    shape = (int(shape_xy[1]), int(shape_xy[0]))
    if shape[0] < 8 or shape[1] < 8:
        return []
    src_grid = make_topdown_grid(src_xy_rot, src_weights, xy_min, shape, eff_voxel)
    tgt_grid = make_topdown_grid(tgt_xy, tgt_weights, xy_min, shape, eff_voxel)
    corr = fftconvolve(tgt_grid, src_grid[::-1, ::-1], mode="same")
    if corr.size == 0 or not np.isfinite(corr).any():
        return []
    flat = corr.ravel()
    topn = min(max(2, int(cfg.mapcorr_translation_topn)), len(flat))
    idx = np.argpartition(flat, -topn)[-topn:]
    center = np.array([(shape[0] - 1) / 2.0, (shape[1] - 1) / 2.0], dtype=np.float64)
    denom = float(np.linalg.norm(src_grid) * np.linalg.norm(tgt_grid) + 1e-09)
    out = []
    for k in idx:
        (row, col) = np.unravel_index(int(k), corr.shape)
        shift_cells = np.array([row, col], dtype=np.float64) - center
        translation_xy = np.array(
            [shift_cells[1] * eff_voxel, shift_cells[0] * eff_voxel], dtype=np.float64
        )
        score = float(flat[int(k)] / denom)
        out.append((score, translation_xy))
    out.sort(key=lambda x: x[0], reverse=True)
    return out


def run_mapcorr_coarse(
    src_units: StructuralUnits,
    tgt_units: StructuralUnits,
    src_trunks: TrunkCenterSet,
    tgt_trunks: TrunkCenterSet,
    cfg: Config,
    log_path: Optional[str],
) -> List[TransformCandidate]:
    sample_sets: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    trunk_support = min(len(src_trunks.centers), len(tgt_trunks.centers))
    (src_s, src_sw) = (src_units.map_points, src_units.map_weights)
    (tgt_s, tgt_sw) = (tgt_units.map_points, tgt_units.map_weights)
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
                "candidate_source_type": source_name,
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
    num_candidates_before_filter = len(candidates)
    for candidate in candidates:
        candidate.stats["candidate_name"] = candidate.name
        candidate.stats["mapcorr_rank"] = int(candidate.stats.get("base_id", 0)) + 1
        candidate.stats["num_candidates_before_filter"] = int(num_candidates_before_filter)
        candidate.stats["num_candidates_after_filter"] = int(len(candidates))
    if candidates:
        best = candidates[0].stats
        log(
            f"[MAPCORR] bases={len(bases)}, candidates={len(candidates)}, weak_shift={len(shift_offsets) > 1}, best_yaw={best['yaw_deg']:.1f}, best_corr={best['corr_score']:.4f}, best_t=({best['translation_xy'][0]:.2f}, {best['translation_xy'][1]:.2f})",
            log_path,
        )
    else:
        log("[MAPCORR] no candidates", log_path)
    return candidates


def rotation_pitch_roll_deg(R: np.ndarray) -> Tuple[float, float]:
    pitch = math.degrees(math.atan2(-R[2, 0], math.sqrt(R[2, 1] ** 2 + R[2, 2] ** 2)))
    roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    return (float(pitch), float(roll))


def transform_reasonability(T: np.ndarray, cfg: Config) -> Dict:
    R = T[:3, :3]
    det = float(np.linalg.det(R))
    ortho_error = float(np.linalg.norm(R.T @ R - np.eye(3)))
    (pitch, roll) = rotation_pitch_roll_deg(R)
    pitch_roll_abs = max(abs(pitch), abs(roll))
    rotation_ok = (
        abs(det - 1.0) < 0.05
        and ortho_error < 0.1
        and (pitch_roll_abs <= cfg.focs_max_pitch_roll_deg)
    )
    return {
        "det": det,
        "ortho_error": ortho_error,
        "pitch_deg": pitch,
        "roll_deg": roll,
        "pitch_roll_abs_deg": pitch_roll_abs,
        "rotation_ok": bool(rotation_ok),
    }


def nearest_metrics(
    src_pts: np.ndarray, tgt_pts: np.ndarray, T: np.ndarray, max_dist: float
) -> Tuple[float, float]:
    if len(src_pts) == 0 or len(tgt_pts) == 0:
        return (0.0, float("inf"))
    src_t = transform_points(src_pts, T)
    tree = cKDTree(tgt_pts)
    (dists, _) = tree.query(src_t, k=1)
    mask = dists < max_dist
    if not np.any(mask):
        return (0.0, float("inf"))
    return (float(mask.mean()), float(np.sqrt(np.mean(dists[mask] ** 2))))


def forest_overlap_consistency_score(
    T: np.ndarray,
    src_units: StructuralUnits,
    tgt_units: StructuralUnits,
    src_trunks: TrunkCenterSet,
    tgt_trunks: TrunkCenterSet,
    cfg: Config,
) -> Dict:
    src_eval = voxel_downsample_np(src_units.points, cfg.focs_eval_voxel)
    tgt_eval = voxel_downsample_np(tgt_units.points, cfg.focs_eval_voxel)
    (stable_fit, stable_rmse) = nearest_metrics(src_eval, tgt_eval, T, cfg.focs_dist)
    src_trunk = src_units.points[src_units.trunk_mask]
    tgt_trunk = tgt_units.points[tgt_units.trunk_mask]
    src_ground = src_units.points[src_units.ground_mask]
    tgt_ground = tgt_units.points[tgt_units.ground_mask]
    ground_observable = len(src_ground) >= 1000 and len(tgt_ground) >= 1000
    if len(src_trunk) > 50000:
        src_trunk = src_trunk[
            np.random.default_rng(cfg.random_seed).choice(len(src_trunk), 50000, replace=False)
        ]
    if len(tgt_trunk) > 50000:
        tgt_trunk = tgt_trunk[
            np.random.default_rng(cfg.random_seed + 1).choice(len(tgt_trunk), 50000, replace=False)
        ]
    (trunk_fit, trunk_rmse) = nearest_metrics(src_trunk, tgt_trunk, T, cfg.focs_dist)
    (ground_fit, ground_rmse) = nearest_metrics(src_ground, tgt_ground, T, cfg.focs_dist)
    relation_score = 0.0
    if len(src_trunks.centers) >= 2 and len(tgt_trunks.centers) >= 2:
        src_t = transform_points(src_trunks.centers, T)
        tree = cKDTree(tgt_trunks.centers[:, :2])
        (d, _) = tree.query(src_t[:, :2], k=1)
        relation_score = float(np.mean(np.exp(-np.minimum(d, 5.0) / 1.5)))
    canopy_fit = 0.0
    canopy_rmse = float("inf")
    canopy_conflict = 0.0
    high_src = src_units.points[src_units.canopy_penalty > 0.5]
    high_tgt = tgt_units.points[tgt_units.canopy_penalty > 0.5]
    if len(high_src) > 1000 and len(high_tgt) > 1000:
        if len(high_src) > 50000:
            high_src = high_src[
                np.random.default_rng(cfg.random_seed + 31).choice(
                    len(high_src), 50000, replace=False
                )
            ]
        if len(high_tgt) > 50000:
            high_tgt = high_tgt[
                np.random.default_rng(cfg.random_seed + 32).choice(
                    len(high_tgt), 50000, replace=False
                )
            ]
        (canopy_fit, canopy_rmse) = nearest_metrics(high_src, high_tgt, T, cfg.focs_dist)
        canopy_conflict = max(0.0, 0.2 - canopy_fit)
    rmse_term = (
        math.exp(-min(stable_rmse, 5.0) / max(cfg.focs_dist, 1e-06))
        if np.isfinite(stable_rmse)
        else 0.0
    )
    trunk_support = min(len(src_trunks.centers), len(tgt_trunks.centers))
    if trunk_support >= cfg.min_compatible_matches:
        (w_stable, w_trunk, w_ground, w_relation, w_canopy, w_rmse) = (
            0.34,
            0.25,
            0.22,
            0.12,
            0.0,
            0.1,
        )
        support_mode = "full"
    elif trunk_support >= 2:
        (w_stable, w_trunk, w_ground, w_relation, w_canopy, w_rmse) = (
            0.42,
            0.1,
            0.32,
            0.06,
            0.0,
            0.1,
        )
        support_mode = "weak"
    else:
        (w_stable, w_trunk, w_ground, w_relation, w_canopy, w_rmse) = (
            0.48,
            0.03,
            0.39,
            0.0,
            0.0,
            0.1,
        )
        support_mode = "ground_dominant"
    if not ground_observable:
        redistributed = w_ground
        w_stable += 0.8 * redistributed
        w_rmse += 0.2 * redistributed
        w_ground = 0.0
        support_mode += "_no_ground"
    reason = transform_reasonability(T, cfg)
    failed_reasons = []
    if not reason["rotation_ok"]:
        failed_reasons.append("rotation_not_level")
    if stable_fit < cfg.focs_min_stable_fit:
        failed_reasons.append("low_stable_overlap")
    if ground_observable and ground_fit < cfg.focs_min_ground_fit:
        failed_reasons.append("low_ground_overlap")
    if ground_observable and np.isfinite(ground_rmse) and (ground_rmse > cfg.focs_max_ground_rmse):
        failed_reasons.append("large_ground_rmse")
    if not np.isfinite(stable_rmse):
        failed_reasons.append("no_stable_inliers")
    fail_penalty = 0.18 * len(failed_reasons)
    score = (
        w_stable * stable_fit
        + w_trunk * trunk_fit
        + w_ground * ground_fit
        + w_relation * relation_score
        + w_canopy * canopy_fit
        + w_rmse * rmse_term
        - 0.1 * canopy_conflict
        - fail_penalty
    )
    return {
        "score": float(score),
        "rank_score": float(score),
        "failed": bool(failed_reasons),
        "failed_reasons": failed_reasons,
        "reasonability": reason,
        "support_mode": support_mode,
        "ground_observable": bool(ground_observable),
        "trunk_support": int(trunk_support),
        "weights": {
            "stable": float(w_stable),
            "trunk": float(w_trunk),
            "ground": float(w_ground),
            "relation": float(w_relation),
            "canopy": float(w_canopy),
            "rmse": float(w_rmse),
        },
        "stable_fit": float(stable_fit),
        "stable_rmse": float(stable_rmse),
        "trunk_fit": float(trunk_fit),
        "trunk_rmse": float(trunk_rmse),
        "ground_fit": float(ground_fit),
        "ground_rmse": float(ground_rmse),
        "canopy_fit": float(canopy_fit),
        "canopy_rmse": float(canopy_rmse),
        "relation_score": float(relation_score),
        "canopy_conflict": float(canopy_conflict),
    }


def prepare_weighted_refine_cloud(
    units: StructuralUnits, voxel: float, cfg: Config, seed: int, *, use_full_points: bool = False
) -> o3d.geometry.PointCloud:
    points = units.full_points if use_full_points else units.points
    weights = units.full_weights if use_full_points else units.weights
    pts = weighted_sample_points(points, weights, cfg.stable_max_refine_points, seed)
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
    src = prepare_weighted_refine_cloud(src_units, cfg.pilot_voxel, cfg, cfg.random_seed + 501)
    tgt = prepare_weighted_refine_cloud(tgt_units, cfg.pilot_voxel, cfg, cfg.random_seed + 502)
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


def candidate_prior_penalty(name: str, stats: Dict, cfg: Config) -> Tuple[float, List[str]]:
    penalty = 0.0
    reasons = []
    if name.startswith("mapcorr"):
        corr = stats.get("corr_score")
        if corr is not None and corr < 0.03:
            penalty += 0.15
            reasons.append("mapcorr_low_correlation")
    return (penalty, reasons)


def fine_quality_penalty(fine_stats: Dict, cfg: Config) -> Tuple[float, List[str]]:
    penalty = 0.0
    reasons = []
    scales = fine_stats.get("scales") or []
    if not scales:
        return (0.4, ["no_fine_scale"])
    if len(scales) >= 2:
        mid = scales[-2]
        mid_fitness = mid.get("fitness", 0.0)
        if mid_fitness < cfg.final_min_mid_scale_fitness:
            penalty += 0.25
            reasons.append("low_mid_fitness")
    last = scales[-1]
    fitness = last.get("fitness", 0.0)
    rmse = last.get("inlier_rmse", float("inf"))
    if fitness < cfg.final_min_last_scale_fitness:
        penalty += 0.35
        reasons.append("low_final_fitness")
    if np.isfinite(rmse) and rmse > cfg.final_max_last_scale_rmse:
        penalty += 0.2
        reasons.append("high_final_rmse")
    return (penalty, reasons)


def fine_quality_bonus(fine_stats: Dict) -> Dict:
    scales = fine_stats.get("scales") or []
    mid_fitness = 0.0
    last_fitness = 0.0
    if len(scales) >= 2:
        mid_fitness = float(scales[-2].get("fitness", 0.0))
    if scales:
        last_fitness = float(scales[-1].get("fitness", 0.0))
    bonus = 0.4 * mid_fitness + 0.3 * last_fitness
    return {
        "bonus": float(bonus),
        "mid_fitness": float(mid_fitness),
        "last_fitness": float(last_fitness),
    }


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
        src = prepare_weighted_refine_cloud(
            src_units, voxel, cfg, cfg.random_seed + 100 + level, use_full_points=True
        )
        tgt = prepare_weighted_refine_cloud(
            tgt_units, voxel, cfg, cfg.random_seed + 200 + level, use_full_points=True
        )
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


def rotation_error_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    M = R_est @ R_gt.T
    cos = np.clip((np.trace(M) - 1.0) / 2.0, -1.0, 1.0)
    return float(math.degrees(math.acos(cos)))


def translation_error(t_est: np.ndarray, t_gt: np.ndarray) -> float:
    return float(np.linalg.norm(t_est - t_gt))


def point_error(
    src_points: np.ndarray, T_est: np.ndarray, T_gt: np.ndarray, sample_n: int = 200000
) -> float:
    n = len(src_points)
    if n == 0:
        return float("inf")
    rng = np.random.default_rng(0)
    idx = rng.choice(n, min(n, sample_n), replace=False)
    p = src_points[idx]
    est = transform_points(p, T_est)
    gt = transform_points(p, T_gt)
    return float(np.mean(np.linalg.norm(est - gt, axis=1)))


def evaluate_with_gt(src_points: np.ndarray, T_est: np.ndarray, gt_path: str) -> Dict:
    if not gt_path or not os.path.exists(gt_path):
        return {"available": False, "gt_path": gt_path, "message": "Ground truth file not found."}
    gt = np.loadtxt(gt_path, dtype=np.float64)
    if gt.shape != (4, 4):
        raise ValueError(f"Ground truth matrix must be 4x4, got {gt.shape}")
    return {
        "available": True,
        "gt_path": gt_path,
        "RE_deg": rotation_error_deg(T_est[:3, :3], gt[:3, :3]),
        "TE_m": translation_error(T_est[:3, 3], gt[:3, 3]),
        "PE_m": point_error(src_points, T_est, gt),
    }


def run_pipeline(
    src_points: np.ndarray, tgt_points: np.ndarray, cfg: Config, out_dir: str, log_path: str
) -> Tuple[np.ndarray, Dict]:
    t_all = time.time()
    (src_c, tgt_c, T_shift, target_centroid) = center_xy_by_target(src_points, tgt_points)
    log(
        f"[CENTER] target XY centroid=({target_centroid[0]:.3f}, {target_centroid[1]:.3f}), keep Z",
        log_path,
    )
    src_units = extract_stable_structures(src_c, cfg, log_path, "TLS/source")
    tgt_units = extract_stable_structures(tgt_c, cfg, log_path, "ULS/target")
    src_trunks = extract_trunk_centers(src_units, cfg, log_path, "TLS/source")
    tgt_trunks = extract_trunk_centers(tgt_units, cfg, log_path, "ULS/target")
    if cfg.save_intermediate_points:
        save_points(os.path.join(out_dir, "stable_structure_tls.ply"), src_units.points)
        save_points(os.path.join(out_dir, "stable_structure_uls.ply"), tgt_units.points)
    np.savetxt(os.path.join(out_dir, "trunk_centers_tls.txt"), src_trunks.centers, fmt="%.6f")
    np.savetxt(os.path.join(out_dir, "trunk_centers_uls.txt"), tgt_trunks.centers, fmt="%.6f")
    coarse_candidates: List[TransformCandidate] = []
    mapcorr_candidates = run_mapcorr_coarse(
        src_units, tgt_units, src_trunks, tgt_trunks, cfg, log_path
    )
    coarse_candidates.extend(mapcorr_candidates)
    if not coarse_candidates:
        raise RuntimeError("No valid coarse transform was produced.")
    scored = []
    for cand in coarse_candidates:
        init_focs = forest_overlap_consistency_score(
            cand.transform, src_units, tgt_units, src_trunks, tgt_trunks, cfg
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
            "stable_rmse": float(focs.get("stable_rmse", float("nan"))),
            "ground_fit": float(focs["ground_fit"]),
            "ground_rmse": float(focs["ground_rmse"]),
            "trunk_fit": float(focs["trunk_fit"]),
            "trunk_rmse": float(focs.get("trunk_rmse", float("nan"))),
            "relation_score": float(focs["relation_score"]),
            "focs_score": float(focs.get("focs_score", focs.get("score", focs["rank_score"]))),
        }
        for (sort_key, name, _, stats, focs) in scored
    ]
    final_trials = []
    top_scored = scored[: max(1, min(cfg.final_candidate_topk, len(scored)))]
    refinement_mode = str(cfg.refinement_mode).strip().lower()
    for sort_key, name, T_candidate, stats, focs in top_scored:
        log(f"[FINAL-TRY] {name}: pre_sort={sort_key:.4f}", log_path)
        (T_trial_fine, trial_fine_stats) = multiscale_gicp(
            src_units, tgt_units, T_candidate, cfg, log_path
        )
        final_focs = forest_overlap_consistency_score(
            T_trial_fine, src_units, tgt_units, src_trunks, tgt_trunks, cfg
        )
        (fine_penalty, fine_reasons) = fine_quality_penalty(trial_fine_stats, cfg)
        quality_bonus = fine_quality_bonus(trial_fine_stats)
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
            "transform_world": world_from_centered(item["fine_transform"], T_shift).tolist(),
            "before_refinement_transform_world": world_from_centered(
                item["coarse_transform"], T_shift
            ).tolist(),
        }
        for item in final_trials
    ]
    T_coarse_world = world_from_centered(T_coarse_center, T_shift)
    T_final_world = world_from_centered(T_fine_center, T_shift)
    mapcorr_candidate_records = [
        {
            **cand.stats,
            "name": cand.name,
            "transform_world": world_from_centered(cand.transform, T_shift).tolist(),
        }
        for cand in mapcorr_candidates
    ]

    summary = {
        "method": "FSGC-Reg",
        "target_centroid_xyz": target_centroid.tolist(),
        "selected_coarse_method": coarse_name,
        "coarse_focs_score": float(best_score),
        "candidate_rankings": candidate_rankings,
        "final_candidate_rankings": final_candidate_rankings,
        "mapcorr_stats": [cand.stats for cand in mapcorr_candidates],
        "mapcorr_candidates": mapcorr_candidate_records,
        "candidate_count": int(len(coarse_candidates)),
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
        "refinement_mode": refinement_mode,
        "runtime_sec": float(time.time() - t_all),
    }
    return (T_final_world, {"summary": summary, "coarse_transform_world": T_coarse_world})
