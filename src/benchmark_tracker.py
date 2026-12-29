from __future__ import annotations

import math
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.tracker import CentroidTracker, KalmanHungarianTracker


def run_crossing_test(tracker_cls, name: str) -> None:
    tracker = tracker_cls(max_disappeared=10, max_distance=60.0)
    gt_tracks = {0: None, 1: None}
    id_switches = 0

    for t in range(25):
        p0 = (100.0 + t * 12.0, 200.0 + np.sin(t * 0.2) * 5.0)
        p1 = (340.0 - t * 12.0, 200.0 - np.sin(t * 0.2) * 5.0)
        detections = [] if t == 10 else [p0, p1]
        active = tracker.update(detections)

        if t == 10 or not active:
            continue

        for gt_idx, gt_pt in enumerate([p0, p1]):
            best_tid = min(
                active.keys(),
                key=lambda tid: np.hypot(active[tid][0] - gt_pt[0], active[tid][1] - gt_pt[1]),
            )
            if gt_tracks[gt_idx] is None:
                gt_tracks[gt_idx] = best_tid
            elif gt_tracks[gt_idx] != best_tid:
                id_switches += 1
                gt_tracks[gt_idx] = best_tid

    print(f"{name:<34} | Unique IDs: {tracker.unique_count} (ideal: 2) | ID Switches: {id_switches}")


def generate_stress_sequence(
    n_particles: int = 30,
    n_frames: int = 120,
    seed: int = 7,
) -> tuple[list[dict[int, tuple[float, float]]], list[tuple[list[tuple[float, float]], list[float]]]]:
    """Build a realistic multi-particle stress sequence with mixed sizes, occlusions, dropouts & clutter."""
    rng = np.random.default_rng(seed)
    w, h = 800.0, 600.0

    pos = np.column_stack([rng.uniform(80, w - 80, n_particles), rng.uniform(80, h - 80, n_particles)])
    angles = rng.uniform(0, 2 * math.pi, n_particles)
    speeds = rng.uniform(4.0, 10.5, n_particles)
    vel = np.column_stack([np.cos(angles) * speeds, np.sin(angles) * speeds])

    radii = rng.uniform(8.0, 32.0, n_particles)
    areas_true = math.pi * (radii ** 2)

    # Pre-schedule 18 burst occlusions (2-4 frames each)
    occluded = np.zeros((n_frames, n_particles), dtype=bool)
    for _ in range(18):
        gid = int(rng.integers(0, n_particles))
        start = int(rng.integers(8, n_frames - 8))
        dur = int(rng.integers(2, 5))
        occluded[start : start + dur, gid] = True

    gt_frames: list[dict[int, tuple[float, float]]] = []
    det_frames: list[tuple[list[tuple[float, float]], list[float]]] = []

    for t in range(n_frames):
        # Smooth curvature + gentle arena bounce margins
        vel += rng.normal(0.0, 0.22, vel.shape)
        speed_now = np.linalg.norm(vel, axis=1, keepdims=True)
        vel *= np.clip(speed_now, 3.0, 12.0) / np.maximum(speed_now, 1e-6)
        pos += vel

        for axis, lim in ((0, w), (1, h)):
            low = pos[:, axis] < 30.0
            high = pos[:, axis] > (lim - 30.0)
            vel[low | high, axis] *= -1.0
            pos[:, axis] = np.clip(pos[:, axis], 30.0, lim - 30.0)

        gt_t = {i: (float(pos[i, 0]), float(pos[i, 1])) for i in range(n_particles)}
        gt_frames.append(gt_t)

        dets: list[tuple[float, float]] = []
        det_areas: list[float] = []
        for i in range(n_particles):
            if occluded[t, i] or rng.random() < 0.05:
                continue
            nx = float(pos[i, 0] + rng.normal(0.0, 2.0))
            ny = float(pos[i, 1] + rng.normal(0.0, 2.0))
            na = float(areas_true[i] * rng.uniform(0.88, 1.12))
            dets.append((nx, ny))
            det_areas.append(na)

        # False-positive clutter spikes (Poisson lambda = 2.0 per frame)
        n_clutter = int(rng.poisson(2.0))
        for _ in range(n_clutter):
            dets.append((float(rng.uniform(20, w - 20)), float(rng.uniform(20, h - 20))))
            det_areas.append(float(math.pi * (rng.uniform(6.0, 34.0) ** 2)))

        perm = rng.permutation(len(dets))
        dets = [dets[i] for i in perm]
        det_areas = [det_areas[i] for i in perm]
        det_frames.append((dets, det_areas))

    return gt_frames, det_frames


def _observed_tracks(tracker) -> dict[int, tuple[float, float]]:
    if isinstance(tracker, CentroidTracker):
        return {
            tid: tracker.objects[tid]
            for tid in tracker.objects
            if tracker.disappeared.get(tid, 1) == 0
        }
    return {
        tid: tr.centroid
        for tid, tr in tracker.tracks.items()
        if tr.confirmed and tr.disappeared == 0
    }


def evaluate_mot(
    tracker,
    gt_frames: list[dict[int, tuple[float, float]]],
    det_frames: list[tuple[list[tuple[float, float]], list[float]]],
    pass_areas: bool = True,
    dist_thresh: float = 25.0,
) -> dict:
    last_pred_for_gt: dict[int, int] = {}
    prev_matches: dict[int, int] = {}
    prev_tracked: set[int] = set()
    ever_tracked: set[int] = set()

    total_gt = total_pred = total_fp = total_fn = idsw = frag = 0
    cooc: dict[tuple[int, int], int] = {}
    gt_ids_all: set[int] = set()
    pred_ids_all: set[int] = set()

    for gt_t, (dets, areas) in zip(gt_frames, det_frames):
        tracker.update(dets, areas=areas if pass_areas else None)
        preds = _observed_tracks(tracker)

        total_gt += len(gt_t)
        total_pred += len(preds)
        gt_ids_all.update(gt_t.keys())
        pred_ids_all.update(preds.keys())

        # Co-occurrence table for exact IDF1 matching
        for gid, gp in gt_t.items():
            for pid, pp in preds.items():
                if math.hypot(gp[0] - pp[0], gp[1] - pp[1]) <= dist_thresh:
                    cooc[(gid, pid)] = cooc.get((gid, pid), 0) + 1

        # CLEAR-MOT per-frame matching (preserve previous matches first)
        matched_gt: dict[int, int] = {}
        used_pred: set[int] = set()
        for gid, pid in prev_matches.items():
            if gid in gt_t and pid in preds:
                if math.hypot(gt_t[gid][0] - preds[pid][0], gt_t[gid][1] - preds[pid][1]) <= dist_thresh:
                    matched_gt[gid] = pid
                    used_pred.add(pid)

        rem_gt = [g for g in gt_t if g not in matched_gt]
        rem_pr = [p for p in preds if p not in used_pred]
        if rem_gt and rem_pr:
            cost = np.full((len(rem_gt), len(rem_pr)), 1e6, dtype=float)
            for r, gid in enumerate(rem_gt):
                for c, pid in enumerate(rem_pr):
                    d = math.hypot(gt_t[gid][0] - preds[pid][0], gt_t[gid][1] - preds[pid][1])
                    if d <= dist_thresh:
                        cost[r, c] = d
            ri, ci = linear_sum_assignment(cost)
            for r, c in zip(ri, ci):
                if cost[r, c] <= dist_thresh:
                    matched_gt[rem_gt[r]] = rem_pr[c]

        for gid, pid in matched_gt.items():
            if gid in last_pred_for_gt and last_pred_for_gt[gid] != pid:
                idsw += 1
            if gid in ever_tracked and gid not in prev_tracked:
                frag += 1
            last_pred_for_gt[gid] = pid
            ever_tracked.add(gid)

        total_fn += len(gt_t) - len(matched_gt)
        total_fp += len(preds) - len(matched_gt)
        prev_matches = matched_gt
        prev_tracked = set(matched_gt.keys())

    # Global max-weight bipartite matching for IDF1
    gt_list = sorted(gt_ids_all)
    pr_list = sorted(pred_ids_all)
    idtp = 0
    if gt_list and pr_list:
        g_idx = {g: i for i, g in enumerate(gt_list)}
        p_idx = {p: i for i, p in enumerate(pr_list)}
        weights = np.zeros((len(gt_list), len(pr_list)), dtype=np.int32)
        for (g, p), cnt in cooc.items():
            weights[g_idx[g], p_idx[p]] = cnt
        ri, ci = linear_sum_assignment(-weights)
        idtp = int(sum(weights[r, c] for r, c in zip(ri, ci)))

    mota = (1.0 - (total_fn + total_fp + idsw) / total_gt) * 100.0 if total_gt else 0.0
    idf1 = (2.0 * idtp / (total_gt + total_pred)) * 100.0 if (total_gt + total_pred) else 0.0
    return {
        "MOTA": round(mota, 1),
        "IDF1": round(idf1, 1),
        "IDSW": idsw,
        "Frag": frag,
        "FP": total_fp,
        "FN": total_fn,
        "Unique": tracker.unique_count,
    }


def main() -> None:
    print("=== 1. Crossing + 1-Frame Occlusion Test (2 particles) ===")
    run_crossing_test(CentroidTracker, "Greedy CentroidTracker")
    run_crossing_test(KalmanHungarianTracker, "Kalman + Hungarian (full)")

    print("\n=== 2. 30-Particle Stress Sequence (120 frames, occlusions + dropouts + clutter) ===")
    gt_frames, det_frames = generate_stress_sequence(n_particles=30, n_frames=120, seed=7)
    configs = [
        ("Centroid (greedy)", CentroidTracker(max_disappeared=10, max_distance=45.0), False),
        (
            "K+H pos (hits=1)",
            KalmanHungarianTracker(
                max_disappeared=10, max_distance=45.0, min_hits=1, use_mahalanobis=False, area_weight=0.0
            ),
            False,
        ),
        (
            "K+H area (hits=1)",
            KalmanHungarianTracker(
                max_disappeared=10, max_distance=45.0, min_hits=1, use_mahalanobis=False, area_weight=25.0
            ),
            True,
        ),
        (
            "K+H pos (hits=3)",
            KalmanHungarianTracker(
                max_disappeared=10, max_distance=45.0, min_hits=3, use_mahalanobis=False, area_weight=0.0
            ),
            False,
        ),
        (
            "K+H area (hits=3)",
            KalmanHungarianTracker(
                max_disappeared=10, max_distance=45.0, min_hits=3, use_mahalanobis=False, area_weight=25.0
            ),
            True,
        ),
        (
            "K+H area+maha_soft (h=3)",
            KalmanHungarianTracker(
                max_disappeared=10,
                max_distance=45.0,
                min_hits=3,
                process_noise=3.0,
                use_mahalanobis=True,
                maha_gate=25.0,
                area_weight=25.0,
            ),
            True,
        ),
        (
            "K+H pos (hits=3, Q=3)",
            KalmanHungarianTracker(
                max_disappeared=10,
                max_distance=45.0,
                min_hits=3,
                process_noise=3.0,
                use_mahalanobis=False,
                area_weight=0.0,
            ),
            False,
        ),
    ]

    hdr = f"{'Config':<28} {'MOTA%':>7} {'IDF1%':>7} {'IDSW':>6} {'Frag':>6} {'FP':>6} {'FN':>6} {'Unique(30)':>11}"
    print(hdr)
    print("-" * len(hdr))
    for name, trk, use_area in configs:
        m = evaluate_mot(trk, gt_frames, det_frames, pass_areas=use_area, dist_thresh=25.0)
        print(
            f"{name:<28} {m['MOTA']:>7.1f} {m['IDF1']:>7.1f} {m['IDSW']:>6d} "
            f"{m['Frag']:>6d} {m['FP']:>6d} {m['FN']:>6d} {m['Unique']:>11d}"
        )


if __name__ == "__main__":
    main()
