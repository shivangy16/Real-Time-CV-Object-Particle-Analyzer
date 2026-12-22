import numpy as np
from src.tracker import CentroidTracker, KalmanHungarianTracker


def run_crossing_test(tracker_cls, name: str) -> None:
    tracker = tracker_cls(max_disappeared=10, max_distance=60.0)
    # Two particles moving toward each other, crossing at frame 10, occluded at frame 10
    gt_tracks = {0: None, 1: None}
    id_switches = 0

    for t in range(25):
        p0 = (100.0 + t * 12.0, 200.0 + np.sin(t * 0.2) * 5.0)
        p1 = (340.0 - t * 12.0, 200.0 - np.sin(t * 0.2) * 5.0)
        detections = [] if t == 10 else [p0, p1]
        active = tracker.update(detections)

        if t == 10 or not active:
            continue

        # Match active IDs to GT points
        for gt_idx, gt_pt in enumerate([p0, p1]):
            best_tid = min(active.keys(), key=lambda tid: np.hypot(active[tid][0] - gt_pt[0], active[tid][1] - gt_pt[1]))
            if gt_tracks[gt_idx] is None:
                gt_tracks[gt_idx] = best_tid
            elif gt_tracks[gt_idx] != best_tid:
                id_switches += 1
                gt_tracks[gt_idx] = best_tid

    print(f"{name:<28} | Unique IDs: {tracker.unique_count} (ideal: 2) | ID Switches: {id_switches}")


if __name__ == "__main__":
    print("=== Crossing + Occlusion Tracking Benchmark ===")
    run_crossing_test(CentroidTracker, "Greedy CentroidTracker")
    run_crossing_test(KalmanHungarianTracker, "Kalman + HungarianTracker")
