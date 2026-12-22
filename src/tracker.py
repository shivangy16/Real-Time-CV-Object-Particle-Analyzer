from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class _KalmanTrack:
    track_id: int
    x: np.ndarray  # state: [cx, cy, vx, vy]
    P: np.ndarray  # covariance (4x4)
    disappeared: int = 0
    history: deque[tuple[int, int]] = field(default_factory=lambda: deque(maxlen=30))

    @property
    def centroid(self) -> tuple[float, float]:
        return float(self.x[0]), float(self.x[1])


class CentroidTracker:
    """Greedy nearest-neighbor centroid tracker (kept for A/B comparison)."""

    def __init__(self, max_disappeared: int = 10, max_distance: float = 80.0):
        self.next_id = 1
        self.objects: dict[int, tuple[float, float]] = {}
        self.disappeared: dict[int, int] = {}
        self.history: dict[int, deque[tuple[int, int]]] = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.unique_count = 0

    def _register(self, centroid: tuple[float, float]) -> int:
        tid = self.next_id
        self.next_id += 1
        self.unique_count += 1
        self.objects[tid] = centroid
        self.disappeared[tid] = 0
        self.history[tid] = deque([(int(centroid[0]), int(centroid[1]))], maxlen=30)
        return tid

    def update(self, centroids: list[tuple[float, float]]) -> dict[int, tuple[float, float]]:
        if len(centroids) == 0:
            for tid in list(self.disappeared.keys()):
                self.disappeared[tid] += 1
                if self.disappeared[tid] > self.max_disappeared:
                    del self.objects[tid]
                    del self.disappeared[tid]
                    del self.history[tid]
            return dict(self.objects)

        if len(self.objects) == 0:
            for c in centroids:
                self._register(c)
            return dict(self.objects)

        object_ids = list(self.objects.keys())
        object_centroids = np.array([self.objects[tid] for tid in object_ids], dtype=float)
        input_centroids = np.array(centroids, dtype=float)

        dist = np.linalg.norm(object_centroids[:, None, :] - input_centroids[None, :, :], axis=2)

        rows = dist.min(axis=1).argsort()
        cols = dist.argmin(axis=1)[rows]

        used_rows: set[int] = set()
        used_cols: set[int] = set()

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if dist[row, col] > self.max_distance:
                continue
            tid = object_ids[row]
            c = (float(input_centroids[col][0]), float(input_centroids[col][1]))
            self.objects[tid] = c
            self.disappeared[tid] = 0
            self.history[tid].append((int(c[0]), int(c[1])))
            used_rows.add(row)
            used_cols.add(col)

        for row in set(range(len(object_ids))) - used_rows:
            tid = object_ids[row]
            self.disappeared[tid] += 1
            if self.disappeared[tid] > self.max_disappeared:
                del self.objects[tid]
                del self.disappeared[tid]
                del self.history[tid]

        for col in set(range(len(centroids))) - used_cols:
            self._register((float(input_centroids[col][0]), float(input_centroids[col][1])))

        return dict(self.objects)


class KalmanHungarianTracker:
    """Constant-velocity Kalman Filter + Hungarian optimal assignment tracker."""

    def __init__(
        self,
        max_disappeared: int = 12,
        max_distance: float = 90.0,
        process_noise: float = 1.0,
        measurement_noise: float = 4.0,
    ):
        self.next_id = 1
        self.tracks: dict[int, _KalmanTrack] = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.unique_count = 0

        # State transition matrix (dt = 1 frame)
        self.F = np.array(
            [
                [1, 0, 1, 0],
                [0, 1, 0, 1],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=float,
        )
        # Measurement matrix (we observe cx, cy)
        self.H = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
            ],
            dtype=float,
        )
        self.Q = np.eye(4, dtype=float) * process_noise
        self.R = np.eye(2, dtype=float) * measurement_noise

    @property
    def history(self) -> dict[int, deque[tuple[int, int]]]:
        return {tid: t.history for tid, t in self.tracks.items()}

    def _register(self, centroid: tuple[float, float]) -> int:
        tid = self.next_id
        self.next_id += 1
        self.unique_count += 1
        x = np.array([centroid[0], centroid[1], 0.0, 0.0], dtype=float)
        P = np.diag([10.0, 10.0, 50.0, 50.0]).astype(float)
        track = _KalmanTrack(track_id=tid, x=x, P=P)
        track.history.append((int(centroid[0]), int(centroid[1])))
        self.tracks[tid] = track
        return tid

    def _predict(self) -> None:
        for t in self.tracks.values():
            t.x = self.F @ t.x
            t.P = self.F @ t.P @ self.F.T + self.Q

    def _update_track(self, t: _KalmanTrack, z: np.ndarray) -> None:
        y = z - (self.H @ t.x)
        S = self.H @ t.P @ self.H.T + self.R
        K = t.P @ self.H.T @ np.linalg.inv(S)
        t.x = t.x + K @ y
        t.P = (np.eye(4) - K @ self.H) @ t.P
        t.disappeared = 0
        t.history.append((int(t.x[0]), int(t.x[1])))

    def update(self, centroids: list[tuple[float, float]]) -> dict[int, tuple[float, float]]:
        self._predict()

        if len(centroids) == 0:
            for tid in list(self.tracks.keys()):
                self.tracks[tid].disappeared += 1
                if self.tracks[tid].disappeared > self.max_disappeared:
                    del self.tracks[tid]
            return {tid: t.centroid for tid, t in self.tracks.items()}

        if len(self.tracks) == 0:
            for c in centroids:
                self._register(c)
            return {tid: t.centroid for tid, t in self.tracks.items()}

        track_ids = list(self.tracks.keys())
        pred_centroids = np.array([self.tracks[tid].centroid for tid in track_ids], dtype=float)
        det_centroids = np.array(centroids, dtype=float)

        cost = np.linalg.norm(pred_centroids[:, None, :] - det_centroids[None, :, :], axis=2)
        row_ind, col_ind = linear_sum_assignment(cost)

        matched_rows: set[int] = set()
        matched_cols: set[int] = set()

        for r, c in zip(row_ind, col_ind):
            if cost[r, c] > self.max_distance:
                continue
            self._update_track(self.tracks[track_ids[r]], det_centroids[c])
            matched_rows.add(r)
            matched_cols.add(c)

        for r in set(range(len(track_ids))) - matched_rows:
            tid = track_ids[r]
            self.tracks[tid].disappeared += 1
            if self.tracks[tid].disappeared > self.max_disappeared:
                del self.tracks[tid]

        for c in set(range(len(centroids))) - matched_cols:
            self._register((float(det_centroids[c][0]), float(det_centroids[c][1])))

        return {tid: t.centroid for tid, t in self.tracks.items()}
