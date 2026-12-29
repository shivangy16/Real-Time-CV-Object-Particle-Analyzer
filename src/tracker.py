from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class _KalmanTrack:
    track_id: int
    x: np.ndarray  # state: [cx, cy, vx, vy]
    P: np.ndarray  # covariance (4x4)
    area: float | None = None
    hits: int = 1
    disappeared: int = 0
    confirmed: bool = True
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

    def update(self, centroids: list[tuple[float, float]], areas: list[float] | None = None) -> dict[int, tuple[float, float]]:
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
    """Constant-velocity Kalman Filter (Joseph form) + Mahalanobis/area-gated Hungarian tracker."""

    _INVALID_COST = 1e6

    def __init__(
        self,
        max_disappeared: int = 12,
        max_distance: float = 90.0,
        process_noise: float = 1.0,
        measurement_noise: float = 4.0,
        min_hits: int = 3,
        use_mahalanobis: bool = False,
        maha_gate: float = 13.82,  # chi2(df=2, p=0.999)
        area_weight: float = 25.0,
        max_log_area_ratio: float = 1.8,
    ):
        self.next_id = 1
        self.tracks: dict[int, _KalmanTrack] = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.min_hits = max(1, int(min_hits))
        self.use_mahalanobis = use_mahalanobis
        self.maha_gate = float(maha_gate)
        self.area_weight = float(area_weight)
        self.max_log_area_ratio = float(max_log_area_ratio)
        self.unique_count = 0

        self.F = np.array(
            [
                [1, 0, 1, 0],
                [0, 1, 0, 1],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=float,
        )
        self.H = np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
            ],
            dtype=float,
        )
        self._I4 = np.eye(4, dtype=float)
        self.Q = np.eye(4, dtype=float) * process_noise
        self.R = np.eye(2, dtype=float) * measurement_noise

    @property
    def history(self) -> dict[int, deque[tuple[int, int]]]:
        return {tid: t.history for tid, t in self.tracks.items()}

    def _observed(self) -> dict[int, tuple[float, float]]:
        return {
            tid: t.centroid
            for tid, t in self.tracks.items()
            if t.confirmed and t.disappeared == 0
        }

    def _register(self, centroid: tuple[float, float], area: float | None = None) -> int:
        tid = self.next_id
        self.next_id += 1
        confirmed = self.min_hits <= 1
        if confirmed:
            self.unique_count += 1
        x = np.array([centroid[0], centroid[1], 0.0, 0.0], dtype=float)
        P = np.diag([10.0, 10.0, 50.0, 50.0]).astype(float)
        track = _KalmanTrack(
            track_id=tid,
            x=x,
            P=P,
            area=float(area) if area is not None else None,
            hits=1,
            disappeared=0,
            confirmed=confirmed,
        )
        track.history.append((int(centroid[0]), int(centroid[1])))
        self.tracks[tid] = track
        return tid

    def _predict(self) -> None:
        for t in self.tracks.values():
            t.x = self.F @ t.x
            t.P = self.F @ t.P @ self.F.T + self.Q

    def _update_track(self, t: _KalmanTrack, z: np.ndarray, area: float | None = None) -> None:
        y = z - (self.H @ t.x)
        S = self.H @ t.P @ self.H.T + self.R
        # Stable solve + Joseph-form covariance update preserves symmetry & PSD
        K = np.linalg.solve(S, self.H @ t.P).T
        t.x = t.x + K @ y
        I_KH = self._I4 - K @ self.H
        t.P = I_KH @ t.P @ I_KH.T + K @ self.R @ K.T

        t.hits += 1
        t.disappeared = 0
        if not t.confirmed and t.hits >= self.min_hits:
            t.confirmed = True
            self.unique_count += 1
        if area is not None:
            t.area = float(area) if t.area is None else (0.7 * t.area + 0.3 * float(area))
        t.history.append((int(round(t.x[0])), int(round(t.x[1]))))

    def _age_unmatched(self, tid: int) -> None:
        t = self.tracks[tid]
        t.disappeared += 1
        # Drop tentative tracks quickly if they never confirm
        limit = 1 if not t.confirmed else self.max_disappeared
        if t.disappeared > limit:
            del self.tracks[tid]

    def update(
        self,
        centroids: list[tuple[float, float]],
        areas: list[float] | None = None,
    ) -> dict[int, tuple[float, float]]:
        if areas is not None and len(areas) != len(centroids):
            raise ValueError("areas length must match centroids length")

        self._predict()

        if len(centroids) == 0:
            for tid in list(self.tracks.keys()):
                self._age_unmatched(tid)
            return {}

        if len(self.tracks) == 0:
            for i, c in enumerate(centroids):
                self._register(c, areas[i] if areas is not None else None)
            return self._observed()

        track_ids = list(self.tracks.keys())
        det_centroids = np.array(centroids, dtype=float)
        n_tr = len(track_ids)
        n_det = len(det_centroids)

        cost = np.full((n_tr, n_det), self._INVALID_COST, dtype=float)
        valid = np.zeros((n_tr, n_det), dtype=bool)

        for r, tid in enumerate(track_ids):
            t = self.tracks[tid]
            pred_c = self.H @ t.x
            S = self.H @ t.P @ self.H.T + self.R
            for c in range(n_det):
                y = det_centroids[c] - pred_c
                euclid = float(np.hypot(y[0], y[1]))
                if euclid > self.max_distance:
                    continue
                if self.use_mahalanobis:
                    maha_sq = float(y @ np.linalg.solve(S, y))
                    if maha_sq > self.maha_gate:
                        continue

                area_pen = 0.0
                if self.area_weight > 0.0 and areas is not None and t.area is not None:
                    det_a = max(float(areas[c]), 1.0)
                    tr_a = max(t.area, 1.0)
                    log_ratio = abs(math.log(det_a / tr_a))
                    if log_ratio > self.max_log_area_ratio:
                        continue
                    area_pen = self.area_weight * log_ratio

                cost[r, c] = euclid + area_pen
                valid[r, c] = True

        row_ind, col_ind = linear_sum_assignment(cost)

        matched_rows: set[int] = set()
        matched_cols: set[int] = set()

        for r, c in zip(row_ind, col_ind):
            if not valid[r, c]:
                continue
            self._update_track(
                self.tracks[track_ids[r]],
                det_centroids[c],
                areas[c] if areas is not None else None,
            )
            matched_rows.add(r)
            matched_cols.add(c)

        for r in set(range(n_tr)) - matched_rows:
            self._age_unmatched(track_ids[r])

        for c in set(range(n_det)) - matched_cols:
            self._register(
                (float(det_centroids[c][0]), float(det_centroids[c][1])),
                areas[c] if areas is not None else None,
            )

        return self._observed()
