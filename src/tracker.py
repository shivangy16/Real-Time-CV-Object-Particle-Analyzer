from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import numpy as np


@dataclass
class Track:
    track_id: int
    centroid: tuple[float, float]
    last_diameter_px: float
    diameters: list[float] = field(default_factory=list)
    trail: deque[tuple[int, int]] = field(default_factory=lambda: deque(maxlen=25))
    missed: int = 0
    hits: int = 1


class CentroidTracker:
    """Lightweight multi-object tracker using greedy nearest-neighbor centroid matching."""

    def __init__(self, max_distance: float = 55.0, max_missed: int = 8) -> None:
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.next_id = 1
        self.tracks: dict[int, Track] = {}
        self.completed_diameters: list[float] = []

    @property
    def unique_count(self) -> int:
        return self.next_id - 1

    def update(self, particles: list[dict]) -> list[dict]:
        """Assign persistent `track_id` to each particle dict and return updated list."""
        if not particles:
            self._age_all()
            return particles

        det_centroids = [(float(p["centroid_x"]), float(p["centroid_y"])) for p in particles]
        track_ids = list(self.tracks.keys())

        if not track_ids:
            for p, c in zip(particles, det_centroids):
                self._create_track(p, c)
            return particles

        # Distance matrix (num_tracks x num_dets)
        dist_mat = np.zeros((len(track_ids), len(det_centroids)), dtype=np.float32)
        for r, tid in enumerate(track_ids):
            tx, ty = self.tracks[tid].centroid
            for c, (dx, dy) in enumerate(det_centroids):
                dist_mat[r, c] = math.hypot(tx - dx, ty - dy)

        matched_tracks = set()
        matched_dets = set()

        # Greedy closest-pair matching
        order = np.argsort(dist_mat, axis=None)
        num_dets = len(det_centroids)
        for flat_idx in order:
            r = int(flat_idx // num_dets)
            c = int(flat_idx % num_dets)
            if r in matched_tracks or c in matched_dets:
                continue
            if dist_mat[r, c] > self.max_distance:
                break

            tid = track_ids[r]
            tr = self.tracks[tid]
            p = particles[c]
            cx, cy = det_centroids[c]

            tr.centroid = (cx, cy)
            tr.last_diameter_px = float(p["eq_diameter_px"])
            tr.diameters.append(tr.last_diameter_px)
            tr.trail.append((int(cx), int(cy)))
            tr.missed = 0
            tr.hits += 1

            p["track_id"] = tid
            p["track_mean_diameter_px"] = round(float(np.mean(tr.diameters)), 2)

            matched_tracks.add(r)
            matched_dets.add(c)

        # Age unmatched tracks
        for r, tid in enumerate(track_ids):
            if r not in matched_tracks:
                self.tracks[tid].missed += 1
                if self.tracks[tid].missed > self.max_missed:
                    tr = self.tracks.pop(tid)
                    if tr.diameters:
                        self.completed_diameters.append(float(np.mean(tr.diameters)))

        # Create tracks for unmatched detections
        for c, (p, cx_cy) in enumerate(zip(particles, det_centroids)):
            if c not in matched_dets:
                self._create_track(p, cx_cy)

        return particles

    def _create_track(self, particle: dict, centroid: tuple[float, float]) -> None:
        tid = self.next_id
        self.next_id += 1
        d = float(particle["eq_diameter_px"])
        tr = Track(
            track_id=tid,
            centroid=centroid,
            last_diameter_px=d,
            diameters=[d],
            trail=deque([(int(centroid[0]), int(centroid[1]))], maxlen=25),
        )
        self.tracks[tid] = tr
        particle["track_id"] = tid
        particle["track_mean_diameter_px"] = round(d, 2)

    def _age_all(self) -> None:
        to_remove = []
        for tid, tr in self.tracks.items():
            tr.missed += 1
            if tr.missed > self.max_missed:
                to_remove.append(tid)
        for tid in to_remove:
            tr = self.tracks.pop(tid)
            if tr.diameters:
                self.completed_diameters.append(float(np.mean(tr.diameters)))
