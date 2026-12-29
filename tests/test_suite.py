from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import pytest

from src.cli import build_parser, run_cli
from src.metrics import compute_psd_summary, extract_particle_metrics
from src.segmenter import segment_contours, segment_watershed
from src.tracker import KalmanHungarianTracker


def test_empty_psd_summary():
    s = compute_psd_summary([], use_microns=True, exclude_border=True)
    assert s["count"] == 0
    assert s["d32"] == 0.0
    assert s["d43"] == 0.0
    assert s["unit"] == "µm"


def test_moment_weighted_psd_exact_values():
    particles = [
        {"eq_diameter_px": 10.0, "circularity": 0.9, "touches_border": False},
        {"eq_diameter_px": 20.0, "circularity": 0.9, "touches_border": False},
        {"eq_diameter_px": 40.0, "circularity": 0.9, "touches_border": False},
    ]
    s = compute_psd_summary(particles)
    # Exact: D32 = 73000/2100 = 34.7619..., D43 = 2730000/73000 = 37.3972...
    assert s["d32"] == pytest.approx(34.76, abs=0.01)
    assert s["d43"] == pytest.approx(37.40, abs=0.01)
    assert s["d43"] >= s["d32"] >= s["mean_diameter"]


def test_border_detection_and_exclusion():
    # Contour touching left edge (x=0) vs interior circle
    edge_cnt = np.array([[[0, 20]], [[18, 20]], [[18, 40]], [[0, 40]]], dtype=np.int32)
    inner_cnt = np.array([[[40, 40]], [[60, 40]], [[60, 60]], [[40, 60]]], dtype=np.int32)

    p_edge = extract_particle_metrics(edge_cnt, 1, image_shape=(100, 100), border_margin=2)
    p_inner = extract_particle_metrics(inner_cnt, 2, image_shape=(100, 100), border_margin=2)
    assert p_edge["touches_border"] is True
    assert p_inner["touches_border"] is False

    s_all = compute_psd_summary([p_edge, p_inner], exclude_border=False)
    s_flt = compute_psd_summary([p_edge, p_inner], exclude_border=True)
    assert s_all["count"] == 2 and s_all["border_excluded"] == 0
    assert s_flt["count"] == 1 and s_flt["border_excluded"] == 1


def test_tracker_crossing_occlusion_zero_id_switches():
    tracker = KalmanHungarianTracker(max_disappeared=10, max_distance=60.0)
    gt_tracks = {0: None, 1: None}
    id_switches = 0

    for t in range(25):
        p0 = (100.0 + t * 12.0, 200.0 + np.sin(t * 0.2) * 5.0)
        p1 = (340.0 - t * 12.0, 200.0 - np.sin(t * 0.2) * 5.0)
        dets = [] if t == 10 else [p0, p1]
        active = tracker.update(dets)
        if t == 10 or not active:
            continue
        for gt_idx, gt_pt in enumerate((p0, p1)):
            best_tid = min(active, key=lambda tid: np.hypot(active[tid][0] - gt_pt[0], active[tid][1] - gt_pt[1]))
            if gt_tracks[gt_idx] is None:
                gt_tracks[gt_idx] = best_tid
            elif gt_tracks[gt_idx] != best_tid:
                id_switches += 1
                gt_tracks[gt_idx] = best_tid

    assert tracker.unique_count == 2
    assert id_switches == 0


def test_tracker_min_hits_suppresses_clutter():
    tracker = KalmanHungarianTracker(min_hits=3, max_disappeared=5, max_distance=40.0)
    # Single-frame glare spike at frame 0
    assert tracker.update([(300.0, 300.0)]) == {}
    assert tracker.update([]) == {}
    assert tracker.unique_count == 0
    # Real persistent particle confirmed on frame 3
    for i in range(3):
        out = tracker.update([(100.0 + i * 5.0, 100.0)])
    assert len(out) == 1
    assert tracker.unique_count == 1


def test_tracker_area_prevents_swap_and_validates_inputs():
    tracker = KalmanHungarianTracker(min_hits=1, max_distance=50.0, area_weight=25.0)
    with pytest.raises(ValueError):
        tracker.update([(10.0, 10.0)], areas=[100.0, 200.0])

    # Small (200) and large (2000) particles converge close together
    t_init = tracker.update([(100.0, 100.0), (130.0, 100.0)], areas=[200.0, 2000.0])
    ids_by_x = sorted(t_init.items(), key=lambda kv: kv[1][0])
    small_id, large_id = ids_by_x[0][0], ids_by_x[1][0]

    # Swap x positions slightly while keeping sizes distinct
    t_next = tracker.update([(112.0, 100.0), (118.0, 100.0)], areas=[2000.0, 200.0])
    assert t_next[small_id][0] == pytest.approx(118.0, abs=8.0)
    assert t_next[large_id][0] == pytest.approx(112.0, abs=8.0)


def test_kalman_joseph_covariance_stays_symmetric_psd():
    rng = np.random.default_rng(0)
    tracker = KalmanHungarianTracker(min_hits=1, max_distance=60.0)
    for step in range(200):
        z = (50.0 + step * 3.0 + float(rng.normal(0, 1.5)), 80.0 + float(rng.normal(0, 1.5)))
        tracker.update([z])
        for tr in tracker.tracks.values():
            assert np.allclose(tr.P, tr.P.T, atol=1e-9)
            assert float(np.linalg.eigvalsh(tr.P).min()) >= -1e-9


def test_segmentation_regressions_and_cli(tmp_path: Path):
    clean = Path("data/raw/clean_particles.png")
    noisy = Path("data/raw/noisy_particles.png")
    overlap = Path("data/raw/overlapping_particles.png")
    if not (clean.exists() and noisy.exists() and overlap.exists()):
        pytest.skip("Synthetic samples missing; run python -m src.generate_samples")

    _, c_clean, _ = segment_contours(cv2.imread(str(clean)), min_area=100)
    _, w_noisy, _ = segment_watershed(cv2.imread(str(noisy)), min_area=100, min_distance=13)
    _, c_ov, _ = segment_contours(cv2.imread(str(overlap)), min_area=100)
    _, w_ov, _ = segment_watershed(cv2.imread(str(overlap)), min_area=100, min_distance=13, um_per_px=0.5)

    assert len(c_clean) == 12
    assert len(w_noisy) == 10
    assert len(c_ov) == 4
    assert len(w_ov) == 10
    assert all("touches_border" in p for p in w_ov)

    # Headless CLI smoke test on overlapping sample
    out_dir = tmp_path / "cli_out"
    args = build_parser().parse_args([
        "--input", str(overlap),
        "--engine", "watershed",
        "--um-per-px", "0.5",
        "--exclude-border",
        "--save-annotated",
        "--output-dir", str(out_dir),
    ])
    payload = run_cli(args)
    assert payload["images_processed"] == 1
    assert (out_dir / "summary.csv").exists()
    assert (out_dir / "particles.csv").exists()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "annotated" / "overlapping_particles_watershed.png").exists()
    df = pd.read_csv(out_dir / "summary.csv")
    assert int(df.loc[0, "count"]) == 10
    assert float(df.loc[0, "d43"]) >= float(df.loc[0, "d32"]) > 0.0
def test_containment_suppression_larger_wins():
    import numpy as np
    import pytest
    from src.yolo_segmenter import suppress_contained_contours

    def rect(x1, y1, x2, y2):
        return np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], dtype=np.int32)

    outer = rect(10, 10, 110, 110)       # area 10000
    inner = rect(30, 30, 60, 60)         # area 900, 100% inside outer
    partial = rect(95, 10, 165, 110)     # partially overlaps outer (15/70 = 0.21)
    separate = rect(200, 200, 250, 250)  # disjoint

    contours = [inner, outer, partial, separate]  # inner deliberately first

    kept_off, dropped_off = suppress_contained_contours(contours, thresh=None)
    assert kept_off == [0, 1, 2, 3]
    assert dropped_off == 0

    kept, dropped = suppress_contained_contours(contours, thresh=0.85)
    assert kept == [1, 2, 3]
    assert dropped == 1

    with pytest.raises(ValueError):
        suppress_contained_contours(contours, thresh=0.0)
    with pytest.raises(ValueError):
        suppress_contained_contours(contours, thresh=1.2)
def test_min_area_rect_rotation_invariant_aspect_ratio():
    import numpy as np
    import pytest
    from src.metrics import extract_particle_metrics

    base = np.array([[-60, -15], [60, -15], [60, 15], [-60, 15]], dtype=np.float64)
    center = np.array([200.0, 200.0])

    for deg in (0, 30, 45, 90):
        rad = np.radians(deg)
        rot = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
        pts = np.round(base @ rot.T + center).astype(np.int32).reshape(-1, 1, 2)
        m = extract_particle_metrics(pts, particle_id=1, um_per_px=0.5, image_shape=(400, 400, 3))

        assert m["major_axis_px"] == pytest.approx(120.0, abs=2.0)
        assert m["minor_axis_px"] == pytest.approx(30.0, abs=2.0)
        assert m["aspect_ratio"] == pytest.approx(4.0, rel=0.05)
        assert m["major_axis_um"] == pytest.approx(60.0, abs=1.0)
        assert m["minor_axis_um"] == pytest.approx(15.0, abs=1.0)
        assert 0.0 <= m["orientation_deg"] < 180.0
        if deg == 45:
            # Upright bounding box collapses diagonally rotated rod to ~1.0
            assert m["bbox_aspect_ratio"] == pytest.approx(1.0, abs=0.08)

    # Degenerate collinear contour must not divide by zero
    collinear = np.array([[[10, 10]], [[20, 10]], [[30, 10]]], dtype=np.int32)
    md = extract_particle_metrics(collinear, particle_id=2)
    assert np.isfinite(md["aspect_ratio"])


def test_cli_containment_thresh_validation(tmp_path):
    import cv2
    import numpy as np
    import pytest
    from src.cli import build_parser, run_cli

    img_path = tmp_path / "dot.png"
    img = np.full((120, 120, 3), 240, dtype=np.uint8)
    cv2.circle(img, (60, 60), 15, (30, 30, 30), -1)
    cv2.imwrite(str(img_path), img)

    parser = build_parser()
    args_default = parser.parse_args(["--input", str(img_path)])
    assert args_default.containment_thresh is None

    args_ok = parser.parse_args([
        "--input", str(img_path),
        "--engine", "watershed",
        "--output-dir", str(tmp_path / "out"),
        "--containment-thresh", "0.85",
    ])
    assert args_ok.containment_thresh == pytest.approx(0.85)
    payload = run_cli(args_ok)
    assert payload["containment_thresh"] == pytest.approx(0.85)

    for bad in ("0.0", "1.5"):
        args_bad = parser.parse_args([
            "--input", str(img_path),
            "--output-dir", str(tmp_path / "out_bad"),
            "--containment-thresh", bad,
        ])
        with pytest.raises(ValueError):
            run_cli(args_bad)
