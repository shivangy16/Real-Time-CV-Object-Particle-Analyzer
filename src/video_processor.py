import time
from typing import Iterator
import cv2
import numpy as np

from src.metrics import compute_psd_summary
from src.segmenter import segment_contours, segment_watershed
from src.tracker import KalmanHungarianTracker
from src.yolo_segmenter import resolve_model_path, segment_yolo


def process_frame(
    frame_bgr: np.ndarray,
    seg_mode: str = "Contours (Separated)",
    min_area: float = 100.0,
    min_distance: int = 13,
    blur_kernel: int = 5,
    method: str = "otsu",
    dark_objects: bool = True,
    um_per_px: float | None = None,
    conf: float = 0.25,
    yolo_version: str = "v2",
    exclude_border: bool = False,
    containment_thresh: float | None = None,
) -> tuple[np.ndarray, dict, list[dict]]:
    """Run segmentation on a single frame and return annotated image, summary, and particles."""
    if seg_mode.startswith("YOLOv8-seg"):
        model_path = resolve_model_path(version=yolo_version)
        annotated, particles, _, _ = segment_yolo(
            frame_bgr,
            model_name=model_path,
            conf=conf,
            min_area=min_area,
            um_per_px=um_per_px,
            containment_thresh=containment_thresh,
        )
    elif seg_mode.startswith("Watershed"):
        annotated, particles, _ = segment_watershed(
            frame_bgr,
            min_area=min_area,
            min_distance=min_distance,
            blur_kernel=blur_kernel,
            method=method,
            dark_objects=dark_objects,
            um_per_px=um_per_px,
        )
    else:
        annotated, particles, _ = segment_contours(
            frame_bgr,
            min_area=min_area,
            blur_kernel=blur_kernel,
            method=method,
            dark_objects=dark_objects,
            um_per_px=um_per_px,
        )

    use_microns = um_per_px is not None and um_per_px > 0
    summary = compute_psd_summary(
        particles,
        use_microns=use_microns,
        exclude_border=exclude_border,
    )
    return annotated, summary, particles


def _draw_tracks(annotated: np.ndarray, tracker: KalmanHungarianTracker) -> None:
    """Draw motion trails and persistent track IDs onto the annotated frame."""
    for tid, tr in tracker.tracks.items():
        if tr.disappeared > 0 or not tr.confirmed:
            continue
        pts = list(tr.history)
        if len(pts) >= 2:
            for i in range(1, len(pts)):
                cv2.line(annotated, pts[i - 1], pts[i], (0, 215, 255), 2, cv2.LINE_AA)
        cx, cy = int(tr.centroid[0]), int(tr.centroid[1])
        cv2.circle(annotated, (cx, cy), 4, (0, 215, 255), -1)
        cv2.putText(
            annotated,
            f"T{tid}",
            (cx + 6, max(cy - 6, 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 215, 255),
            1,
            cv2.LINE_AA,
        )


def stream_video(
    source: int | str,
    seg_mode: str = "Contours (Separated)",
    min_area: float = 100.0,
    min_distance: int = 13,
    blur_kernel: int = 5,
    method: str = "otsu",
    dark_objects: bool = True,
    um_per_px: float | None = None,
    conf: float = 0.25,
    max_frames: int = 300,
    enable_tracking: bool = True,
    yolo_version: str = "v2",
    exclude_border: bool = False,
    containment_thresh: float | None = None,
) -> Iterator[tuple[int, np.ndarray, dict, float]]:
    """Yield (frame_index, annotated_bgr, psd_summary, fps) from a video file or webcam."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    tracker = (
        KalmanHungarianTracker(max_disappeared=8, max_distance=55.0, min_hits=3, area_weight=25.0)
        if enable_tracking
        else None
    )

    try:
        frame_idx = 0
        while frame_idx < max_frames:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break

            annotated, summary, particles = process_frame(
                frame,
                seg_mode=seg_mode,
                min_area=min_area,
                min_distance=min_distance,
                blur_kernel=blur_kernel,
                method=method,
                dark_objects=dark_objects,
                um_per_px=um_per_px,
                conf=conf,
                yolo_version=yolo_version,
                exclude_border=exclude_border,
                containment_thresh=containment_thresh,
            )

            if tracker is not None:
                # Track all detections (including edge arrivals) so tracks confirm cleanly
                centroids = [
                    (p["centroid_x"], p["centroid_y"]) if isinstance(p, dict) else (p.cx, p.cy)
                    for p in particles
                ]
                areas = [
                    float(p["area_px"]) if isinstance(p, dict) else float(p.area)
                    for p in particles
                ]
                tracker.update(centroids, areas=areas)
                _draw_tracks(annotated, tracker)
                summary["unique_count"] = tracker.unique_count
            else:
                summary["unique_count"] = summary["count"]

            dt = time.perf_counter() - t0
            fps = 1.0 / dt if dt > 0 else 0.0
            unit = summary["unit"]

            # Overlay live HUD on top-left corner
            cv2.rectangle(annotated, (8, 8), (370, 108), (20, 20, 20), -1)
            cv2.putText(
                annotated,
                f"FPS: {fps:.1f} | Count: {summary['count']}",
                (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.54,
                (0, 255, 120),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                f"Unique Tracked: {summary['unique_count']} | Edge Excl: {summary['border_excluded']}",
                (16, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 215, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                f"D50: {summary['d50']} {unit} | Span: {summary['span']}",
                (16, 72),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                f"D[3,2]: {summary['d32']} | D[4,3]: {summary['d43']} {unit}",
                (16, 94),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (210, 230, 255),
                1,
                cv2.LINE_AA,
            )

            frame_idx += 1
            yield frame_idx, annotated, summary, fps
    finally:
        cap.release()
