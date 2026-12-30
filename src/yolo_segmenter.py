import os
import shutil
import sys
import urllib.request
from pathlib import Path
import cv2
import numpy as np

from src.metrics import compute_psd_summary, extract_particle_metrics

_MODEL_CACHE: dict[tuple[str, str], object] = {}


def _get_device() -> str:
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


WEIGHTS_RELEASE_BASE = (
    "https://github.com/shivangy16/Real-Time-CV-Object-Particle-Analyzer"
    "/releases/download/v1.0-weights"
)
CUSTOM_MODEL_PATH = Path("models/particle_yolov8n_seg.pt")
CUSTOM_MODEL_V2_PATH = Path("models/particle_yolov8n_seg_v2.pt")


def _ensure_weights(path: Path, timeout: float = 60.0) -> bool:
    """Download custom weights from GitHub Releases if missing locally."""
    if path.exists() and path.stat().st_size > 1_000_000:
        return True
    if os.environ.get("PARTICLE_NO_DOWNLOAD") == "1":
        return False
    url = f"{WEIGHTS_RELEASE_BASE}/{path.name}"
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "particle-analyzer"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as f:
            shutil.copyfileobj(resp, f)
        if tmp_path.stat().st_size < 1_000_000:
            raise ValueError(f"Downloaded file too small ({tmp_path.stat().st_size} bytes)")
        tmp_path.replace(path)
        return True
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        print(f"[yolo_segmenter] Could not download {url}: {exc}", file=sys.stderr)
        return False


def resolve_default_model() -> str:
    return str(CUSTOM_MODEL_PATH) if CUSTOM_MODEL_PATH.exists() else "yolov8n-seg.pt"


def resolve_model_path(version: str = "v2", allow_download: bool = True) -> str:
    """Resolve custom weights by version ('v2' or 'v1'), downloading from Releases if missing."""
    if version == "v2":
        if CUSTOM_MODEL_V2_PATH.exists():
            return str(CUSTOM_MODEL_V2_PATH)
        if allow_download and _ensure_weights(CUSTOM_MODEL_V2_PATH):
            return str(CUSTOM_MODEL_V2_PATH)
    if CUSTOM_MODEL_PATH.exists():
        return str(CUSTOM_MODEL_PATH)
    if allow_download and _ensure_weights(CUSTOM_MODEL_PATH):
        return str(CUSTOM_MODEL_PATH)
    return "yolov8n-seg.pt"


def _load_model(model_name: str | None = None, device: str | None = None):
    from ultralytics import YOLO

    chosen = model_name or resolve_default_model()
    target_device = device or _get_device()
    key = (chosen, target_device)
    if key not in _MODEL_CACHE:
        model = YOLO(chosen)
        _MODEL_CACHE[key] = model
    return _MODEL_CACHE[key], target_device


def suppress_contained_contours(
    contours: list[np.ndarray],
    thresh: float | None = 0.85,
    areas: list[float] | None = None,
) -> tuple[list[int], int]:
    """Drop smaller contours mostly contained inside a larger contour (larger-wins).

    Uses bounding-box pre-filtering and tight ROI rasterization to avoid full-frame masks.
    Returns (kept_indices_in_original_order, dropped_count).
    """
    if thresh is None:
        return list(range(len(contours))), 0
    if not (0.0 < thresh <= 1.0):
        raise ValueError(f"containment thresh must be in (0, 1], got {thresh}")
    if len(contours) <= 1:
        return list(range(len(contours))), 0

    area_vals = [float(cv2.contourArea(c)) for c in contours] if areas is None else [float(a) for a in areas]
    bboxes = [cv2.boundingRect(c) for c in contours]
    order = sorted(range(len(contours)), key=lambda i: area_vals[i], reverse=True)

    kept: list[int] = []
    dropped = 0
    for i in order:
        xi, yi, wi, hi = bboxes[i]
        if wi <= 0 or hi <= 0 or area_vals[i] <= 0.0:
            kept.append(i)
            continue
        x2i, y2i = xi + wi, yi + hi
        m_i = None
        px_i = 0
        contained = False
        for k in kept:
            xk, yk, wk, hk = bboxes[k]
            ix1, iy1 = max(xi, xk), max(yi, yk)
            ix2, iy2 = min(x2i, xk + wk), min(y2i, yk + hk)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            if m_i is None:
                m_i = np.zeros((hi, wi), dtype=np.uint8)
                cv2.fillPoly(m_i, [contours[i] - np.array([[[xi, yi]]], dtype=np.int32)], 1)
                px_i = int(np.count_nonzero(m_i))
                if px_i == 0:
                    break
            bbox_inter = (ix2 - ix1) * (iy2 - iy1)
            if bbox_inter < thresh * px_i:
                continue
            sub_i = m_i[iy1 - yi:iy2 - yi, ix1 - xi:ix2 - xi]
            m_k = np.zeros((iy2 - iy1, ix2 - ix1), dtype=np.uint8)
            cv2.fillPoly(m_k, [contours[k] - np.array([[[ix1, iy1]]], dtype=np.int32)], 1)
            inter = int(np.count_nonzero(sub_i & m_k))
            if inter / px_i >= thresh:
                contained = True
                break
        if contained:
            dropped += 1
        else:
            kept.append(i)

    return sorted(kept), dropped


def segment_yolo(
    image_bgr: np.ndarray,
    model_name: str | None = None,
    conf: float = 0.25,
    min_area: float = 100.0,
    um_per_px: float | None = None,
    draw: bool = True,
    containment_thresh: float | None = None,
) -> tuple[np.ndarray, list[dict], np.ndarray, str]:
    """Run YOLOv8-seg instance segmentation with batched CPU transfers and polygon extraction.

    containment_thresh: optional (0, 1] ratio for opt-in larger-wins nested mask suppression
    (recommended: 0.85 for glare-heavy scenes like coins; default None preserves v2 val F1 & speed).
    """
    if containment_thresh is not None and not (0.0 < containment_thresh <= 1.0):
        raise ValueError(f"containment_thresh must be in (0, 1], got {containment_thresh}")

    model, device = _load_model(model_name=model_name)
    results = model.predict(source=image_bgr, conf=conf, device=device, verbose=False)
    result = results[0]

    device_label = "GPU (CUDA)" if device == "0" else "CPU"
    annotated = image_bgr.copy() if draw else image_bgr
    combined_mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    particles: list[dict] = []

    if result.masks is None or len(result.masks.xy) == 0:
        return annotated, particles, combined_mask, device_label

    # Single batched host transfer for metadata (eliminates per-particle CUDA syncs)
    names = result.names
    boxes = result.boxes
    cls_ids = boxes.cls.cpu().numpy().astype(np.int32) if boxes is not None else np.empty(0, dtype=np.int32)
    confs = boxes.conf.cpu().numpy() if boxes is not None else np.empty(0, dtype=np.float32)

    candidates: list[tuple[np.ndarray, float, str, float]] = []
    for i, poly in enumerate(result.masks.xy):
        if len(poly) < 3:
            continue
        cnt = np.round(poly).astype(np.int32).reshape(-1, 1, 2)
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue
        cls_id = int(cls_ids[i]) if i < len(cls_ids) else -1
        score = float(confs[i]) if i < len(confs) else 0.0
        label = names.get(cls_id, "obj")
        candidates.append((cnt, area, label, score))

    if containment_thresh is not None and len(candidates) > 1:
        keep_idx, _ = suppress_contained_contours(
            [c[0] for c in candidates],
            thresh=containment_thresh,
            areas=[c[1] for c in candidates],
        )
        candidates = [candidates[k] for k in keep_idx]

    valid_contours: list[np.ndarray] = []
    rng = np.random.default_rng(42)
    for idx, (cnt, _, label, score) in enumerate(candidates, start=1):
        metrics = extract_particle_metrics(cnt, idx, um_per_px=um_per_px, image_shape=image_bgr.shape)
        metrics["class"] = label
        metrics["confidence"] = round(score, 3)

        valid_contours.append(cnt)
        particles.append(metrics)

        if draw:
            color = tuple(int(c) for c in rng.integers(40, 230, size=3))
            cv2.drawContours(annotated, [cnt], -1, color, 2)
            x, y, bw, bh = cv2.boundingRect(cnt)
            cv2.rectangle(annotated, (x, y), (x + bw, y + bh), color, 1)
            cv2.putText(
                annotated,
                f"#{idx} {label} {score:.2f}",
                (x, max(y - 6, 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1,
                cv2.LINE_AA,
            )

    if valid_contours:
        cv2.fillPoly(combined_mask, valid_contours, 255)

    return annotated, particles, combined_mask, device_label


def main() -> None:
    import time

    test_img = Path("data/raw/clean_particles.png")
    if not test_img.exists():
        raise FileNotFoundError("Run 'python -m src.generate_samples' first.")

    img = cv2.imread(str(test_img))
    _, _, _, dev = segment_yolo(img, conf=0.25)

    t0 = time.perf_counter()
    _, particles, _, _ = segment_yolo(img, conf=0.25)
    dt_ms = (time.perf_counter() - t0) * 1000

    summary = compute_psd_summary(particles)
    print(f"YOLOv8-seg ready on {dev} | End-to-end: {dt_ms:.1f} ms | Detected: {summary['count']}")


if __name__ == "__main__":
    main()
