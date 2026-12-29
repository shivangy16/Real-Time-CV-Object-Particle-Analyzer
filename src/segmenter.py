from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from src.metrics import compute_psd_summary, extract_particle_metrics
from src.preprocessor import preprocess_image


def _draw_particle(
    annotated: np.ndarray,
    contour: np.ndarray,
    metrics: dict,
    color: tuple[int, int, int] = (0, 200, 0),
) -> None:
    x, y, w, h = cv2.boundingRect(contour)
    cv2.drawContours(annotated, [contour], -1, color, 2)
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 80, 0), 1)
    cv2.putText(
        annotated,
        f"#{metrics['id']}",
        (metrics["centroid_x"] - 10, metrics["centroid_y"] + 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 0, 220),
        1,
        cv2.LINE_AA,
    )


def segment_contours(
    image_bgr: np.ndarray,
    min_area: float = 100.0,
    blur_kernel: int = 5,
    method: str = "otsu",
    dark_objects: bool = True,
    um_per_px: float | None = None,
) -> tuple[np.ndarray, list[dict], np.ndarray]:
    """Segment separated particles using OpenCV external contours."""
    mask = preprocess_image(
        image_bgr,
        blur_kernel=blur_kernel,
        method=method,
        dark_objects=dark_objects,
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    annotated = image_bgr.copy()
    particles = []
    idx = 1

    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        metrics = extract_particle_metrics(cnt, idx, um_per_px=um_per_px, image_shape=image_bgr.shape)
        _draw_particle(annotated, cnt, metrics)
        particles.append(metrics)
        idx += 1

    return annotated, particles, mask


def segment_watershed(
    image_bgr: np.ndarray,
    min_area: float = 100.0,
    min_distance: int = 13,
    blur_kernel: int = 5,
    method: str = "otsu",
    dark_objects: bool = True,
    um_per_px: float | None = None,
) -> tuple[np.ndarray, list[dict], np.ndarray]:
    """Segment touching/overlapping particles using distance-transform Watershed."""
    mask = preprocess_image(
        image_bgr,
        blur_kernel=blur_kernel,
        method=method,
        dark_objects=dark_objects,
    )
    distance = ndi.distance_transform_edt(mask)
    distance_smooth = ndi.gaussian_filter(distance, sigma=1.0)
    coords = peak_local_max(distance_smooth, min_distance=min_distance, labels=mask)

    local_max_mask = np.zeros(distance.shape, dtype=bool)
    if len(coords) > 0:
        local_max_mask[tuple(coords.T)] = True
    markers, _ = ndi.label(local_max_mask)
    labels = watershed(-distance_smooth, markers, mask=mask)

    annotated = image_bgr.copy()
    rng = np.random.default_rng(123)
    particles = []
    idx = 1

    for label_id in np.unique(labels):
        if label_id == 0:
            continue
        single_mask = np.uint8(labels == label_id) * 255
        contours, _ = cv2.findContours(single_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cnt) < min_area:
            continue

        metrics = extract_particle_metrics(cnt, idx, um_per_px=um_per_px, image_shape=image_bgr.shape)
        color = tuple(int(c) for c in rng.integers(40, 220, size=3))
        _draw_particle(annotated, cnt, metrics, color=color)
        particles.append(metrics)
        idx += 1

    return annotated, particles, mask


def main() -> None:
    overlap_path = Path("data/raw/overlapping_particles.png")
    if not overlap_path.exists():
        raise FileNotFoundError("Run 'python -m src.generate_samples' first.")

    img = cv2.imread(str(overlap_path))
    _, c_particles, _ = segment_contours(img)
    w_annotated, w_particles, _ = segment_watershed(img, min_distance=13)

    out_dir = Path("data/outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "overlapping_watershed.png"), w_annotated)

    summary = compute_psd_summary(w_particles)
    print(f"Contours detected:  {len(c_particles)} blobs (merged)")
    print(f"Watershed detected: {len(w_particles)} individual particles")
    print(f"PSD Summary (px): D10={summary['d10']}, D50={summary['d50']}, D90={summary['d90']}, Span={summary['span']}")
    print(f"Mean Circularity: {summary['mean_circularity']}")


if __name__ == "__main__":
    main()
