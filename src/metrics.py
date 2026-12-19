import numpy as np
import pandas as pd


def compute_psd_summary(particles: list[dict], use_microns: bool = False) -> dict:
    """Compute industry-standard Particle Size Distribution (PSD) metrics."""
    if not particles:
        return {
            "count": 0,
            "mean_diameter": 0.0,
            "std_diameter": 0.0,
            "min_diameter": 0.0,
            "max_diameter": 0.0,
            "d10": 0.0,
            "d50": 0.0,
            "d90": 0.0,
            "span": 0.0,
            "mean_circularity": 0.0,
            "unit": "µm" if use_microns else "px",
        }

    key = "eq_diameter_um" if use_microns else "eq_diameter_px"
    diameters = np.array([p[key] for p in particles], dtype=np.float64)
    circularities = np.array([p["circularity"] for p in particles], dtype=np.float64)

    d10, d50, d90 = np.percentile(diameters, [10, 50, 90])
    span = float((d90 - d10) / d50) if d50 > 0 else 0.0

    return {
        "count": int(len(particles)),
        "mean_diameter": round(float(np.mean(diameters)), 2),
        "std_diameter": round(float(np.std(diameters)), 2),
        "min_diameter": round(float(np.min(diameters)), 2),
        "max_diameter": round(float(np.max(diameters)), 2),
        "d10": round(float(d10), 2),
        "d50": round(float(d50), 2),
        "d90": round(float(d90), 2),
        "span": round(span, 3),
        "mean_circularity": round(float(np.mean(circularities)), 3),
        "unit": "µm" if use_microns else "px",
    }


def extract_particle_metrics(
    contour: np.ndarray,
    particle_id: int,
    um_per_px: float | None = None,
) -> dict:
    """Compute geometric and morphological features for a single contour."""
    area = float(cv2_contour_area(contour))
    perimeter = float(cv2_arc_length(contour))
    x, y, w, h = cv2_bounding_rect(contour)

    eq_diameter_px = float(np.sqrt(4.0 * area / np.pi))
    circularity = float((4.0 * np.pi * area) / (perimeter ** 2)) if perimeter > 0 else 0.0
    circularity = min(circularity, 1.0)
    aspect_ratio = float(max(w, h) / min(w, h)) if min(w, h) > 0 else 1.0

    hull_area = float(cv2_hull_area(contour))
    solidity = float(area / hull_area) if hull_area > 0 else 0.0

    metrics = {
        "id": int(particle_id),
        "area_px": round(area, 2),
        "perimeter_px": round(perimeter, 2),
        "eq_diameter_px": round(eq_diameter_px, 2),
        "width_px": int(w),
        "height_px": int(h),
        "aspect_ratio": round(aspect_ratio, 3),
        "circularity": round(circularity, 3),
        "solidity": round(solidity, 3),
        "centroid_x": int(x + w / 2),
        "centroid_y": int(y + h / 2),
    }

    if um_per_px is not None and um_per_px > 0:
        metrics["eq_diameter_um"] = round(eq_diameter_px * um_per_px, 2)
        metrics["area_um2"] = round(area * (um_per_px ** 2), 2)

    return metrics


def particles_to_dataframe(particles: list[dict]) -> pd.DataFrame:
    """Convert particle metric dictionaries to a sorted DataFrame."""
    if not particles:
        return pd.DataFrame()
    return pd.DataFrame(particles).sort_values("id").reset_index(drop=True)


# Lazy OpenCV imports keep metrics.py lightweight and easy to unit-test
def cv2_contour_area(contour: np.ndarray) -> float:
    import cv2
    return cv2.contourArea(contour)


def cv2_arc_length(contour: np.ndarray) -> float:
    import cv2
    return cv2.arcLength(contour, True)


def cv2_bounding_rect(contour: np.ndarray) -> tuple[int, int, int, int]:
    import cv2
    return cv2.boundingRect(contour)


def cv2_hull_area(contour: np.ndarray) -> float:
    import cv2
    hull = cv2.convexHull(contour)
    return cv2.contourArea(hull)
