import cv2
import numpy as np
import pandas as pd


def compute_psd_summary(
    particles: list[dict],
    use_microns: bool = False,
    exclude_border: bool = False,
) -> dict:
    """Compute number- and moment-weighted Particle Size Distribution (PSD) metrics."""
    unit = "µm" if use_microns else "px"
    filtered = [p for p in particles if not p.get("touches_border", False)] if exclude_border else particles
    border_excluded = len(particles) - len(filtered)

    if not filtered:
        return {
            "count": 0,
            "border_excluded": int(border_excluded),
            "mean_diameter": 0.0,
            "std_diameter": 0.0,
            "min_diameter": 0.0,
            "max_diameter": 0.0,
            "d10": 0.0,
            "d50": 0.0,
            "d90": 0.0,
            "d32": 0.0,
            "d43": 0.0,
            "span": 0.0,
            "mean_circularity": 0.0,
            "unit": unit,
        }

    key = "eq_diameter_um" if use_microns else "eq_diameter_px"
    diameters = np.array([p[key] for p in filtered], dtype=np.float64)
    circularities = np.array([p["circularity"] for p in filtered], dtype=np.float64)

    d10, d50, d90 = np.percentile(diameters, [10, 50, 90])
    span = float((d90 - d10) / d50) if d50 > 0 else 0.0

    # Moment-weighted diameters: Sauter (D[3,2]) and De Brouckere (D[4,3])
    sum_d2 = float(np.sum(diameters ** 2))
    sum_d3 = float(np.sum(diameters ** 3))
    sum_d4 = float(np.sum(diameters ** 4))
    d32 = float(sum_d3 / sum_d2) if sum_d2 > 0 else 0.0
    d43 = float(sum_d4 / sum_d3) if sum_d3 > 0 else 0.0

    return {
        "count": int(len(filtered)),
        "border_excluded": int(border_excluded),
        "mean_diameter": round(float(np.mean(diameters)), 2),
        "std_diameter": round(float(np.std(diameters)), 2),
        "min_diameter": round(float(np.min(diameters)), 2),
        "max_diameter": round(float(np.max(diameters)), 2),
        "d10": round(float(d10), 2),
        "d50": round(float(d50), 2),
        "d90": round(float(d90), 2),
        "d32": round(float(d32), 2),
        "d43": round(float(d43), 2),
        "span": round(span, 3),
        "mean_circularity": round(float(np.mean(circularities)), 3),
        "unit": unit,
    }


def extract_particle_metrics(
    contour: np.ndarray,
    particle_id: int,
    um_per_px: float | None = None,
    image_shape: tuple[int, ...] | None = None,
    border_margin: int = 2,
) -> dict:
    """Compute geometric, rotation-invariant, and border-touch metrics for one contour."""
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    x, y, w, h = cv2.boundingRect(contour)

    eq_diameter_px = float(np.sqrt(4.0 * area / np.pi))
    circularity = float((4.0 * np.pi * area) / (perimeter ** 2)) if perimeter > 0 else 0.0
    circularity = min(circularity, 1.0)
    bbox_aspect_ratio = float(max(w, h) / min(w, h)) if min(w, h) > 0 else 1.0

    # Rotation-invariant minimum-area bounding rectangle
    rect = cv2.minAreaRect(contour)
    (_, _), (rw, rh), _ = rect
    major_axis_px = float(max(rw, rh))
    minor_axis_px = float(min(rw, rh))
    aspect_ratio = float(major_axis_px / minor_axis_px) if minor_axis_px > 0 else bbox_aspect_ratio

    # Unambiguous major-axis orientation in [0, 180) deg derived from box edges
    if abs(major_axis_px - minor_axis_px) < 1e-6 or major_axis_px == 0.0:
        orientation_deg = 0.0
    else:
        pts = cv2.boxPoints(rect)
        e0 = pts[1] - pts[0]
        e1 = pts[2] - pts[1]
        vec = e0 if float(np.hypot(e0[0], e0[1])) >= float(np.hypot(e1[0], e1[1])) else e1
        orientation_deg = float(np.degrees(np.arctan2(vec[1], vec[0])) % 180.0)
        if round(orientation_deg, 1) >= 180.0:
            orientation_deg = 0.0

    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    solidity = float(area / hull_area) if hull_area > 0 else 0.0

    m = cv2.moments(contour)
    if m["m00"] != 0:
        cx = int(round(m["m10"] / m["m00"]))
        cy = int(round(m["m01"] / m["m00"]))
    else:
        cx = int(x + w / 2)
        cy = int(y + h / 2)

    touches_border = False
    if image_shape is not None:
        img_h, img_w = image_shape[:2]
        touches_border = (
            x <= border_margin
            or y <= border_margin
            or (x + w) >= (img_w - border_margin)
            or (y + h) >= (img_h - border_margin)
        )

    metrics = {
        "id": int(particle_id),
        "area_px": round(area, 2),
        "perimeter_px": round(perimeter, 2),
        "eq_diameter_px": round(eq_diameter_px, 2),
        "width_px": int(w),
        "height_px": int(h),
        "major_axis_px": round(major_axis_px, 2),
        "minor_axis_px": round(minor_axis_px, 2),
        "orientation_deg": round(orientation_deg, 1),
        "aspect_ratio": round(aspect_ratio, 3),
        "bbox_aspect_ratio": round(bbox_aspect_ratio, 3),
        "circularity": round(circularity, 3),
        "solidity": round(solidity, 3),
        "centroid_x": cx,
        "centroid_y": cy,
        "touches_border": bool(touches_border),
    }

    if um_per_px is not None and um_per_px > 0:
        metrics["eq_diameter_um"] = round(eq_diameter_px * um_per_px, 2)
        metrics["area_um2"] = round(area * (um_per_px ** 2), 2)
        metrics["major_axis_um"] = round(major_axis_px * um_per_px, 2)
        metrics["minor_axis_um"] = round(minor_axis_px * um_per_px, 2)

    return metrics


def particles_to_dataframe(particles: list[dict]) -> pd.DataFrame:
    """Convert particle metric dictionaries to a sorted DataFrame."""
    if not particles:
        return pd.DataFrame()
    return pd.DataFrame(particles).sort_values("id").reset_index(drop=True)


# Backwards-compatible wrappers
def cv2_contour_area(contour: np.ndarray) -> float:
    return cv2.contourArea(contour)


def cv2_arc_length(contour: np.ndarray) -> float:
    return cv2.arcLength(contour, True)


def cv2_bounding_rect(contour: np.ndarray) -> tuple[int, int, int, int]:
    return cv2.boundingRect(contour)


def cv2_hull_area(contour: np.ndarray) -> float:
    return cv2.contourArea(cv2.convexHull(contour))
