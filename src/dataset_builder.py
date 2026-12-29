from __future__ import annotations

import math
from pathlib import Path
import cv2
import numpy as np


DATASET_DIR = Path("data/yolo_dataset")
IMG_SIZE = 640


def _ellipse_polygon(
    cx: float,
    cy: float,
    ax: float,
    ay: float,
    angle_deg: float,
    num_pts: int = 24,
) -> np.ndarray:
    """Return Nx2 float32 polygon points for a rotated ellipse."""
    theta = math.radians(angle_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    pts = []
    for i in range(num_pts):
        t = 2.0 * math.pi * i / num_pts
        x = ax * math.cos(t)
        y = ay * math.sin(t)
        rx = cx + x * cos_t - y * sin_t
        ry = cy + x * sin_t + y * cos_t
        pts.append([rx, ry])
    return np.array(pts, dtype=np.float32)


def _add_vignetting(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate realistic uneven microscope illumination."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = w * rng.uniform(0.35, 0.65)
    cy = h * rng.uniform(0.35, 0.65)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    max_dist = math.hypot(w, h) * 0.55
    strength = rng.uniform(0.12, 0.35)
    field = 1.0 - strength * np.clip(dist / max_dist, 0.0, 1.0) ** 1.6
    out = img.astype(np.float32) * field[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _generate_sample(
    rng: np.random.Generator,
    img_size: int = IMG_SIZE,
) -> tuple[np.ndarray, list[str]]:
    """Generate one synthetic microscopy image and its YOLO-seg label lines."""
    dark_particles = bool(rng.random() < 0.75)
    bg_val = int(rng.integers(210, 248)) if dark_particles else int(rng.integers(18, 55))
    img = np.full((img_size, img_size, 3), bg_val, dtype=np.uint8)

    n_particles = int(rng.integers(6, 22))
    centers: list[tuple[float, float]] = []
    label_lines: list[str] = []

    for i in range(n_particles):
        if i > 0 and rng.random() < 0.55 and centers:
            px, py = centers[int(rng.integers(0, len(centers)))]
            dist = rng.uniform(22.0, 68.0)
            ang = rng.uniform(0.0, 2.0 * math.pi)
            cx = float(np.clip(px + dist * math.cos(ang), 36, img_size - 36))
            cy = float(np.clip(py + dist * math.sin(ang), 36, img_size - 36))
        else:
            cx = float(rng.uniform(40, img_size - 40))
            cy = float(rng.uniform(40, img_size - 40))

        centers.append((cx, cy))

        base_r = float(rng.uniform(16.0, 44.0))
        if rng.random() < 0.4:
            ax = base_r * float(rng.uniform(1.0, 1.45))
            ay = base_r * float(rng.uniform(0.65, 1.0))
        else:
            ax = base_r
            ay = base_r * float(rng.uniform(0.92, 1.0))
        angle = float(rng.uniform(0.0, 180.0))

        shade = int(rng.integers(25, 110)) if dark_particles else int(rng.integers(150, 240))
        poly = _ellipse_polygon(cx, cy, ax, ay, angle, num_pts=24)
        poly_clipped = np.clip(poly, 0.0, float(img_size - 1))
        poly_int = np.round(poly_clipped).astype(np.int32)

        cv2.fillPoly(img, [poly_int], (shade, shade, shade))
        edge_shade = max(0, min(255, shade + (15 if dark_particles else -15)))
        cv2.polylines(img, [poly_int], True, (edge_shade, edge_shade, edge_shade), 1, cv2.LINE_AA)

        coords = (poly_clipped / float(img_size)).reshape(-1)
        coord_str = " ".join(f"{v:.6f}" for v in coords)
        label_lines.append(f"0 {coord_str}")

    if rng.random() < 0.7:
        img = _add_vignetting(img, rng)
    if rng.random() < 0.5:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.8:
        sigma = float(rng.uniform(4.0, 18.0))
        noise = rng.normal(0.0, sigma, img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return img, label_lines


def build_dataset(
    out_dir: Path = DATASET_DIR,
    n_train: int = 240,
    n_val: int = 60,
    seed: int = 42,
) -> Path:
    rng = np.random.default_rng(seed)

    for split, count in (("train", n_train), ("val", n_val)):
        img_dir = out_dir / "images" / split
        lbl_dir = out_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(count):
            img, lines = _generate_sample(rng)
            name = f"particle_{split}_{idx:04d}"
            cv2.imwrite(str(img_dir / f"{name}.png"), img)
            (lbl_dir / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")

    yaml_path = out_dir / "data.yaml"
    yaml_text = (
        f"path: {out_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names: ['particle']\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    print(f"Built YOLO-seg dataset: {n_train} train, {n_val} val -> {yaml_path}")
    return yaml_path


if __name__ == "__main__":
    build_dataset()
