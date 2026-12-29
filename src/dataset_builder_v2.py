from __future__ import annotations

import argparse
import math
from pathlib import Path
import cv2
import numpy as np

from src.dataset_builder import _add_vignetting, _ellipse_polygon

DATASET_V2_DIR = Path("data/yolo_dataset_v2")
PREVIEW_PATH = Path("data/outputs/v2_train_preview.png")
IMG_SIZE = 640


def _fractal_noise(
    h: int,
    w: int,
    rng: np.random.Generator,
    octaves: tuple[int, ...] = (8, 16, 32, 64, 128),
    weights: tuple[float, ...] = (0.35, 0.25, 0.18, 0.13, 0.09),
) -> np.ndarray:
    """Zero-mean unit-std multi-octave procedural texture."""
    acc = np.zeros((h, w), dtype=np.float32)
    for g, wt in zip(octaves, weights):
        grid = rng.normal(0.0, 1.0, (g, g)).astype(np.float32)
        up = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        acc += up * wt
    std = float(np.std(acc))
    if std > 1e-6:
        acc = (acc - float(np.mean(acc))) / std
    return acc


def _anisotropic_texture(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Directional grain / brushed metal / ridge pattern (non-circular)."""
    horizontal = bool(rng.random() < 0.5)
    gy = int(rng.integers(6, 20)) if horizontal else int(rng.integers(48, 140))
    gx = int(rng.integers(48, 140)) if horizontal else int(rng.integers(6, 20))
    grid = rng.normal(0.0, 1.0, (gy, gx)).astype(np.float32)
    tex = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
    std = float(np.std(tex))
    if std > 1e-6:
        tex = (tex - float(np.mean(tex))) / std
    return tex


def _add_linear_gradient(img_f: np.ndarray, rng: np.random.Generator, strength: float | None = None) -> np.ndarray:
    h, w = img_f.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = float(rng.uniform(0.0, 2.0 * math.pi))
    proj = (xx / w - 0.5) * math.cos(ang) + (yy / h - 0.5) * math.sin(ang)
    amp = float(rng.uniform(18.0, 60.0)) if strength is None else strength
    return img_f + (proj * amp)[..., None]


def _add_glare_spots(
    img_f: np.ndarray,
    rng: np.random.Generator,
    count_range: tuple[int, int] = (1, 4),
    amp_range: tuple[float, float] = (25.0, 105.0),
) -> np.ndarray:
    """Overlay smooth elliptical specular highlights."""
    h, w = img_f.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    n_spots = int(rng.integers(count_range[0], count_range[1] + 1))
    out = img_f.copy()
    for _ in range(n_spots):
        cx = float(rng.uniform(0.05 * w, 0.95 * w))
        cy = float(rng.uniform(0.05 * h, 0.95 * h))
        sx = float(rng.uniform(14.0, 85.0))
        sy = float(rng.uniform(14.0, 85.0))
        ang = float(rng.uniform(0.0, math.pi))
        dx = xx - cx
        dy = yy - cy
        rx = dx * math.cos(ang) + dy * math.sin(ang)
        ry = -dx * math.sin(ang) + dy * math.cos(ang)
        amp = float(rng.uniform(amp_range[0], amp_range[1]))
        spot = np.exp(-0.5 * ((rx / sx) ** 2 + (ry / sy) ** 2)) * amp
        out += spot[..., None]
    return out


def _add_scratches(img_f: np.ndarray, rng: np.random.Generator, n_range: tuple[int, int] = (1, 6)) -> np.ndarray:
    h, w = img_f.shape[:2]
    out = img_f.copy()
    for _ in range(int(rng.integers(n_range[0], n_range[1] + 1))):
        p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        delta = float(rng.uniform(-45.0, 45.0))
        thickness = int(rng.integers(1, 3))
        mask = np.zeros((h, w), dtype=np.float32)
        cv2.line(mask, p1, p2, 1.0, thickness, cv2.LINE_AA)
        out += (mask * delta)[..., None]
    return out


def _draw_shaded_particle(
    img_f: np.ndarray,
    poly_int: np.ndarray,
    cx: float,
    cy: float,
    ax: float,
    ay: float,
    base_shade: float,
    dark_particles: bool,
    rng: np.random.Generator,
) -> None:
    """Draw a particle with realistic internal shading/glint inside its ROI."""
    h, w = img_f.shape[:2]
    x, y, bw, bh = cv2.boundingRect(poly_int)
    x1, y1 = max(0, x - 2), max(0, y - 2)
    x2, y2 = min(w, x + bw + 2), min(h, y + bh + 2)
    if x2 <= x1 or y2 <= y1:
        return

    rh, rw = y2 - y1, x2 - x1
    shifted = poly_int - np.array([[[x1, y1]]], dtype=np.int32)
    mask = np.zeros((rh, rw), dtype=np.float32)
    cv2.fillPoly(mask, [shifted.reshape(-1, 1, 2)], 1.0, cv2.LINE_AA)

    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    lcx = cx - x1 + float(rng.uniform(-0.35, 0.35) * ax)
    lcy = cy - y1 + float(rng.uniform(-0.35, 0.35) * ay)
    norm_r = np.sqrt(((xx - lcx) / max(ax, 1.0)) ** 2 + ((yy - lcy) / max(ay, 1.0)) ** 2)

    shade_field = np.full((rh, rw), base_shade, dtype=np.float32)
    # 70% of particles get 3D dome/glint illumination shading
    if rng.random() < 0.70:
        strength = float(rng.uniform(12.0, 48.0))
        if dark_particles:
            shade_field += strength * np.exp(-1.4 * norm_r ** 2)
        else:
            shade_field += strength * (0.6 - np.clip(norm_r, 0.0, 1.5))

    # Subtle surface variation inside particle
    if rng.random() < 0.45:
        shade_field += rng.normal(0.0, float(rng.uniform(2.0, 9.0)), (rh, rw)).astype(np.float32)

    # Slight rim contrast (simulates optical edge / coin bevel)
    rim = np.zeros((rh, rw), dtype=np.float32)
    cv2.polylines(rim, [shifted.reshape(-1, 1, 2)], True, 1.0, 1, cv2.LINE_AA)
    rim_delta = float(rng.uniform(10.0, 28.0)) * (1.0 if dark_particles else -1.0)
    shade_field += rim * rim_delta

    alpha = mask[..., None]
    roi = img_f[y1:y2, x1:x2]
    img_f[y1:y2, x1:x2] = roi * (1.0 - alpha) + shade_field[..., None] * alpha


def _generate_hard_negative(rng: np.random.Generator, img_size: int = IMG_SIZE) -> tuple[np.ndarray, list[str]]:
    """Background-only hard negative: grain, ridges, glare, lighting ramps (no circular objects)."""
    base = float(rng.integers(30, 225))
    img_f = np.full((img_size, img_size, 3), base, dtype=np.float32)

    mode = str(rng.choice(["granular", "anisotropic", "glare_ramp", "mixed"]))
    if mode in ("granular", "mixed"):
        # High-frequency jagged texture (sharpened fractal noise + fine speckle)
        n_coarse = _fractal_noise(img_size, img_size, rng, octaves=(16, 32, 64, 128), weights=(0.25, 0.25, 0.25, 0.25))
        n_fine = _fractal_noise(img_size, img_size, rng, octaves=(64, 128, 256), weights=(0.35, 0.35, 0.30))
        tex = (0.55 * n_coarse + 0.45 * n_fine) * float(rng.uniform(18.0, 52.0))
        img_f += tex[..., None]
    if mode in ("anisotropic", "mixed"):
        tex_a = _anisotropic_texture(img_size, img_size, rng) * float(rng.uniform(14.0, 42.0))
        img_f += tex_a[..., None]
    if mode in ("glare_ramp", "mixed") or rng.random() < 0.7:
        img_f = _add_linear_gradient(img_f, rng, strength=float(rng.uniform(25.0, 85.0)))
    if mode in ("glare_ramp", "mixed") or rng.random() < 0.55:
        img_f = _add_glare_spots(img_f, rng, count_range=(1, 6), amp_range=(30.0, 120.0))
    if rng.random() < 0.6:
        img_f = _add_scratches(img_f, rng, n_range=(2, 10))
    if rng.random() < 0.35:
        # Fine salt-and-pepper dust specks (1-2 px, below particle scale)
        dust = rng.random((img_size, img_size))
        img_f[dust < 0.004] -= float(rng.uniform(40, 100))
        img_f[dust > 0.996] += float(rng.uniform(40, 100))

    img = np.clip(img_f, 0, 255).astype(np.uint8)
    if rng.random() < 0.7:
        img = _add_vignetting(img, rng)
    if rng.random() < 0.35:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.85:
        sigma = float(rng.uniform(4.0, 22.0))
        img = np.clip(img.astype(np.float32) + rng.normal(0.0, sigma, img.shape), 0, 255).astype(np.uint8)

    return img, []


def _generate_positive_sample(rng: np.random.Generator, img_size: int = IMG_SIZE) -> tuple[np.ndarray, list[str]]:
    """Domain-randomized microscopy/camera particle image + YOLO-seg polygon labels."""
    dark_particles = bool(rng.random() < 0.65)
    bg_val = float(rng.integers(185, 248)) if dark_particles else float(rng.integers(14, 65))
    img_f = np.full((img_size, img_size, 3), bg_val, dtype=np.float32)

    # Background realism: correlated texture + directional ramps before drawing particles
    if rng.random() < 0.55:
        tex_amp = float(rng.uniform(5.0, 22.0))
        img_f += (_fractal_noise(img_size, img_size, rng) * tex_amp)[..., None]
    if rng.random() < 0.50:
        img_f = _add_linear_gradient(img_f, rng)
    if rng.random() < 0.35:
        img_f = _add_scratches(img_f, rng, n_range=(1, 4))

    # 20% small/dense regime (improves fluorescence nuclei scale transfer)
    dense_small = bool(rng.random() < 0.20)
    n_particles = int(rng.integers(20, 42)) if dense_small else int(rng.integers(6, 24))
    centers: list[tuple[float, float]] = []
    label_lines: list[str] = []

    for i in range(n_particles):
        if i > 0 and rng.random() < 0.50 and centers:
            px, py = centers[int(rng.integers(0, len(centers)))]
            dist = float(rng.uniform(16.0, 44.0)) if dense_small else float(rng.uniform(24.0, 74.0))
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            margin = 20 if dense_small else 38
            cx = float(np.clip(px + dist * math.cos(ang), margin, img_size - margin))
            cy = float(np.clip(py + dist * math.sin(ang), margin, img_size - margin))
        else:
            margin = 22 if dense_small else 40
            cx = float(rng.uniform(margin, img_size - margin))
            cy = float(rng.uniform(margin, img_size - margin))
        centers.append((cx, cy))

        base_r = float(rng.uniform(9.5, 21.0)) if dense_small else float(rng.uniform(15.0, 48.0))
        if rng.random() < 0.42:
            ax = base_r * float(rng.uniform(1.0, 1.45))
            ay = base_r * float(rng.uniform(0.65, 1.0))
        else:
            ax = base_r
            ay = base_r * float(rng.uniform(0.90, 1.0))
        angle = float(rng.uniform(0.0, 180.0))

        # Mix high-contrast and lower-contrast particles
        low_contrast = bool(rng.random() < 0.30)
        if dark_particles:
            contrast = float(rng.uniform(45.0, 90.0)) if low_contrast else float(rng.uniform(95.0, 190.0))
            shade = float(np.clip(bg_val - contrast, 10.0, 200.0))
        else:
            contrast = float(rng.uniform(45.0, 90.0)) if low_contrast else float(rng.uniform(95.0, 195.0))
            shade = float(np.clip(bg_val + contrast, 60.0, 245.0))

        poly = _ellipse_polygon(cx, cy, ax, ay, angle, num_pts=24)
        poly_clipped = np.clip(poly, 0.0, float(img_size - 1))
        poly_int = np.round(poly_clipped).astype(np.int32)

        _draw_shaded_particle(img_f, poly_int, cx, cy, ax, ay, shade, dark_particles, rng)

        coords = (poly_clipped / float(img_size)).reshape(-1)
        coord_str = " ".join(f"{v:.6f}" for v in coords)
        label_lines.append(f"0 {coord_str}")

    # Post-object lighting/optical artifacts (glare falling across particles + background)
    if rng.random() < 0.45:
        img_f = _add_glare_spots(img_f, rng, count_range=(1, 3), amp_range=(20.0, 75.0))

    img = np.clip(img_f, 0, 255).astype(np.uint8)
    if rng.random() < 0.65:
        img = _add_vignetting(img, rng)
    if rng.random() < 0.45:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.80:
        sigma = float(rng.uniform(4.0, 18.0))
        img = np.clip(img.astype(np.float32) + rng.normal(0.0, sigma, img.shape), 0, 255).astype(np.uint8)

    return img, label_lines


def _save_preview(pos_imgs: list[np.ndarray], neg_imgs: list[np.ndarray], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sz = 240
    top = np.hstack([cv2.resize(im, (sz, sz)) for im in pos_imgs[:4]])
    bot = np.hstack([cv2.resize(im, (sz, sz)) for im in neg_imgs[:4]])
    grid = np.vstack([top, bot])
    cv2.putText(grid, "Positive (shaded + texture/glare)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 215, 255), 2, cv2.LINE_AA)
    cv2.putText(grid, "Hard Negatives (empty labels)", (8, sz + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 140, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_path), grid)


def build_dataset_v2(
    out_dir: Path = DATASET_V2_DIR,
    n_train_pos: int = 280,
    n_train_neg: int = 80,
    n_val_pos: int = 60,
    n_val_neg: int = 20,
    seed: int = 2026,
) -> Path:
    rng = np.random.default_rng(seed)
    pos_preview: list[np.ndarray] = []
    neg_preview: list[np.ndarray] = []

    splits = (
        ("train", n_train_pos, n_train_neg),
        ("val", n_val_pos, n_val_neg),
    )

    for split, n_pos, n_neg in splits:
        img_dir = out_dir / "images" / split
        lbl_dir = out_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        # Clean any stale files from previous runs
        for f in img_dir.glob("*.png"):
            f.unlink()
        for f in lbl_dir.glob("*.txt"):
            f.unlink()

        for idx in range(n_pos):
            img, lines = _generate_positive_sample(rng)
            name = f"particle_v2_{split}_pos_{idx:04d}"
            cv2.imwrite(str(img_dir / f"{name}.png"), img)
            (lbl_dir / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
            if split == "train" and len(pos_preview) < 4:
                pos_preview.append(img)

        for idx in range(n_neg):
            img, _ = _generate_hard_negative(rng)
            name = f"particle_v2_{split}_neg_{idx:04d}"
            cv2.imwrite(str(img_dir / f"{name}.png"), img)
            (lbl_dir / f"{name}.txt").write_text("", encoding="utf-8")
            if split == "train" and len(neg_preview) < 4:
                neg_preview.append(img)

    if len(pos_preview) == 4 and len(neg_preview) == 4:
        _save_preview(pos_preview, neg_preview, PREVIEW_PATH)

    yaml_path = out_dir / "data.yaml"
    yaml_text = (
        f"path: {out_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names: ['particle']\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    print(
        f"Built YOLO-seg v2 dataset -> {yaml_path}\n"
        f"  train: {n_train_pos} pos + {n_train_neg} hard-neg ({n_train_pos + n_train_neg} total)\n"
        f"  val:   {n_val_pos} pos + {n_val_neg} hard-neg ({n_val_pos + n_val_neg} total)\n"
        f"  preview saved -> {PREVIEW_PATH}"
    )
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build domain-randomized v2 particle dataset.")
    parser.add_argument("--out-dir", type=Path, default=DATASET_V2_DIR)
    parser.add_argument("--train-pos", type=int, default=280)
    parser.add_argument("--train-neg", type=int, default=80)
    parser.add_argument("--val-pos", type=int, default=60)
    parser.add_argument("--val-neg", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    build_dataset_v2(
        out_dir=args.out_dir,
        n_train_pos=args.train_pos,
        n_train_neg=args.train_neg,
        n_val_pos=args.val_pos,
        n_val_neg=args.val_neg,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
