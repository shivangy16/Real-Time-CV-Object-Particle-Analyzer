from pathlib import Path
import cv2
import numpy as np

DEFAULT_OUT = Path("data/raw/tracking_demo.mp4")


def _draw_bead(frame: np.ndarray, x: float, y: float, r: int, tone: int) -> None:
    """Draw a dark brightfield bead with smooth Gaussian radial shading."""
    h, w = frame.shape[:2]
    pad = r + 3
    x0, x1 = max(0, int(np.floor(x)) - pad), min(w, int(np.ceil(x)) + pad + 1)
    y0, y1 = max(0, int(np.floor(y)) - pad), min(h, int(np.ceil(y)) + pad + 1)
    if x0 >= x1 or y0 >= y1:
        return

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dist = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
    alpha = np.clip((r + 0.75 - dist) / 1.5, 0.0, 1.0)

    # Smooth optical dome highlight (no sharp concentric step edge)
    dx = (xx - (x - r * 0.22)) / max(r, 1)
    dy = (yy - (y - r * 0.22)) / max(r, 1)
    highlight = 28.0 * np.exp(-(dx * dx + dy * dy) / 0.55)
    bead_val = np.clip(tone + highlight, 0.0, 255.0)

    roi = frame[y0:y1, x0:x1].astype(np.float32)
    a3 = alpha[..., None]
    blended = roi * (1.0 - a3) + bead_val[..., None] * a3
    frame[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)


def _bounce(p: float, v: float, lo: float, hi: float) -> tuple[float, float]:
    if p < lo:
        return lo + (lo - p), abs(v)
    if p > hi:
        return hi - (p - hi), -abs(v)
    return p, v


def generate_demo_video(
    out_path: Path = DEFAULT_OUT,
    width: int = 640,
    height: int = 480,
    num_frames: int = 120,
    fps: int = 20,
    seed: int = 42,
) -> Path:
    """Generate a synthetic brightfield tracking video with crossing, dropout, and clutter."""
    rng = np.random.default_rng(seed)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Smooth brightfield illumination ramp
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    base_bg = 236.0 - 10.0 * (xx / max(width - 1, 1)) - 6.0 * (yy / max(height - 1, 1))
    base_bg = np.clip(base_bg, 200, 245)

    # 8 particles: only #0 and #1 cross head-on at (320, 240) on frame 50 (fast enough for max_disappeared=8)
    particles = [
        {"x": 70.0, "y": 190.0, "vx": 5.0, "vy": 1.0, "r": 24, "tone": 38},
        {"x": 570.0, "y": 290.0, "vx": -5.0, "vy": -1.0, "r": 15, "tone": 50},
        {"x": 75.0, "y": 52.0, "vx": 3.4, "vy": 0.0, "r": 17, "tone": 42},
        {"x": 565.0, "y": 112.0, "vx": -3.0, "vy": 0.0, "r": 14, "tone": 52},
        {"x": 75.0, "y": 360.0, "vx": 3.2, "vy": 0.0, "r": 20, "tone": 40},
        {"x": 565.0, "y": 428.0, "vx": -3.4, "vy": 0.0, "r": 17, "tone": 48},
        {"x": 490.0, "y": 165.0, "vx": -1.8, "vy": 0.0, "r": 13, "tone": 54},
        {"x": 190.0, "y": 300.0, "vx": 1.2, "vy": 0.0, "r": 19, "tone": 44},
    ]

    # Single-frame clutter specks (> min_area=100 px^2) to exercise min_hits=3 suppression
    clutter_schedule = {
        20: (45, 45),
        42: (595, 45),
        68: (45, 435),
        95: (595, 435),
    }
    dropout_frames = {75, 76}  # particle #2 blinks out briefly

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {out_path}")

    try:
        for t in range(num_frames):
            noise = rng.normal(0.0, 2.0, size=(height, width)).astype(np.float32)
            gray = np.clip(base_bg + noise, 0, 255).astype(np.uint8)
            frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

            for i, p in enumerate(particles):
                if i == 2 and t in dropout_frames:
                    continue
                _draw_bead(frame, p["x"], p["y"], p["r"], p["tone"])

            if t in clutter_schedule:
                cx, cy = clutter_schedule[t]
                cv2.circle(frame, (cx, cy), 8, (45, 45, 45), -1, cv2.LINE_AA)

            writer.write(frame)

            for p in particles:
                margin = p["r"] + 12.0
                p["x"], p["vx"] = _bounce(p["x"] + p["vx"], p["vx"], margin, width - margin)
                p["y"], p["vy"] = _bounce(p["y"] + p["vy"], p["vy"], margin, height - margin)
    finally:
        writer.release()

    return out_path


def main() -> None:
    path = generate_demo_video()
    cap = cv2.VideoCapture(str(path))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    size_kb = path.stat().st_size / 1024.0
    print(f"Generated {path} ({size_kb:.1f} KB) | {w}x{h} | {frames} frames @ {fps:.1f} fps")


if __name__ == "__main__":
    main()
