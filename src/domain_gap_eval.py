from pathlib import Path
import cv2
import numpy as np
from skimage import data
from ultralytics import YOLO

REAL_DIR = Path("data/real")
OUT_DIR = Path("data/outputs")
WEIGHTS = Path("models/particle_yolov8n_seg.pt")


def prepare_real_samples() -> list[tuple[str, Path, str]]:
    """Save built-in real-world camera/microscopy images from scikit-image."""
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    samples = [
        ("real_coins", data.coins(), "Real camera lighting & metallic specular glare (24 coins)"),
        ("real_mitosis", data.human_mitosis(), "Real fluorescence microscopy (dense nuclei, low contrast)"),
        ("real_gravel", data.gravel(), "Real granular texture (heavy background noise / irregular shapes)"),
    ]

    saved = []
    for name, img, desc in samples:
        out_path = REAL_DIR / f"{name}.png"
        if not out_path.exists():
            # Ensure uint8 3-channel BGR for OpenCV/YOLO
            arr = img
            if arr.dtype != np.uint8:
                arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            if arr.ndim == 2:
                arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            cv2.imwrite(str(out_path), arr)
        saved.append((name, out_path, desc))
    return saved


def run_classical_contours(gray: np.ndarray) -> int:
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return sum(1 for c in contours if cv2.contourArea(c) >= 50)


def main() -> None:
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"Missing model weights: {WEIGHTS}")

    samples = prepare_real_samples()
    model = YOLO(str(WEIGHTS), task="segment")

    print("\n=== Synthetic-to-Real Domain Gap Evaluation ===")
    print(f"{'Image':<16} {'Contours':>10} {'YOLO (0.25)':>13} {'YOLO (0.50)':>13} {'Mean Conf':>11}  Notes")
    print("-" * 108)

    for name, path, desc in samples:
        img = cv2.imread(str(path))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        cnt_count = run_classical_contours(gray)

        res_25 = model.predict(img, conf=0.25, device=0, verbose=False)[0]
        res_50 = model.predict(img, conf=0.50, device=0, verbose=False)[0]

        n_25 = len(res_25.boxes) if res_25.boxes is not None else 0
        n_50 = len(res_50.boxes) if res_50.boxes is not None else 0

        if n_25 > 0 and res_25.boxes.conf is not None:
            mean_conf = float(res_25.boxes.conf.mean().cpu().numpy())
        else:
            mean_conf = 0.0

        # Save annotated visual for failure-mode analysis in README
        annotated = res_25.plot()
        cv2.imwrite(str(OUT_DIR / f"domain_gap_{name}.png"), annotated)

        print(f"{name:<16} {cnt_count:>10d} {n_25:>13d} {n_50:>13d} {mean_conf:>11.3f}  {desc}")

    print(f"\nSaved visual failure-mode comparisons to: {OUT_DIR}/domain_gap_*.png")


if __name__ == "__main__":
    main()
