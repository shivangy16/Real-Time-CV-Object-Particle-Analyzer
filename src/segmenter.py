from pathlib import Path
import cv2
import numpy as np

from src.preprocessor import preprocess_image


def segment_contours(
    image_bgr: np.ndarray,
    min_area: float = 100.0,
    blur_kernel: int = 5,
    method: str = "otsu",
    dark_objects: bool = True,
) -> tuple[np.ndarray, list[dict], np.ndarray]:
    """Segment separated particles using OpenCV contours."""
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
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        eq_diameter_px = float(np.sqrt(4.0 * area / np.pi))

        cv2.drawContours(annotated, [cnt], -1, (0, 200, 0), 2)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 80, 0), 1)
        cv2.putText(
            annotated,
            f"#{idx}",
            (x, max(y - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 220),
            1,
            cv2.LINE_AA,
        )

        particles.append({
            "id": idx,
            "area_px": round(float(area), 2),
            "eq_diameter_px": round(eq_diameter_px, 2),
            "width_px": int(w),
            "height_px": int(h),
        })
        idx += 1

    return annotated, particles, mask


def main() -> None:
    sample_path = Path("data/raw/clean_particles.png")
    if not sample_path.exists():
        raise FileNotFoundError("Run 'python -m src.generate_samples' first.")

    img = cv2.imread(str(sample_path))
    annotated, particles, _ = segment_contours(img)

    out_dir = Path("data/outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "clean_annotated.png"
    cv2.imwrite(str(out_path), annotated)

    print(f"Detected {len(particles)} particles.")
    for p in particles:
        print(f"  ID {p['id']:02d} | Area: {p['area_px']:.1f} px^2 | D_eq: {p['eq_diameter_px']:.1f} px")
    print(f"Saved annotated image to {out_path.resolve()}")


if __name__ == "__main__":
    main()
