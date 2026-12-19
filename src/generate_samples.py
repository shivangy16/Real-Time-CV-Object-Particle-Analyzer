from pathlib import Path
import cv2
import numpy as np

OUTPUT_DIR = Path("data/raw")


def generate_clean_particles(path: Path) -> None:
    img = np.full((600, 800, 3), 245, dtype=np.uint8)
    rng = np.random.default_rng(42)
    centers = [
        (120, 120, 32), (280, 130, 22), (460, 110, 38), (650, 140, 26),
        (150, 310, 42), (340, 290, 28), (520, 320, 35), (690, 300, 20),
        (140, 490, 25), (320, 470, 40), (510, 490, 30), (670, 480, 34),
    ]
    for x, y, r in centers:
        shade = int(rng.integers(35, 95))
        cv2.circle(img, (x, y), r, (shade, shade, shade), -1)
    cv2.imwrite(str(path), img)


def generate_noisy_particles(path: Path) -> None:
    img = np.full((600, 800, 3), 235, dtype=np.uint8)
    rng = np.random.default_rng(7)
    centers = [
        (130, 140, 30), (310, 150, 24), (500, 130, 36), (670, 150, 28),
        (180, 330, 38), (400, 320, 32), (610, 330, 26),
        (150, 490, 22), (350, 480, 40), (560, 490, 30),
    ]
    for x, y, r in centers:
        shade = int(rng.integers(40, 90))
        cv2.circle(img, (x, y), r, (shade, shade, shade), -1)
    noise = rng.normal(0, 18, img.shape)
    noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), noisy)


def generate_overlapping_particles(path: Path) -> None:
    img = np.full((600, 800, 3), 245, dtype=np.uint8)
    clusters = [
        (180, 180, 40), (235, 200, 36), (205, 245, 32),
        (480, 170, 42), (538, 185, 38),
        (300, 430, 44), (358, 430, 40), (330, 482, 34),
        (610, 420, 36), (665, 440, 32),
    ]
    for x, y, r in clusters:
        cv2.circle(img, (x, y), r, (60, 60, 60), -1)
    cv2.imwrite(str(path), img)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    generate_clean_particles(OUTPUT_DIR / "clean_particles.png")
    generate_noisy_particles(OUTPUT_DIR / "noisy_particles.png")
    generate_overlapping_particles(OUTPUT_DIR / "overlapping_particles.png")
    print(f"Generated 3 synthetic sample images in {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
