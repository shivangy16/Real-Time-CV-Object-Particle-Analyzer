from pathlib import Path
import cv2
import numpy as np

from src.metrics import compute_psd_summary
from src.segmenter import segment_contours, segment_watershed

DATA_DIR = Path("data/raw")


def run_all_checks() -> None:
    # 1. Clean separated particles
    clean = cv2.imread(str(DATA_DIR / "clean_particles.png"))
    _, c_clean, _ = segment_contours(clean)
    assert len(c_clean) == 12, f"Expected 12 clean particles (contours), got {len(c_clean)}"

    # 2. Noisy particles
    noisy = cv2.imread(str(DATA_DIR / "noisy_particles.png"))
    _, c_noisy, _ = segment_watershed(noisy, min_distance=13)
    assert len(c_noisy) == 10, f"Expected 10 noisy particles (watershed), got {len(c_noisy)}"

    # 3. Overlapping particles
    overlap = cv2.imread(str(DATA_DIR / "overlapping_particles.png"))
    _, c_overlap, _ = segment_contours(overlap)
    _, w_overlap, _ = segment_watershed(overlap, min_distance=13)
    assert len(c_overlap) == 4, f"Expected 4 merged blobs (contours), got {len(c_overlap)}"
    assert len(w_overlap) == 10, f"Expected 10 split particles (watershed), got {len(w_overlap)}"

    # 4. Micron calibration check
    um_per_px = 0.5
    _, cal_particles, _ = segment_contours(clean, um_per_px=um_per_px)
    s_px = compute_psd_summary(cal_particles, use_microns=False)
    s_um = compute_psd_summary(cal_particles, use_microns=True)
    assert np.isclose(s_um["d50"], s_px["d50"] * um_per_px, atol=0.1), "Micron calibration mismatch!"

    print("ALL 4 PIPELINE CHECKS PASSED!")
    print(f"  - Clean contours:        {len(c_clean)}/12")
    print(f"  - Noisy watershed:       {len(c_noisy)}/10")
    print(f"  - Overlapping contours:  {len(c_overlap)} merged blobs")
    print(f"  - Overlapping watershed: {len(w_overlap)}/10 split particles")
    print(f"  - Calibration D50:       {s_px['d50']} px -> {s_um['d50']} µm")


if __name__ == "__main__":
    run_all_checks()
