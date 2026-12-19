import cv2
import numpy as np


def to_grayscale(image_bgr: np.ndarray) -> np.ndarray:
    """Convert a BGR image to grayscale."""
    if image_bgr.ndim == 2:
        return image_bgr
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)


def preprocess_image(
    image_bgr: np.ndarray,
    blur_kernel: int = 5,
    method: str = "otsu",
    dark_objects: bool = True,
    morph_kernel: int = 3,
    morph_iterations: int = 2,
) -> np.ndarray:
    """Return a clean binary mask where particles are white (255)."""
    gray = to_grayscale(image_bgr)
    k = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
    blurred = cv2.GaussianBlur(gray, (k, k), 0)

    if method == "adaptive":
        thresh_type = cv2.THRESH_BINARY_INV if dark_objects else cv2.THRESH_BINARY
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, thresh_type, 21, 5
        )
    else:
        thresh_type = (cv2.THRESH_BINARY_INV if dark_objects else cv2.THRESH_BINARY) + cv2.THRESH_OTSU
        _, binary = cv2.threshold(blurred, 0, 255, thresh_type)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=morph_iterations)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=morph_iterations)
    return cleaned
