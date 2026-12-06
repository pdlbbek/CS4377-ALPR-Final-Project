import cv2
import numpy as np


def to_grayscale(image):
    """Convert a BGR image to grayscale."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def gaussian_blur(image, kernel_size=5, sigma=0):
    """Reduce image noise using Gaussian smoothing."""

    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be positive and odd.")

    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        sigma
    )

def to_hsv(image):
    """Convert a BGR image to HSV color space."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

def sharpen_image(image, strength=1.0):
    """Enhance image edges using a sharpening filter."""
    if strength < 0:
        raise ValueError("Sharpening strength must be non-negative.")

    kernel = np.array([
        [0, -strength, 0],
        [-strength, 1 + 4 * strength, -strength],
        [0, -strength, 0]
    ], dtype=np.float32)

    return cv2.filter2D(image, -1, kernel)