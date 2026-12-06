import cv2


def normalize_resolution(image, max_dimension=1280):
    """Resize large images while preserving aspect ratio."""
    if image is None or image.size == 0:
        raise ValueError("Invalid input image.")

    if max_dimension <= 0:
        raise ValueError("Maximum dimension must be positive.")

    height, width = image.shape[:2]

    scale = min(1.0, max_dimension / max(height, width))

    if scale == 1.0:
        return image.copy(), scale

    resized = cv2.resize(
        image,
        (
            max(1, round(width * scale)),
            max(1, round(height * scale))
        ),
        interpolation=cv2.INTER_AREA
    )

    return resized, scale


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