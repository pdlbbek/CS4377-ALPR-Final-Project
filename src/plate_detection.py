import cv2
import numpy as np

from src.preprocessing import (
    normalize_resolution,
    to_grayscale,
    gaussian_blur,
    to_hsv
)

from src.config import (
    PREPROCESSING_CONFIG,
    EDGE_CONFIG,
    COLOR_CONFIG,
    CANDIDATE_CONFIG,
    CHARACTER_STRUCTURE_CONFIG,
    PERSPECTIVE_CONFIG,
    SCORING_CONFIG
)


def detect_edges(image):
    """Detect edges using Canny edge detection."""

    return cv2.Canny(
        image,
        EDGE_CONFIG["low_threshold"],
        EDGE_CONFIG["high_threshold"],
        L2gradient=True
    )


def detect_vertical_edges(image):
    """Detect vertical edges using the Sobel X operator."""

    gradient = cv2.Sobel(
        image,
        cv2.CV_32F,
        dx=1,
        dy=0,
        ksize=EDGE_CONFIG["sobel_kernel_size"]
    )

    magnitude = np.abs(gradient)

    normalized = cv2.normalize(
        magnitude,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return normalized.astype(np.uint8)


def threshold_gradient(gradient):
    """Convert the gradient into a binary image using Otsu."""

    _, binary = cv2.threshold(
        gradient,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return binary


def close_edges(edges, kernel_size):
    """Connect fragmented edges using morphological closing."""

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        kernel_size
    )

    return cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel
    )

def threshold_color(image):
    """Identify potential plate regions using HSV thresholding."""

    hsv = to_hsv(image)

    lower = np.array(
        COLOR_CONFIG["lower_hsv"],
        dtype=np.uint8
    )

    upper = np.array(
        COLOR_CONFIG["upper_hsv"],
        dtype=np.uint8
    )

    return cv2.inRange(hsv, lower, upper)


def open_regions(binary_image, kernel_size):
    """Remove small unwanted regions using morphological opening."""

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        kernel_size
    )

    return cv2.morphologyEx(
        binary_image,
        cv2.MORPH_OPEN,
        kernel
    )

def extract_contours(binary_image):
    """Extract contours from a binary image."""

    contours, _ = cv2.findContours(
        binary_image,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    return list(contours)


def filter_contours(contours, image_shape):
    """Filter potential license plates using geometric properties."""

    height, width = image_shape[:2]
    image_area = height * width

    config = CANDIDATE_CONFIG
    candidates = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        if w <= 0 or h <= 0:
            continue

        # Calculate geometric properties
        bbox_area = w * h
        aspect_ratio = w / h
        relative_area = (bbox_area / image_area) * 100
        rectangularity = cv2.contourArea(contour) / bbox_area

        # Filter by aspect ratio
        if not (
            config["min_aspect_ratio"]
            <= aspect_ratio
            <= config["max_aspect_ratio"]
        ):
            continue

        # Filter by relative area
        if not (
            config["min_relative_area"]
            <= relative_area
            <= config["max_relative_area"]
        ):
            continue

        # Filter by rectangularity
        if rectangularity < config["min_rectangularity"]:
            continue

        candidates.append({
            "contour": contour,
            "bbox": (x, y, w, h),
            "aspect_ratio": aspect_ratio,
            "relative_area": relative_area,
            "rectangularity": rectangularity
        })

    return candidates

def analyze_character_structure(image, bbox):
    """Evaluate character-like components inside a candidate."""

    config = CHARACTER_STRUCTURE_CONFIG

    x, y, w, h = bbox
    roi = image[y:y + h, x:x + w]

    if roi.size == 0:
        return 0.0

    # Normalize candidate size
    target_height = config["normalized_height"]
    target_width = max(1, round(w * target_height / h))

    roi = cv2.resize(
        roi,
        (target_width, target_height)
    )

    gray = to_grayscale(roi)

    # Separate dark characters from the background
    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Identify connected components
    count, _, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    heights = []
    centers = []

    # Skip background component
    for i in range(1, count):

        cx, cy, cw, ch, area = stats[i]

        height_ratio = ch / target_height
        width_height_ratio = cw / ch
        fill_ratio = area / (cw * ch)

        # Reject unsuitable component sizes
        if not (
            config["min_height_ratio"]
            <= height_ratio
            <= config["max_height_ratio"]
        ):
            continue

        if not (
            config["min_width_height_ratio"]
            <= width_height_ratio
            <= config["max_width_height_ratio"]
        ):
            continue

        if not (
            config["min_fill_ratio"]
            <= fill_ratio
            <= config["max_fill_ratio"]
        ):
            continue

        # Reject components touching candidate boundaries
        if (
            cx == 0 or cy == 0
            or cx + cw >= target_width
            or cy + ch >= target_height
        ):
            continue

        heights.append(ch)
        centers.append(centroids[i][1])

    if len(heights) < config["min_components"]:
        return 0.0

    # Evaluate character count
    count_score = min(
        len(heights) / config["target_components"],
        1.0
    )

    # Evaluate height consistency
    height_score = 1 / (
        1 + np.std(heights) / np.mean(heights)
    )

    # Evaluate horizontal alignment
    alignment_score = 1 / (
        1 + np.std(centers) / np.mean(heights)
    )

    return float(
        count_score * height_score * alignment_score
    )


def select_best_candidate(image, candidates, improved=False):
    """Select the most plausible license plate candidate."""

    if not candidates:
        return None

    if not improved:
        return max(
            candidates,
            key=lambda c: c["rectangularity"]
        )

    config = SCORING_CONFIG
    target_ratio = config["target_aspect_ratio"]

    for candidate in candidates:

        structure_score = analyze_character_structure(
            image,
            candidate["bbox"]
        )

        ratio = candidate["aspect_ratio"]

        aspect_ratio_score = min(
            ratio / target_ratio,
            target_ratio / ratio
        )

        candidate["structure_score"] = structure_score
        candidate["aspect_ratio_score"] = aspect_ratio_score

        candidate["score"] = (
            config["rectangularity_weight"]
            * candidate["rectangularity"]
            + config["character_structure_weight"]
            * structure_score
            + config["aspect_ratio_weight"]
            * aspect_ratio_score
        )

    # Prioritize candidates containing character-like structures
    valid_candidates = [
        c for c in candidates
        if c["structure_score"] >= config["min_structure_score"]
    ]

    # Fall back to all candidates if none satisfy the threshold
    if valid_candidates:
        candidates = valid_candidates
    
    return max(candidates, key=lambda c: c["score"])

def crop_plate(image, bbox):
    """Extract the plate from the original image."""

    x, y, w, h = bbox

    return image[y:y + h, x:x + w].copy()


def find_plate_corners(contour):
    """Approximate a plate contour using four corners."""

    perimeter = cv2.arcLength(contour, True)

    epsilon = (
        PERSPECTIVE_CONFIG["epsilon_ratio"] * perimeter
    )

    polygon = cv2.approxPolyDP(
        contour,
        epsilon,
        True
    )

    # Require four corners and a convex shape
    if len(polygon) != 4:
        return None

    if not cv2.isContourConvex(polygon):
        return None

    corners = polygon.reshape(4, 2).astype(np.float32)

    # Order corners: top-left, top-right,
    # bottom-right, bottom-left
    sums = corners.sum(axis=1)
    differences = np.diff(corners, axis=1).ravel()

    ordered = np.array([
        corners[np.argmin(sums)],
        corners[np.argmin(differences)],
        corners[np.argmax(sums)],
        corners[np.argmax(differences)]
    ], dtype=np.float32)

    if len(np.unique(ordered, axis=0)) != 4:
        return None

    return ordered


def rectify_plate(image, corners):
    """Correct plate distortion using perspective transformation."""

    if corners is None:
        return None

    tl, tr, br, bl = corners

    # Calculate output dimensions
    width = round(max(
        np.linalg.norm(tr - tl),
        np.linalg.norm(br - bl)
    ))

    height = round(max(
        np.linalg.norm(bl - tl),
        np.linalg.norm(br - tr)
    ))

    if width < 2 or height < 2:
        return None

    # Define destination rectangle
    destination = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype=np.float32)

    # Calculate perspective transformation matrix
    matrix = cv2.getPerspectiveTransform(
        corners,
        destination
    )

    # Apply perspective correction
    return cv2.warpPerspective(
        image,
        matrix,
        (width, height)
    )

def detect_plate(image, method="edge", rectify=True):
    """Detect, crop, and optionally rectify a license plate."""

    if method not in ("baseline", "edge", "color"):
        raise ValueError(f"Unsupported detection method: {method}")

    if image is None or image.size == 0:
        return None, None

    # 1. Normalize image resolution
    normalized, _ = normalize_resolution(
        image,
        PREPROCESSING_CONFIG["max_dimension"]
    )

    if method == "color":

        # HSV color-space thresholding
        mask = threshold_color(normalized)

        # Morphological opening
        opened = open_regions(
            mask,
            COLOR_CONFIG["opening_kernel"]
        )

        # Morphological closing
        closed = close_edges(
            opened,
            COLOR_CONFIG["closing_kernel"]
        )

        # Combine contours from all three stages
        contours = extract_contours(mask)

        contours.extend(
            extract_contours(opened)
        )

        contours.extend(
            extract_contours(closed)
        )

    else:

        # Grayscale preprocessing
        gray = to_grayscale(normalized)

        blurred = gaussian_blur(
            gray,
            PREPROCESSING_CONFIG["kernel_size"],
            PREPROCESSING_CONFIG["sigma"]
        )

        # Canny edge detection
        edges = detect_edges(blurred)

        contours = extract_contours(edges)

        # Additional processing for improved edge detection
        if method == "edge":

            # Canny with morphological closing
            closed_edges = close_edges(
                edges,
                EDGE_CONFIG["closing_kernel"]
            )

            contours.extend(
                extract_contours(closed_edges)
            )

            # Sobel X with Otsu thresholding
            gradient = detect_vertical_edges(blurred)

            binary = threshold_gradient(gradient)

            # Connect vertical character edges
            sobel_closed = close_edges(
                binary,
                EDGE_CONFIG["sobel_closing_kernel"]
            )

            contours.extend(
                extract_contours(sobel_closed)
            )

    # 3. Geometric filtering
    candidates = filter_contours(
        contours,
        normalized.shape
    )

    # 4. Select the best candidate
    best = select_best_candidate(
        normalized,
        candidates,
        improved=(method in ("edge", "color"))
    )

    if best is None:
        return None, None

    # 5. Map bounding box to original resolution
    original_h, original_w = image.shape[:2]
    normalized_h, normalized_w = normalized.shape[:2]

    scale_x = original_w / normalized_w
    scale_y = original_h / normalized_h

    x, y, w, h = best["bbox"]

    x1 = max(0, int(np.floor(x * scale_x)))
    y1 = max(0, int(np.floor(y * scale_y)))

    x2 = min(
        original_w,
        int(np.ceil((x + w) * scale_x))
    )

    y2 = min(
        original_h,
        int(np.ceil((y + h) * scale_y))
    )

    bbox = (x1, y1, x2 - x1, y2 - y1)

    # 6. Crop the original-resolution plate
    plate = crop_plate(image, bbox)

    if plate.size == 0:
        return None, None

    # 7. Optional perspective correction
    if rectify:

        corners = find_plate_corners(best["contour"])

        if corners is not None:

            # Map corners to original resolution
            corners[:, 0] *= scale_x
            corners[:, 1] *= scale_y

            corrected = rectify_plate(image, corners)

            if corrected is not None:
                plate = corrected

    return plate, bbox