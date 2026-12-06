import cv2
import math
import numpy as np

from src.preprocessing import (
    to_grayscale,
    gaussian_blur,
    to_hsv,
    sharpen_image
)
from src.evaluation import calculate_iou
from src.config import (
    EDGE_CONFIG,
    COLOR_CONFIG,
    PERSPECTIVE_CONFIG
)

def detect_edges(image, low_threshold=50, high_threshold=150):
    """Generate an edge map using Canny edge detection."""

    if not 0 <= low_threshold < high_threshold:
        raise ValueError("Invalid Canny thresholds.")

    return cv2.Canny(
        image,
        low_threshold,
        high_threshold,
        L2gradient=True
    )

def close_edges(edges, kernel_width=3, kernel_height=3,
                iterations=1):
    """Connect fragmented edges using morphological closing."""

    if min(kernel_width, kernel_height, iterations) <= 0:
        raise ValueError(
            "Kernel dimensions and iterations must be positive."
        )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (kernel_width, kernel_height)
    )

    return cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=iterations
    )

def extract_contours(
    edges,
    retrieval_mode=cv2.RETR_LIST,
    approximation_mode=cv2.CHAIN_APPROX_SIMPLE
):
    """Extract contours from a binary edge map."""

    contours, _ = cv2.findContours(
        edges,
        retrieval_mode,
        approximation_mode
    )

    return contours

def filter_contours(
    contours,
    image_shape,
    min_aspect_ratio=1.5,
    max_aspect_ratio=3.0,
    min_relative_area=0.08,
    max_relative_area=25.0,
    min_rectangularity=0.6
):
    """Filter contours using geometric properties."""

    image_height, image_width = image_shape[:2]
    image_area = image_height * image_width

    candidates = []

    for contour in contours:

        # Calculate bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)

        if w == 0 or h == 0:
            continue

        # Calculate geometric properties
        aspect_ratio = w / h

        bounding_area = w * h

        relative_area = (
            bounding_area / image_area
        ) * 100

        contour_area = cv2.contourArea(contour)

        rectangularity = contour_area / bounding_area

        # Apply aspect ratio filter
        if not min_aspect_ratio <= aspect_ratio <= max_aspect_ratio:
            continue

        # Apply relative area filter
        if not min_relative_area <= relative_area <= max_relative_area:
            continue

        # Apply rectangularity filter
        if rectangularity < min_rectangularity:
            continue

        # Store accepted candidate and its properties
        candidates.append({
            "contour": contour,
            "bbox": (x, y, w, h),
            "aspect_ratio": aspect_ratio,
            "relative_area": relative_area,
            "rectangularity": rectangularity
        })

    return candidates

def calculate_edge_density(edges, bbox):
    """Calculate the proportion of edge pixels inside a bounding box."""

    x, y, w, h = bbox

    if w <= 0 or h <= 0:
        return 0.0

    roi = edges[y:y + h, x:x + w]

    if roi.size == 0:
        return 0.0

    return cv2.countNonZero(roi) / roi.size

def calculate_area_score(
    relative_area,
    target_area=0.5364,
    area_std=1.0
):
    """Calculate a scale-aware relative area score."""

    if target_area <= 0 or area_std <= 0:
        raise ValueError("Invalid area scoring parameters.")

    if relative_area <= 0:
        return 0.0

    log_difference = math.log(relative_area / target_area)

    return math.exp(
        -(log_difference ** 2) / (2 * area_std ** 2)
    )

def calculate_aspect_ratio_score(
    aspect_ratio,
    target_aspect_ratio=2.0,
    aspect_ratio_std=0.25
):
    """Calculate Gaussian-based aspect ratio score."""

    if target_aspect_ratio <= 0 or aspect_ratio_std <= 0:
        raise ValueError("Invalid aspect ratio scoring parameters.")

    return math.exp(
        -((aspect_ratio - target_aspect_ratio) ** 2)
        / (2 * aspect_ratio_std ** 2)
    )

def score_candidates(
    candidates,
    target_aspect_ratio=2.0,
    aspect_ratio_weight=0.5,
    rectangularity_weight=0.5,
    edges=None,
    edge_density_weight=0.0,
    target_edge_density=0.22,
    edge_density_std=0.06,
    area_weight=0.0,
    target_area=0.5364,
    area_std=1.0,
    aspect_ratio_std=None
):
    """Rank candidates using geometry and edge density."""

    if target_aspect_ratio <= 0 or edge_density_std <= 0:
        raise ValueError("Invalid target or standard deviation.")

    weights = [
        aspect_ratio_weight,
        rectangularity_weight,
        edge_density_weight,
        area_weight
    ]

    total_weight = sum(weights)

    if min(weights) < 0 or total_weight <= 0:
        raise ValueError("Invalid scoring weights.")

    if edge_density_weight > 0 and edges is None:
        raise ValueError("Edge map required for edge density scoring.")

    scored_candidates = []

    for candidate in candidates:

        if aspect_ratio_std is None:
            aspect_ratio_score = 1 / (
                1 + abs(candidate["aspect_ratio"] - target_aspect_ratio)
            )
        else:
            aspect_ratio_score = calculate_aspect_ratio_score(
                candidate["aspect_ratio"],
                target_aspect_ratio=target_aspect_ratio,
                aspect_ratio_std=aspect_ratio_std
            )

        rectangularity_score = candidate["rectangularity"]

        edge_density = 0.0
        edge_density_score = 0.0

        if edges is not None:

            edge_density = calculate_edge_density(
                edges, candidate["bbox"]
            )

            edge_density_score = math.exp(
                -((edge_density - target_edge_density) ** 2)
                / (2 * edge_density_std ** 2)
            )

        area_score = calculate_area_score(
        candidate["relative_area"],
        target_area=target_area,
        area_std=area_std
        )
        
        score = (
            aspect_ratio_weight * aspect_ratio_score
            + rectangularity_weight * rectangularity_score
            + edge_density_weight * edge_density_score
            + area_weight * area_score
        ) / total_weight

        scored_candidate = candidate.copy()
        scored_candidate["area_score"] = area_score
        scored_candidate["edge_density"] = edge_density
        scored_candidate["edge_density_score"] = edge_density_score
        scored_candidate["score"] = score

        scored_candidates.append(scored_candidate)

    return sorted(
        scored_candidates,
        key=lambda candidate: candidate["score"],
        reverse=True
    )


def select_best_candidate(scored_candidates):
    """Return the highest-scoring candidate."""

    if not scored_candidates:
        return None

    return scored_candidates[0]

def crop_plate(image, candidate):
    """Extract the selected plate from the original image."""

    if candidate is None:
        return None

    x, y, w, h = candidate["bbox"]

    image_height, image_width = image.shape[:2]

    # Ensure the bounding box stays within the image
    x_start = max(0, x)
    y_start = max(0, y)

    x_end = min(image_width, x + w)
    y_end = min(image_height, y + h)

    if x_start >= x_end or y_start >= y_end:
        return None

    return image[y_start:y_end, x_start:x_end].copy()


def detect_plate_edge(
    image,
    kernel_size=5,
    sigma=0,
    low_threshold=50,
    high_threshold=150,
    min_aspect_ratio=1.5,
    max_aspect_ratio=3.0,
    min_relative_area=0.08,
    max_relative_area=25.0,
    min_rectangularity=0.6,
    target_aspect_ratio=2.0,
    aspect_ratio_weight=0.5,
    rectangularity_weight=0.5,
    use_closing=False,
    closing_kernel_width=3,
    closing_kernel_height=3,
    closing_iterations=1,
    edge_density_weight=0.0,
    target_edge_density=0.22,
    edge_density_std=0.06,
    sharpening_strength=0.0,
    use_sobel=False,
    sobel_kernel_size=3,
    sobel_threshold=None,
    sobel_closing_width=9,
    sobel_closing_height=3,
    sobel_closing_iterations=1,
    area_weight=0.0,
    target_area=0.5364,
    area_std=1.0,
    aspect_ratio_std=None,
    sobel_closing_widths=None
    ):
    """Detect and crop a license plate using edge-based detection."""

    if image is None or image.size == 0:
        return None, None

    # Step 1: Preprocessing
    gray = to_grayscale(image)


    if sharpening_strength > 0:
        gray = sharpen_image(gray, strength=sharpening_strength)


    blurred = gaussian_blur(
        gray, kernel_size, sigma
    )

    # Step 2: Edge detection
    edges = detect_edges(
        blurred, low_threshold, high_threshold
    )

    edge_maps = [edges]

    if use_closing:
        closed = close_edges(
            edges,
            kernel_width=closing_kernel_width,
            kernel_height=closing_kernel_height,
            iterations=closing_iterations
        )

        edge_maps.append(closed)

    if use_sobel:
        sobel = detect_vertical_edges(
            blurred,
            kernel_size=sobel_kernel_size
        )

        sobel_binary = threshold_gradient(
            sobel,
            threshold=sobel_threshold
        )

        widths = (
            [sobel_closing_width]
            if sobel_closing_widths is None
            else sobel_closing_widths
        )

        for width in widths:
            sobel_closed = close_edges(
                sobel_binary,
                kernel_width=width,
                kernel_height=sobel_closing_height,
                iterations=sobel_closing_iterations
            )

            edge_maps.append(sobel_closed)
    
    candidates = []

    for edge_map in edge_maps:

        contours = extract_contours(edge_map)

        filtered = filter_contours(
            contours,
            image.shape,
            min_aspect_ratio,
            max_aspect_ratio,
            min_relative_area,
            max_relative_area,
            min_rectangularity
        )

        candidates.extend(filtered)


    # Step 5: Candidate scoring
    scored_candidates = score_candidates(
        candidates,
        target_aspect_ratio=target_aspect_ratio,
        aspect_ratio_weight=aspect_ratio_weight,
        rectangularity_weight=rectangularity_weight,
        edges=edges,
        edge_density_weight=edge_density_weight,
        target_edge_density=target_edge_density,
        edge_density_std=edge_density_std,
        area_weight=area_weight,
        target_area=target_area,
        area_std=area_std,
        aspect_ratio_std=aspect_ratio_std

    )

    # Step 6: Candidate selection
    best_candidate = select_best_candidate(
        scored_candidates
    )

    if best_candidate is None:
        return None, None

    # Step 7: Plate cropping
    plate = crop_plate(image, best_candidate)

    if plate is None:
        return None, None

    return plate, best_candidate["bbox"]

def threshold_color(
    image,
    min_hue=0,
    max_hue=179,
    min_saturation=0,
    max_saturation=60,
    min_value=100,
    max_value=255
):
    """Generate a binary mask using HSV color thresholds."""

    hsv = to_hsv(image)

    lower = np.array([
        min_hue,
        min_saturation,
        min_value
    ])

    upper = np.array([
        max_hue,
        max_saturation,
        max_value
    ])

    mask = cv2.inRange(hsv, lower, upper)

    return mask

def clean_color_mask(
    mask,
    opening_kernel_width=3,
    opening_kernel_height=3,
    closing_kernel_width=5,
    closing_kernel_height=3,
    opening_iterations=1,
    closing_iterations=1
):
    """Clean the binary color mask using morphological operations."""

    opening_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (opening_kernel_width, opening_kernel_height)
    )

    closing_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (closing_kernel_width, closing_kernel_height)
    )

    opened = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        opening_kernel,
        iterations=opening_iterations
    )

    closed = cv2.morphologyEx(
        opened,
        cv2.MORPH_CLOSE,
        closing_kernel,
        iterations=closing_iterations
    )

    return closed

def detect_plate_color(
    image,
    min_hue=0,
    max_hue=179,
    min_saturation=0,
    max_saturation=60,
    min_value=100,
    max_value=255,
    opening_kernel_width=3,
    opening_kernel_height=3,
    closing_kernel_width=5,
    closing_kernel_height=3,
    opening_iterations=1,
    closing_iterations=1,
    min_aspect_ratio=1.5,
    max_aspect_ratio=3.0,
    min_relative_area=0.10,
    max_relative_area=25.0,
    min_rectangularity=0.4,
    target_aspect_ratio=2.0,
    aspect_ratio_weight=0.5,
    rectangularity_weight=0.5
):
    """Detect a license plate using HSV color thresholding."""

    if image is None or image.size == 0:
        return None, None

    mask = threshold_color(
        image,
        min_hue=min_hue,
        max_hue=max_hue,
        min_saturation=min_saturation,
        max_saturation=max_saturation,
        min_value=min_value,
        max_value=max_value
    )

    cleaned = clean_color_mask(
        mask,
        opening_kernel_width=opening_kernel_width,
        opening_kernel_height=opening_kernel_height,
        closing_kernel_width=closing_kernel_width,
        closing_kernel_height=closing_kernel_height,
        opening_iterations=opening_iterations,
        closing_iterations=closing_iterations
    )

    contours = extract_contours(cleaned)

    candidates = filter_contours(
        contours,
        image.shape,
        min_aspect_ratio=min_aspect_ratio,
        max_aspect_ratio=max_aspect_ratio,
        min_relative_area=min_relative_area,
        max_relative_area=max_relative_area,
        min_rectangularity=min_rectangularity
    )

    scored_candidates = score_candidates(
        candidates,
        target_aspect_ratio=target_aspect_ratio,
        aspect_ratio_weight=aspect_ratio_weight,
        rectangularity_weight=rectangularity_weight,
        edge_density_weight=0.0
    )

    best_candidate = select_best_candidate(scored_candidates)

    if best_candidate is None:
        return None, None

    plate = crop_plate(image, best_candidate)

    if plate is None:
        return None, None

    return plate, best_candidate["bbox"]

def detect_vertical_edges(image, kernel_size=3):
    """Detect vertical edges using the Sobel operator."""

    gradient_x = cv2.Sobel(
        image,
        cv2.CV_64F,
        dx=1,
        dy=0,
        ksize=kernel_size
    )

    absolute_gradient = np.abs(gradient_x)

    normalized = cv2.normalize(
        absolute_gradient,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return normalized.astype(np.uint8)

def threshold_gradient(gradient, threshold=None):
    """Convert a gradient image into a binary edge map."""

    if threshold is None:
        _, binary = cv2.threshold(
            gradient,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
    else:
        if not 0 <= threshold <= 255:
            raise ValueError("Threshold must be between 0 and 255.")

        _, binary = cv2.threshold(
            gradient,
            threshold,
            255,
            cv2.THRESH_BINARY
        )

    return binary

def find_plate_corners(contour, epsilon_ratio=0.02):
    if epsilon_ratio <= 0:
        raise ValueError("Epsilon ratio must be positive.")

    perimeter = cv2.arcLength(contour, True)

    if perimeter <= 0:
        return None

    epsilon = epsilon_ratio * perimeter

    polygon = cv2.approxPolyDP(contour, epsilon, True)

    if len(polygon) != 4:
        return None

    if not cv2.isContourConvex(polygon):
        return None

    return polygon.reshape(4, 2).astype(np.float32)

def expand_bbox(bbox, image_shape, padding_ratio=0.15):
    if padding_ratio < 0:
        raise ValueError("Padding ratio must be non-negative.")

    x, y, w, h = bbox
    image_height, image_width = image_shape[:2]

    padding_x = int(round(w * padding_ratio))
    padding_y = int(round(h * padding_ratio))

    x_start = max(0, x - padding_x)
    y_start = max(0, y - padding_y)

    x_end = min(image_width, x + w + padding_x)
    y_end = min(image_height, y + h + padding_y)

    return (
        x_start,
        y_start,
        x_end - x_start,
        y_end - y_start
    )

def order_corners(corners):
    corners = np.asarray(corners, dtype=np.float32)

    if corners.shape != (4, 2):
        raise ValueError("Expected four corner coordinates.")

    ordered = np.zeros((4, 2), dtype=np.float32)

    coordinate_sum = corners.sum(axis=1)
    coordinate_diff = np.diff(corners, axis=1).ravel()

    ordered[0] = corners[np.argmin(coordinate_sum)]
    ordered[1] = corners[np.argmin(coordinate_diff)]
    ordered[2] = corners[np.argmax(coordinate_sum)]
    ordered[3] = corners[np.argmax(coordinate_diff)]

    if len(np.unique(ordered, axis=0)) != 4:
        return None

    return ordered


def calculate_destination_size(ordered_corners):
    tl, tr, br, bl = ordered_corners

    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)

    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)

    width = int(round(max(width_top, width_bottom)))
    height = int(round(max(height_left, height_right)))

    if width < 2 or height < 2:
        return None

    return width, height

def rectify_plate(image, corners):
    ordered = order_corners(corners)

    if ordered is None:
        return None

    dimensions = calculate_destination_size(ordered)

    if dimensions is None:
        return None

    width, height = dimensions

    destination = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype=np.float32)

    transformation_matrix = cv2.getPerspectiveTransform(
        ordered,
        destination
    )

    corrected_plate = cv2.warpPerspective(
        image,
        transformation_matrix,
        (width, height)
    )

    return corrected_plate

def select_plate_corners(
    corner_candidates,
    reference_bbox,
    min_iou=0.70
):
    best_corners = None
    best_iou = 0.0

    for corners in corner_candidates:
        candidate_bbox = cv2.boundingRect(corners)

        iou = calculate_iou(
            candidate_bbox,
            reference_bbox
        )

        if iou >= min_iou and iou > best_iou:
            best_iou = iou
            best_corners = corners

    return best_corners

def correct_plate_perspective(
    image,
    bbox,
    padding_ratio=0.15,
    kernel_size=5,
    sigma=0,
    low_threshold=30,
    high_threshold=90,
    epsilon_ratio=0.02,
    min_iou=0.70,
    use_closing=False,
    closing_kernel_width=3,
    closing_kernel_height=3
):
    if image is None or bbox is None:
        return None

    # Expand the detected bounding box
    x, y, w, h = expand_bbox(
        bbox,
        image.shape,
        padding_ratio=padding_ratio
    )

    roi = image[y:y+h, x:x+w].copy()

    if roi.size == 0:
        return None

    # Convert bounding box to ROI coordinates
    bx, by, bw, bh = bbox
    reference_bbox = (bx - x, by - y, bw, bh)

    # Preprocessing and edge detection
    gray = to_grayscale(roi)
    blurred = gaussian_blur(gray, kernel_size, sigma)
    edges = detect_edges(
        blurred,
        low_threshold,
        high_threshold
    )

    # Generate edge maps
    edge_maps = [edges]

    if use_closing:
        closed_edges = close_edges(
            edges,
            kernel_width=closing_kernel_width,
            kernel_height=closing_kernel_height,
            iterations=1
        )

        edge_maps.append(closed_edges)

    # Extract potential plate corners
    corner_candidates = []

    for edge_map in edge_maps:
        contours = extract_contours(edge_map)

        for contour in contours:
            corners = find_plate_corners(
                contour,
                epsilon_ratio=epsilon_ratio
            )

            if corners is not None:
                corner_candidates.append(corners)

    # Select the best quadrilateral
    best_corners = select_plate_corners(
        corner_candidates,
        reference_bbox,
        min_iou=min_iou
    )

    if best_corners is None:
        return None

    # Apply perspective transformation
    return rectify_plate(roi, best_corners)

def detect_plate(image, method="edge", rectify=True):

    if method == "edge":
        plate, bbox = detect_plate_edge(
            image, **EDGE_CONFIG
        )

    elif method == "color":
        plate, bbox = detect_plate_color(
            image, **COLOR_CONFIG
        )

    else:
        raise ValueError(f"Unknown detection method: {method}")

    if plate is None or bbox is None:
        return None, None

    if rectify:
        corrected = correct_plate_perspective(
            image,
            bbox,
            **PERSPECTIVE_CONFIG
        )

        if corrected is not None:
            plate = corrected

    return plate, bbox