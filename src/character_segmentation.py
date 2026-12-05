# Developed with ChatGPT assistance.
# OpenCV supplies basic image operations; filtering, ordering,
# cropping, and normalization logic are implemented here.

import cv2
import numpy as np


def normalize_character(character):
    """Fit a binary character onto a 20-by-32 black canvas."""
    if character is None or character.size == 0:
        raise ValueError("Character image is empty")
    if character.ndim != 2:
        raise ValueError("Expected a single-channel binary image")

    height, width = character.shape

    # Resize proportionally and leave space for padding.
    scale = min(16 / width, 28 / height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    resized = cv2.resize(
        character,
        (new_width, new_height),
        interpolation=cv2.INTER_NEAREST
    )

    # Center the character on a black canvas.
    canvas = np.zeros((32, 20), dtype=np.uint8)
    x = (20 - new_width) // 2
    y = (32 - new_height) // 2
    canvas[y:y + new_height, x:x + new_width] = resized

    return canvas


def segment_characters(
    plate,
    method="otsu",
    cleanup=False,
    min_height_ratio=0.4,
    max_height_ratio=0.9,
    max_width_ratio=0.2,
    adaptive_block_size=15,
    adaptive_c=5,
    reject_side_border=False
):
    """Return normalized crops, boxes, and the binary image.

    Expects an upright, cropped plate with dark characters on a
    light background. Reading order assumes a single text row.

    Optional side-border rejection removes components touching
    the left or right crop boundary. It may also remove real
    characters when the plate is cropped too tightly.
    """
    if plate is None or plate.size == 0:
        raise ValueError("Plate image is empty")

    if plate.ndim == 3 and plate.shape[2] == 3:
        gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    elif plate.ndim == 2:
        gray = plate.copy()
    else:
        raise ValueError("Expected a grayscale or BGR plate image")

    # Compare one global cutoff with locally calculated cutoffs.
    if method == "otsu":
        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

    elif method == "adaptive":
        if adaptive_block_size < 3 or adaptive_block_size % 2 == 0:
            raise ValueError("Adaptive block size must be odd and >= 3")

        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            adaptive_block_size,
            adaptive_c
        )

    else:
        raise ValueError("Method must be 'otsu' or 'adaptive'")

    # Optional opening removes small marks but may erase thin strokes.
    if cleanup:
        kernel = np.ones((2, 2), dtype=np.uint8)
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN, kernel
        )

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    plate_height, plate_width = binary.shape
    candidates = []

    for component_id in range(1, count):
        x, y, width, height, area = map(
            int, stats[component_id]
        )

        # Optional rejection of components touching a side boundary.
        touches_side = (
            x == 0 or x + width == plate_width
        )
        if reject_side_border and touches_side:
            continue

        # Keep components with plausible character dimensions.
        if (
            min_height_ratio * plate_height
            <= height
            <= max_height_ratio * plate_height
            and 0 < width <= max_width_ratio * plate_width
        ):
            candidates.append(
                (x, y, width, height, component_id)
            )

    # Put candidates in left-to-right reading order.
    candidates.sort(key=lambda box: box[0])

    character_images = []
    boxes = []

    for x, y, width, height, component_id in candidates:
        # Isolate this component without including other white marks.
        component = labels[y:y + height, x:x + width]
        character = np.where(
            component == component_id, 255, 0
        ).astype(np.uint8)

        character_images.append(
            normalize_character(character)
        )
        boxes.append((x, y, width, height))

    return character_images, boxes, binary