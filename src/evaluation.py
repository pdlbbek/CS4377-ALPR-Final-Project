from pathlib import Path


def calculate_iou(predicted_bbox, ground_truth_bbox):
    """Calculate Intersection over Union between two bounding boxes."""

    if predicted_bbox is None or ground_truth_bbox is None:
        return 0.0

    x1, y1, w1, h1 = predicted_bbox
    x2, y2, w2, h2 = ground_truth_bbox

    # Validate bounding box dimensions
    if min(w1, h1, w2, h2) <= 0:
        return 0.0

    # Calculate intersection boundaries
    x_left = max(x1, x2)
    y_top = max(y1, y2)

    x_right = min(x1 + w1, x2 + w2)
    y_bottom = min(y1 + h1, y2 + h2)

    # Calculate intersection dimensions
    intersection_width = max(0, x_right - x_left)
    intersection_height = max(0, y_bottom - y_top)

    intersection_area = (
        intersection_width * intersection_height
    )

    # Calculate individual bounding box areas
    predicted_area = w1 * h1
    ground_truth_area = w2 * h2

    # Calculate union area
    union_area = (
        predicted_area
        + ground_truth_area
        - intersection_area
    )

    return intersection_area / union_area



def read_annotation(annotation_path):
    """Read a license plate annotation file."""

    lines = Path(annotation_path).read_text().strip().splitlines()

    if len(lines) != 1:
        raise ValueError("Expected one annotation per image.")

    filename, x, y, w, h, *plate_text = lines[0].split()

    bbox = tuple(map(int, (x, y, w, h)))

    return filename, bbox, " ".join(plate_text)