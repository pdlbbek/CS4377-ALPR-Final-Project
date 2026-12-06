import argparse
import math

import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.preprocessing import (
    normalize_resolution,
    to_grayscale,
    gaussian_blur
)

from src.plate_detection import (
    detect_edges,
    detect_vertical_edges,
    threshold_gradient,
    threshold_color,
    open_regions,
    close_edges,
    extract_contours,
    filter_contours,
    select_best_candidate,
    detect_plate
)

from src.config import (
    PREPROCESSING_CONFIG,
    EDGE_CONFIG,
    COLOR_CONFIG
)


def show_image(ax, image, title):
    """Display an image in a subplot."""

    ax.set_title(title)
    ax.axis("off")

    if image is None or image.size == 0:
        ax.text(
            0.5, 0.5,
            "No detection",
            ha="center",
            va="center"
        )
        return

    if image.ndim == 2:
        ax.imshow(image, cmap="gray")
    else:
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("image_path")

    parser.add_argument(
        "--method",
        choices=["baseline", "edge", "color"],
        default="edge"
    )

    args = parser.parse_args()

    image = cv2.imread(args.image_path)

    if image is None:
        raise ValueError(
            f"Unable to read image: {args.image_path}"
        )

    # 1. Resolution normalization
    normalized, _ = normalize_resolution(
        image,
        PREPROCESSING_CONFIG["max_dimension"]
    )

    stages = [
        (image, "Original Image"),
        (normalized, "Normalized Image")
    ]

    # 2. Generate contours using the selected method
    if args.method == "color":

        mask = threshold_color(normalized)

        opened = open_regions(
            mask,
            COLOR_CONFIG["opening_kernel"]
        )

        closed = close_edges(
            opened,
            COLOR_CONFIG["closing_kernel"]
        )

        contours = extract_contours(mask)
        contours.extend(extract_contours(opened))
        contours.extend(extract_contours(closed))

        stages.extend([
            (mask, "HSV Thresholding"),
            (opened, "Morphological Opening"),
            (closed, "Morphological Closing")
        ])

    else:

        gray = to_grayscale(normalized)

        blurred = gaussian_blur(
            gray,
            PREPROCESSING_CONFIG["kernel_size"],
            PREPROCESSING_CONFIG["sigma"]
        )

        canny = detect_edges(blurred)

        contours = extract_contours(canny)

        stages.extend([
            (gray, "Grayscale"),
            (blurred, "Gaussian Blur"),
            (canny, "Canny Edges")
        ])

        if args.method == "edge":

            canny_closed = close_edges(
                canny,
                EDGE_CONFIG["closing_kernel"]
            )

            sobel = detect_vertical_edges(blurred)

            otsu = threshold_gradient(sobel)

            sobel_closed = close_edges(
                otsu,
                EDGE_CONFIG["sobel_closing_kernel"]
            )

            contours.extend(extract_contours(canny_closed))
            contours.extend(extract_contours(sobel_closed))

            stages.extend([
                (canny_closed, "Closed Canny"),
                (sobel, "Sobel X"),
                (otsu, "Otsu Threshold"),
                (sobel_closed, "Closed Sobel")
            ])

    # 3. Geometric filtering
    candidates = filter_contours(
        contours,
        normalized.shape
    )

    candidate_image = normalized.copy()

    for candidate in candidates:

        x, y, w, h = candidate["bbox"]

        cv2.rectangle(
            candidate_image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    # 4. Candidate selection
    best = select_best_candidate(
        normalized,
        candidates,
        improved=(args.method in ("edge", "color"))
    )

    selected_image = normalized.copy()

    if best is not None:

        x, y, w, h = best["bbox"]

        cv2.rectangle(
            selected_image,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            2
        )

    # 5. Plate extraction
    plate, bbox = detect_plate(
        image,
        method=args.method,
        rectify=False
    )

    # 6. Perspective correction
    corrected_plate, _ = detect_plate(
        image,
        method=args.method,
        rectify=True
    )

    if plate is None or corrected_plate is None:
        perspective_status = "No detection"

    elif np.array_equal(plate, corrected_plate):
        perspective_status = "Unchanged"

    else:
        perspective_status = "Transformed"

    stages.extend([
        (candidate_image, "Filtered Candidates"),
        (selected_image, "Selected Candidate"),
        (plate, "Cropped Plate"),
        (
            corrected_plate,
            f"Perspective Correction ({perspective_status})"
        )
    ])

    # 7. Display processing stages
    columns = 4
    rows = math.ceil(len(stages) / columns)

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(18, 3.5 * rows),
        squeeze=False
    )

    for index, (stage_image, title) in enumerate(stages):

        show_image(
            axes.flat[index],
            stage_image,
            f"{index + 1}. {title}"
        )

    # Hide unused subplots
    for ax in list(axes.flat)[len(stages):]:
        ax.axis("off")

    fig.suptitle(
        f"License Plate Detection — {args.method.upper()}",
        fontsize=16
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # 8. Print detection information
    print("\n" + "=" * 50)
    print("LICENSE PLATE DETECTION")
    print("=" * 50)

    print(f"Method:              {args.method}")
    print(f"Total contours:      {len(contours)}")
    print(f"Accepted candidates: {len(candidates)}")
    print(f"Detected bbox:       {bbox}")
    print(f"Perspective:         {perspective_status}")

    if best is not None:

        print(
            f"Aspect ratio:        "
            f"{best['aspect_ratio']:.4f}"
        )

        print(
            f"Relative area:       "
            f"{best['relative_area']:.4f}%"
        )

        print(
            f"Rectangularity:      "
            f"{best['rectangularity']:.4f}"
        )

        if args.method in ("edge", "color"):

            print(
                f"Character structure: "
                f"{best['structure_score']:.4f}"
            )

            print(
                f"Final score:         "
                f"{best['score']:.4f}"
            )

    plt.show()


if __name__ == "__main__":
    main()