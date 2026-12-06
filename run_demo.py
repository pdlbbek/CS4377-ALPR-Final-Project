import argparse

import cv2
import matplotlib.pyplot as plt

from src.preprocessing import to_grayscale, gaussian_blur
from src.plate_detection import (
    detect_edges,
    extract_contours,
    filter_contours,
    score_candidates,
    select_best_candidate,
    crop_plate

)
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to the input image")
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--sigma", type=float, default=0)
    parser.add_argument("--low-threshold", type=float, default=50)
    parser.add_argument("--high-threshold", type=float, default=150)
    parser.add_argument("--min-aspect-ratio", type=float, default=1.5)
    parser.add_argument("--max-aspect-ratio", type=float, default=3.0)
    parser.add_argument("--min-relative-area", type=float, default=0.08)
    parser.add_argument("--max-relative-area", type=float, default=25.0)
    parser.add_argument("--min-rectangularity", type=float, default=0.6)
    parser.add_argument("--target-aspect-ratio", type=float, default=2.0)
    parser.add_argument("--aspect-ratio-weight", type=float, default=0.5)
    parser.add_argument("--rectangularity-weight", type=float, default=0.5)
    args = parser.parse_args()

    # Load the original image
    image = cv2.imread(args.image)

    if image is None:
        raise ValueError(f"Cannot read image: {args.image}")

    # Convert to grayscale
    gray = to_grayscale(image)

    blurred = gaussian_blur(
    gray,
    kernel_size=args.kernel_size,
    sigma=args.sigma
    )

    edges = detect_edges(
    blurred,
    low_threshold=args.low_threshold,
    high_threshold=args.high_threshold
    )

    contours = extract_contours(edges)

    print("Total contours detected:", len(contours))

    # Copy the original image for visualization
    contour_image = image.copy()

    cv2.drawContours(
        contour_image,
        contours,
        -1,
        (0, 255, 0),
        2
    )

    candidates = filter_contours(
    contours,
    image.shape,
    min_aspect_ratio=args.min_aspect_ratio,
    max_aspect_ratio=args.max_aspect_ratio,
    min_relative_area=args.min_relative_area,
    max_relative_area=args.max_relative_area,
    min_rectangularity=args.min_rectangularity
    )

    print("Candidates after filtering:", len(candidates))

    candidate_image = image.copy()

    for i, candidate in enumerate(candidates, start=1):

        x, y, w, h = candidate["bbox"]

        cv2.rectangle(
            candidate_image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        print(
            f"Candidate {i}: "
            f"AR={candidate['aspect_ratio']:.3f}, "
            f"Area={candidate['relative_area']:.3f}%, "
            f"Rectangularity={candidate['rectangularity']:.3f}"
        )

    scored_candidates = score_candidates(
    candidates,
    target_aspect_ratio=args.target_aspect_ratio,
    aspect_ratio_weight=args.aspect_ratio_weight,
    rectangularity_weight=args.rectangularity_weight
    )

    best_candidate = select_best_candidate(scored_candidates)

    for rank, candidate in enumerate(scored_candidates, start=1):
        print(
            f"Rank {rank}: "
            f"BBox={candidate['bbox']}, "
            f"Score={candidate['score']:.4f}"
        )

    selected_image = image.copy()

    if best_candidate is not None:

        x, y, w, h = best_candidate["bbox"]

        cv2.rectangle(
            selected_image,
            (x, y),
            (x + w - 1, y + h - 1),
            (0, 255, 0),
            2
        )

        print("Selected bounding box:", best_candidate["bbox"])

    else:
        print("No license plate candidate found.")

    plate = crop_plate(image, best_candidate)

    if plate is not None:
        print("Cropped plate shape:", plate.shape)

        plt.figure("Detected License Plate", figsize=(6, 3))

        plt.imshow(cv2.cvtColor(plate, cv2.COLOR_BGR2RGB))
        plt.title("Cropped License Plate")
        plt.axis("off")
    else:
        print("No plate could be cropped.")

    # Inspect image dimensions
    print("Original image shape:", image.shape)
    print("Grayscale image shape:", gray.shape)

    # Visualize both images
    fig, axes = plt.subplots(1, 7, figsize=(35, 6))

    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original Image")

    axes[1].imshow(gray, cmap="gray")
    axes[1].set_title("Grayscale Image")

    axes[2].imshow(blurred, cmap="gray")
    axes[2].set_title(
    f"Gaussian Blur ({args.kernel_size}x{args.kernel_size})"
    ) 

    axes[3].imshow(edges, cmap="gray")
    axes[3].set_title("Canny Edge Detection")

    axes[4].imshow(
    cv2.cvtColor(contour_image, cv2.COLOR_BGR2RGB)
    )
    axes[4].set_title(f"Contours ({len(contours)})")

    axes[5].imshow(
    cv2.cvtColor(candidate_image, cv2.COLOR_BGR2RGB)
    )

    axes[5].set_title(f"Candidates ({len(candidates)})")
    axes[6].imshow(
    cv2.cvtColor(selected_image, cv2.COLOR_BGR2RGB)
    )

    axes[6].set_title("Selected Candidate")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.show()

 


if __name__ == "__main__":
    main()