import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from src.plate_detection import detect_plate_edge, detect_plate_color
from src.evaluation import calculate_iou, read_annotation


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kernel-size", type=int, default=5)
    parser.add_argument("--sigma", type=float, default=0)
    parser.add_argument("--low-threshold", type=float, default=50)
    parser.add_argument("--high-threshold", type=float, default=150)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--min-aspect-ratio", type=float, default=1.5)
    parser.add_argument("--max-aspect-ratio", type=float, default=3.0)
    parser.add_argument("--min-relative-area", type=float, default=0.08)
    parser.add_argument("--max-relative-area", type=float, default=25.0)
    parser.add_argument("--min-rectangularity", type=float, default=0.6)
    parser.add_argument("--use-closing", action="store_true")
    parser.add_argument("--closing-kernel-width", type=int, default=3)
    parser.add_argument("--closing-kernel-height", type=int, default=3)
    parser.add_argument("--closing-iterations", type=int, default=1)
    parser.add_argument("--target-aspect-ratio", type=float, default=2.0)
    parser.add_argument("--aspect-ratio-weight", type=float, default=0.5)
    parser.add_argument("--rectangularity-weight", type=float, default=0.5)
    parser.add_argument("--edge-density-weight", type=float, default=0.0)
    parser.add_argument("--target-edge-density", type=float, default=0.22)
    parser.add_argument("--edge-density-std", type=float, default=0.06)
    parser.add_argument(
    "--sharpening-strength",
    type=float,
    default=0.0
    )
    parser.add_argument("--use-sobel", action="store_true")
    parser.add_argument("--sobel-kernel-size", type=int, default=3)
    parser.add_argument("--sobel-threshold", type=int, default=None)
    parser.add_argument("--sobel-closing-width", type=int, default=9)
    parser.add_argument("--sobel-closing-height", type=int, default=3)
    parser.add_argument("--sobel-closing-iterations", type=int, default=1)

    parser.add_argument(
    "--method",
    choices=["edge", "color"],
    default="edge"
    )
    parser.add_argument("--area-weight", type=float, default=0.0)
    parser.add_argument("--target-area", type=float, default=0.5364)
    parser.add_argument("--area-std", type=float, default=1.0)
    parser.add_argument("--aspect-ratio-std", type=float, default=None)
    parser.add_argument(
    "--sobel-closing-widths",
    type=int,
    nargs="+",
    default=None
    )
    

    # HSV thresholding parameters
    parser.add_argument("--min-hue", type=int, default=0)
    parser.add_argument("--max-hue", type=int, default=179)
    parser.add_argument("--min-saturation", type=int, default=0)
    parser.add_argument("--max-saturation", type=int, default=60)
    parser.add_argument("--min-value", type=int, default=100)
    parser.add_argument("--max-value", type=int, default=255)

    # Color morphology parameters
    parser.add_argument("--opening-kernel-width", type=int, default=3)
    parser.add_argument("--opening-kernel-height", type=int, default=3)
    parser.add_argument("--opening-iterations", type=int, default=1)

    args = parser.parse_args()

    annotations = sorted(args.data_dir.glob("*.txt"))

    if not annotations:
        raise ValueError("No annotation files found.")

    results = []

    for annotation_path in annotations:

        # Read ground truth
        filename, ground_truth_bbox, _ = read_annotation(
            annotation_path
        )

        # Load image
        image_path = args.data_dir / filename
        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")

        if args.method == "edge":
            # Detect license plate
            plate, predicted_bbox = detect_plate_edge(
                image,
                kernel_size=args.kernel_size,
                sigma=args.sigma,
                low_threshold=args.low_threshold,
                high_threshold=args.high_threshold,
                min_aspect_ratio=args.min_aspect_ratio,
                max_aspect_ratio=args.max_aspect_ratio,
                min_relative_area=args.min_relative_area,
                max_relative_area=args.max_relative_area,
                min_rectangularity=args.min_rectangularity,
                use_closing=args.use_closing,
                closing_kernel_width=args.closing_kernel_width,
                closing_kernel_height=args.closing_kernel_height,
                closing_iterations=args.closing_iterations,
                target_aspect_ratio=args.target_aspect_ratio,
                aspect_ratio_weight=args.aspect_ratio_weight,
                rectangularity_weight=args.rectangularity_weight,
                edge_density_weight=args.edge_density_weight,
                target_edge_density=args.target_edge_density,
                edge_density_std=args.edge_density_std,
                sharpening_strength=args.sharpening_strength,
                use_sobel=args.use_sobel,
                sobel_kernel_size=args.sobel_kernel_size,
                sobel_threshold=args.sobel_threshold,
                sobel_closing_width=args.sobel_closing_width,
                sobel_closing_height=args.sobel_closing_height,
                sobel_closing_iterations=args.sobel_closing_iterations,
                area_weight=args.area_weight,
                target_area=args.target_area,
                area_std=args.area_std,
                aspect_ratio_std=args.aspect_ratio_std,
                sobel_closing_widths=args.sobel_closing_widths
            )

        else:
            plate, predicted_bbox = detect_plate_color(
                image,
                min_hue=args.min_hue,
                max_hue=args.max_hue,
                min_saturation=args.min_saturation,
                max_saturation=args.max_saturation,
                min_value=args.min_value,
                max_value=args.max_value,
                opening_kernel_width=args.opening_kernel_width,
                opening_kernel_height=args.opening_kernel_height,
                closing_kernel_width=args.closing_kernel_width,
                closing_kernel_height=args.closing_kernel_height,
                opening_iterations=args.opening_iterations,
                closing_iterations=args.closing_iterations,
                min_aspect_ratio=args.min_aspect_ratio,
                max_aspect_ratio=args.max_aspect_ratio,
                min_relative_area=args.min_relative_area,
                max_relative_area=args.max_relative_area,
                min_rectangularity=args.min_rectangularity,
                target_aspect_ratio=args.target_aspect_ratio,
                aspect_ratio_weight=args.aspect_ratio_weight,
                rectangularity_weight=args.rectangularity_weight
            )

        # Evaluate detection
        iou = calculate_iou(
            predicted_bbox,
            ground_truth_bbox
        )

        success = iou >= args.iou_threshold

        # Store individual result
        results.append({
            "filename": filename,
            "ground_truth_bbox": ground_truth_bbox,
            "predicted_bbox": predicted_bbox,
            "iou": iou,
            "candidate_found": predicted_bbox is not None,
            "success": success
        })

    # Calculate overall metrics
    total = len(results)

    successful = sum(
        result["success"] for result in results
    )

    no_detection = sum(
        not result["candidate_found"] for result in results
    )

    incorrect = total - successful - no_detection

    accuracy = successful / total * 100

    mean_iou = np.mean([
        result["iou"] for result in results
    ])

    # Display results
    print(f"\n{args.method.upper()}-BASED DETECTION RESULTS")
    print("-" * 40)
    print(f"Total images: {total}")
    print(f"Successful detections: {successful}")
    print(f"Incorrect detections: {incorrect}")
    print(f"No detection: {no_detection}")
    print(f"Detection accuracy: {accuracy:.2f}%")
    print(f"Mean IoU: {mean_iou:.4f}")

    # Save individual results
    args.output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with args.output.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()