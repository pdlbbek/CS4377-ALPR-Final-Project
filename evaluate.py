import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from src.plate_detection import detect_plate
from src.evaluation import calculate_iou


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("data_dir", type=Path)

    parser.add_argument(
        "--method",
        choices=["baseline", "edge", "color"],
        default="edge"
    )

    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    annotations = sorted(args.data_dir.glob("*.txt"))

    if not annotations:
        raise ValueError("No annotation files found.")

    results = []

    # Evaluate each annotated image
    for i, annotation in enumerate(annotations, 1):

        # Read ground truth
        filename, x, y, w, h, *_ = (
            annotation.read_text().split()
        )

        ground_truth = (
            int(x), int(y), int(w), int(h)
        )

        image = cv2.imread(
            str(args.data_dir / filename)
        )

        if image is None:
            raise ValueError(
                f"Unable to read image: {filename}"
            )

        # Detect license plate
        _, predicted = detect_plate(
            image,
            method=args.method,
            rectify=False
        )

        # Calculate IoU
        iou = (
            calculate_iou(ground_truth, predicted)
            if predicted is not None
            else 0.0
        )

        # Classify detection result
        if predicted is None:
            status = "missing"

        elif iou >= args.iou_threshold:
            status = "correct"

        else:
            status = "incorrect"

        results.append({
            "filename": filename,
            "ground_truth_bbox": ground_truth,
            "predicted_bbox": predicted,
            "iou": iou,
            "status": status
        })

        print(
            f"[{i}/{len(annotations)}] "
            f"{filename}: "
            f"IoU={iou:.4f}, {status}"
        )

    # Calculate overall performance
    total = len(results)

    correct = sum(
        r["status"] == "correct" for r in results
    )

    incorrect = sum(
        r["status"] == "incorrect" for r in results
    )

    missing = sum(
        r["status"] == "missing" for r in results
    )

    accuracy = correct / total * 100

    mean_iou = np.mean([
        r["iou"] for r in results
    ])

    # Display evaluation summary
    print("\n" + "=" * 50)
    print("DETECTION EVALUATION")
    print("=" * 50)

    print(f"Method:              {args.method}")
    print(f"IoU threshold:       {args.iou_threshold}")
    print(f"Total images:        {total}")
    print(f"Correct detections:  {correct}")
    print(f"Incorrect detections:{incorrect:>4}")
    print(f"Missing detections:  {missing}")
    print(f"Detection accuracy:  {accuracy:.2f}%")
    print(f"Mean IoU:            {mean_iou:.4f}")

    # Save individual image results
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