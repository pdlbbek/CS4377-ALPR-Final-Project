# Recognition evaluation using manually annotated plate boxes.
# Developed with ChatGPT assistance.
import csv
from pathlib import Path

import cv2
import numpy as np

from src.character_recognition import CharacterRecognizer
from src.character_segmentation import segment_characters


PROJECT = Path(__file__).resolve().parent


def main():
    with np.load(
        PROJECT / "models/character_training.npz", allow_pickle=False
    ) as data:
        recognizer = CharacterRecognizer(
            neighbors=int(data["neighbors"].item())
        )
        recognizer.fit(data["characters"], data["labels"])

    with (PROJECT / "annotations/own_test.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("No test photos are listed in own_test.csv")

    methods = ("template", "knn")
    exact_matches = dict.fromkeys(methods, 0)

    # Both recognizers receive the same crops for a fair comparison.
    for row in rows:
        name = row["filename"]
        expected = row["plate_text"]
        image = cv2.imread(str(PROJECT / "data/own_test" / name))
        if image is None:
            raise ValueError(f"Could not read test image: {name}")

        x1, y1, x2, y2 = (
            int(row[key]) for key in ("xmin", "ymin", "xmax", "ymax")
        )
        height, width = image.shape[:2]
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Invalid plate box: {name}")

        plate = image[y1:y2, x1:x2]
        characters, _, _ = segment_characters(
            plate, method="otsu", reject_side_border=True
        )
        print(f"\n{name} | expected {expected} | {len(characters)} candidates")
        for method in methods:
            prediction = recognizer.recognize_plate(characters, method=method)
            matched = prediction == expected
            exact_matches[method] += matched
            print(f"  {method}: {prediction or '(empty)'} | exact match: {matched}")

    vehicles = {row["vehicle_id"] for row in rows}
    print(f"\nEvaluated {len(rows)} photos from {len(vehicles)} vehicles")
    for method in methods:
        correct = exact_matches[method]
        print(f"{method}: {correct}/{len(rows)} exact matches "
              f"({correct / len(rows):.1%})")


if __name__ == "__main__":
    main()