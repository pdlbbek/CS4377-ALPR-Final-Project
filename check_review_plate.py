# Development comparison written with ChatGPT assistance.

from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from src.character_recognition import CharacterRecognizer
from src.character_segmentation import segment_characters


PROJECT = Path(__file__).resolve().parent
DATASET = Path(r"C:\Users\ayush\Downloads\archive")
expected = "MH01AE8017"

# Reconstruct the recognizer from the saved training samples.
with np.load(
    PROJECT / "models/character_training.npz",
    allow_pickle=False
) as data:
    training_sources = set(data["sources"].tolist())

    # These two images show the same plate identity.
    if training_sources.intersection({"Cars199_0", "Cars210_0"}):
        raise ValueError("This plate identity is already in training")

    recognizer = CharacterRecognizer(
        neighbors=int(data["neighbors"].item())
    )
    recognizer.fit(
        data["characters"], data["labels"]
    )

# Read the development plate location from its XML annotation.
annotation = DATASET / "annotations/Cars199.xml"
root = ET.parse(annotation).getroot()

filename = root.findtext("filename")
if not filename:
    raise ValueError("Annotation is missing the image filename")

image = cv2.imread(str(DATASET / "images" / filename))
if image is None:
    raise FileNotFoundError(f"Could not load {filename}")

box = root.find("object/bndbox")
if box is None:
    raise ValueError("Annotation is missing the plate box")

xmin, ymin, xmax, ymax = [
    int(float(box.findtext(name)))
    for name in ("xmin", "ymin", "xmax", "ymax")
]

image_height, image_width = image.shape[:2]
plate = image[
    max(0, ymin):min(image_height, ymax),
    max(0, xmin):min(image_width, xmax)
]

output = PROJECT / "outputs/border_check"
output.mkdir(parents=True, exist_ok=True)

print("Expected:", expected)

# Compare the original filtering with side-border rejection.
for reject_border in (False, True):
    characters, boxes, binary = segment_characters(
        plate,
        method="otsu",
        reject_side_border=reject_border
    )

    print(f"\nReject side border: {reject_border}")
    print("Candidates:", len(characters))
    print("Boxes:", boxes)

    for method in ("template", "knn"):
        predicted = recognizer.recognize_plate(
            characters, method=method
        )

        print(
            f"{method}: {predicted} "
            f"| Exact match: {predicted == expected}"
        )

    # Save the selected boxes for visual inspection.
    boxed = plate.copy()

    for x, y, width, height in boxes:
        cv2.rectangle(
            boxed,
            (x, y),
            (x + width - 1, y + height - 1),
            (0, 255, 0),
            1
        )

    cv2.imwrite(
        str(output / f"border_filter_{reject_border}.png"),
        boxed
    )

print("\nDevelopment comparison only; not final test accuracy.")