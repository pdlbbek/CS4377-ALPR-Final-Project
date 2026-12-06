# Development recognition check written with ChatGPT assistance.
from pathlib import Path

import cv2
import numpy as np

from src.character_segmentation import segment_characters
from src.character_recognition import CharacterRecognizer


PROJECT = Path(__file__).resolve().parent

# Reconstruct the recognizer from the saved training samples.
with np.load(
    PROJECT / "models/character_training.npz",
    allow_pickle=False
) as data:
    recognizer = CharacterRecognizer(
        neighbors=int(data["neighbors"].item())
    )
    recognizer.fit(data["characters"], data["labels"])

image = cv2.imread(str(PROJECT / "data/kaggle/Cars9.png"))
if image is None:
    raise FileNotFoundError("Could not load data/kaggle/Cars9.png")

# Development crop from the public annotation.
plate = image[224:247, 164:272]
expected = "MH01AV8866"

output = PROJECT / "outputs/recognition_check"
output.mkdir(parents=True, exist_ok=True)

print("Expected:", expected)


for threshold_method in ("otsu", "adaptive"):
    characters, boxes, binary = segment_characters(
        plate, method=threshold_method
    )

    print(f"\n{threshold_method}: {len(characters)} candidates")

    for recognition_method in ("template", "knn"):
        predicted = recognizer.recognize_plate(
            characters, method=recognition_method
        )
        print(
            f"  {recognition_method}: {predicted} "
            f"| Exact match: {predicted == expected}"
        )

    cv2.imwrite(
        str(output / f"{threshold_method}_binary.png"), binary
    )

    # Save all normalized crops in reading order for inspection.
    if characters:
        strip = np.hstack(characters)
        preview = cv2.resize(
            strip, None, fx=4, fy=4,
            interpolation=cv2.INTER_NEAREST
        )
        cv2.imwrite(
            str(output / f"{threshold_method}_characters.png"),
            preview
        )

print("\nThis is one development example, not overall test accuracy.")