# Development comparison written with ChatGPT assistance.
from pathlib import Path
import cv2
from src.character_segmentation import segment_characters

image = cv2.imread("data/kaggle/Cars9.png")
if image is None:
    raise FileNotFoundError("Could not load Cars9.png")

# Annotation crop for development, independent of plate detection.
plate = image[224:247, 164:272]
output_dir = Path("outputs/segmentation_check")
output_dir.mkdir(parents=True, exist_ok=True)

# Compare thresholding methods on the same plate without cleanup.
for method in ("otsu", "adaptive"):
    characters, boxes, binary = segment_characters(
        plate, method=method, cleanup=False
    )

    print(f"{method}: {len(characters)} character candidates")
    print("Sizes:", [char.shape for char in characters])

    boxed = plate.copy()
    for x, y, width, height in boxes:
        cv2.rectangle(
            boxed, (x, y),
            (x + width - 1, y + height - 1),
            (0, 255, 0), 1
        )

    cv2.imwrite(str(output_dir / f"{method}_binary.png"), binary)
    cv2.imwrite(str(output_dir / f"{method}_boxes.png"), boxed)

    for index, character in enumerate(characters):
        cv2.imwrite(
            str(output_dir / f"{method}_char_{index:02d}.png"),
            character
        )

print("Check images in outputs/segmentation_check")