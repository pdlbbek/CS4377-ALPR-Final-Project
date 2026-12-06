# Public-data preparation developed with ChatGPT assistance.
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from src.character_segmentation import segment_characters

dataset = Path(r"C:\Users\ayush\Downloads\archive")
output = Path("data/kaggle/character_review")
output.mkdir(parents=True, exist_ok=True)

prepared = 0

# Read plate locations from the public XML annotations.
for annotation in sorted((dataset / "annotations").glob("*.xml")):
    root = ET.parse(annotation).getroot()
    filename = root.findtext("filename")
    if not filename:
        continue

    image = cv2.imread(str(dataset / "images" / filename))
    if image is None:
        continue

    for plate_index, obj in enumerate(root.findall("object")):
        box = obj.find("bndbox")
        if box is None:
            continue

        xmin, ymin, xmax, ymax = [
            int(float(box.findtext(name)))
            for name in ("xmin", "ymin", "xmax", "ymax")
        ]

        # Clip annotation coordinates to the image boundaries.
        image_height, image_width = image.shape[:2]
        xmin, xmax = max(0, xmin), min(image_width, xmax)
        ymin, ymax = max(0, ymin), min(image_height, ymax)
        plate = image[ymin:ymax, xmin:xmax]
        if plate.size == 0:
            continue

        characters, _, _ = segment_characters(plate, method="otsu")
        if not 4 <= len(characters) <= 12:
            continue

        name = f"{Path(filename).stem}_{plate_index}"
        folder = output / name
        folder.mkdir(exist_ok=True)

        # Save crops for manual inspection and later labeling.
        for index, character in enumerate(characters):
            cv2.imwrite(
                str(folder / f"char_{index:02d}.png"), character
            )

        # Put the original plate above a numbered character strip.
        sheet_width = max(400, len(characters) * 48)
        sheet = np.zeros((180, sheet_width, 3), dtype=np.uint8)

        scale = min(sheet_width / plate.shape[1], 75 / plate.shape[0])
        preview = cv2.resize(
            plate,
            (max(1, round(plate.shape[1] * scale)),
             max(1, round(plate.shape[0] * scale)))
        )
        sheet[:preview.shape[0], :preview.shape[1]] = preview

        for index, character in enumerate(characters):
            x = index * 48
            enlarged = cv2.resize(
                character, (40, 64), interpolation=cv2.INTER_NEAREST
            )
            sheet[90:154, x:x + 40] = cv2.cvtColor(
                enlarged, cv2.COLOR_GRAY2BGR
            )
            cv2.putText(
                sheet, str(index), (x + 10, 174),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1
            )

        cv2.imwrite(str(folder / "review.png"), sheet)
        print(f"Prepared {name}: {len(characters)} candidates")
        prepared += 1

        if prepared >= 60:
            break

    if prepared >= 60:
        break

print(f"Prepared {prepared} review sheets in {output}")