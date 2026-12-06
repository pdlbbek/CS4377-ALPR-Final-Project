# Training script developed with ChatGPT assistance.
# Loads reviewed character crops and their manual CSV labels.

import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from src.character_recognition import CharacterRecognizer


PROJECT = Path(__file__).resolve().parent


def load_training_data(labels_path, review_dir):
    characters = []
    labels = []
    sources = []
    indices = []
    seen = set()

    with labels_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames != ["source", "index", "label"]:
            raise ValueError("CSV header must be source,index,label")

        for line_number, row in enumerate(reader, start=2):
            source = row["source"].strip()
            index = int(row["index"])
            label = row["label"].strip()

            if (
                not source
                or "/" in source
                or "\\" in source
                or source in (".", "..")
                or index < 0
            ):
                raise ValueError(f"Invalid source or index at line {line_number}")

            if len(label) != 1 or label not in (
                "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            ):
                raise ValueError(f"Invalid label at line {line_number}")

            key = (source, index)
            if key in seen:
                raise ValueError(f"Duplicate crop at line {line_number}: {key}")
            seen.add(key)

            path = review_dir / source / f"char_{index:02d}.png"
            character = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

            if character is None:
                raise FileNotFoundError(f"Could not read {path}")

            if character.shape != (32, 20):
                raise ValueError(f"Unexpected character size: {path}")

            if not np.isin(character, [0, 255]).all():
                raise ValueError(f"Expected a binary character: {path}")

            if character.min() == character.max():
                raise ValueError(f"Character has no contrast: {path}")

            characters.append(character)
            labels.append(label)
            sources.append(source)
            indices.append(index)

    if not characters:
        raise ValueError("No labeled character crops found")

    return (
        np.stack(characters),
        np.asarray(labels),
        np.asarray(sources),
        np.asarray(indices, dtype=np.int32),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--labels", type=Path,
        default=PROJECT / "character_labels.csv"
    )
    parser.add_argument(
        "--review-dir", type=Path,
        default=PROJECT / "data/kaggle/character_review"
    )
    parser.add_argument(
        "--output", type=Path,
        default=PROJECT / "models/character_training.npz"
    )
    parser.add_argument("--neighbors", type=int, default=3)
    args = parser.parse_args()

    characters, labels, sources, indices = load_training_data(
        args.labels, args.review_dir
    )

    # Fit both methods to confirm that the training data is usable.
    recognizer = CharacterRecognizer(neighbors=args.neighbors)
    recognizer.fit(characters, labels)

    # Save the reviewed samples and settings.
    # Loading these samples and calling fit() reconstructs the recognizer.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        characters=characters,
        labels=labels,
        sources=sources,
        indices=indices,
        neighbors=np.asarray(args.neighbors, dtype=np.int32),
    )

    counts = Counter(labels.tolist())
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    missing = [label for label in alphabet if label not in counts]
    singletons = sorted(label for label, count in counts.items() if count == 1)

    print(f"Loaded {len(characters)} labeled crops")
    print(f"Source plates: {len(set(sources.tolist()))}")
    print(f"Character classes: {len(counts)}")
    print("Samples per class:")
    print(" ".join(f"{label}:{counts[label]}" for label in sorted(counts)))
    print("Missing classes:", ", ".join(missing) or "None")
    print("Classes with only one sample:", ", ".join(singletons) or "None")
    print("Template matching and HOG + kNN fitted successfully")
    print(f"Saved training samples: {args.output}")
    print("Test accuracy has not been measured.")


if __name__ == "__main__":
    main()