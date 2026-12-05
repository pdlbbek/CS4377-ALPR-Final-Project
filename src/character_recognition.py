# Character recognition developed with ChatGPT assistance.
# NumPy implements template comparison and HOG features.
# scikit-learn supplies the k-nearest-neighbors classifier.

import numpy as np
import cv2
from sklearn.neighbors import KNeighborsClassifier


def prepare_image(character):
    """Check and scale a normalized character image."""
    if character is None or character.shape != (32, 20):
        raise ValueError("Expected a grayscale character of shape (32, 20)")

    return character.astype(np.float32) / 255.0


def hog_features(character):
    """Describe stroke directions using 4-by-4 cells and 9 bins."""
    image = prepare_image(character)

    # Compute horizontal and vertical brightness changes.
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)

    # Opposite directions describe the same stroke orientation.
    angle %= 180.0
    bin_position = angle * (9.0 / 180.0)
    lower_bin = np.floor(bin_position).astype(np.int32) % 9
    fraction = bin_position - np.floor(bin_position)

    cells = np.zeros((8, 5, 9), dtype=np.float32)

    for row in range(8):
        for col in range(5):
            region = np.s_[row * 4:(row + 1) * 4,
                           col * 4:(col + 1) * 4]

            bins = lower_bin[region].ravel()
            weights = magnitude[region].ravel()
            fractions = fraction[region].ravel()

            # Share each vote between neighboring orientation bins.
            cells[row, col] = (
                np.bincount(
                    bins,
                    weights=weights * (1.0 - fractions),
                    minlength=9
                )
                + np.bincount(
                    (bins + 1) % 9,
                    weights=weights * fractions,
                    minlength=9
                )
            )

    # Normalize overlapping 2-by-2-cell blocks.
    blocks = []
    for row in range(7):
        for col in range(4):
            block = cells[row:row + 2, col:col + 2].ravel()
            block = block / np.sqrt(np.sum(block ** 2) + 1e-6)
            block = np.minimum(block, 0.2)
            block = block / np.sqrt(np.sum(block ** 2) + 1e-6)
            blocks.append(block)

    return np.concatenate(blocks)


def template_features(character):
    """Create a centered, unit-length pixel vector."""
    vector = prepare_image(character).ravel()
    vector = vector - vector.mean()
    norm = np.linalg.norm(vector)

    if norm < 1e-8:
        raise ValueError("Character image has no usable contrast")

    return vector / norm


class CharacterRecognizer:
    """Compare template matching with HOG + kNN."""

    def __init__(self, neighbors=3):
        if not isinstance(neighbors, int) or neighbors < 1:
            raise ValueError("neighbors must be a positive integer")

        self.neighbors = neighbors
        self.labels = None
        self.templates = None
        self.knn = None

    def fit(self, characters, labels):
        """Learn from manually labeled character crops."""
        characters = list(characters)
        labels = list(labels)

        if not characters or len(characters) != len(labels):
            raise ValueError("Provide one label per character crop")

        if any(
            not isinstance(label, str)
            or len(label) != 1
            or label not in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            for label in labels
        ):
            raise ValueError("Labels must be single uppercase letters or digits")

        self.labels = np.asarray(labels)
        self.templates = np.stack([
            template_features(character) for character in characters
        ])

        features = np.stack([
            hog_features(character) for character in characters
        ])

        self.knn = KNeighborsClassifier(
            n_neighbors=min(self.neighbors, len(characters)),
            weights="distance",
            metric="euclidean"
        )
        self.knn.fit(features, self.labels)
        return self

    def predict(self, characters, method="knn"):
        """Return one predicted label per crop, in input order."""
        if self.knn is None:
            raise RuntimeError("Train the recognizer before prediction")

        if method not in ("template", "knn"):
            raise ValueError("method must be 'template' or 'knn'")

        characters = list(characters)
        if not characters:
            return []

        if method == "template":
            queries = np.stack([
                template_features(character) for character in characters
            ])

            # Highest normalized correlation wins.
            scores = queries @ self.templates.T
            best_matches = np.argmax(scores, axis=1)
            return self.labels[best_matches].tolist()

        features = np.stack([
            hog_features(character) for character in characters
        ])
        return self.knn.predict(features).tolist()

    def recognize_plate(self, characters, method="knn"):
        """Join predictions into a plate string."""
        return "".join(self.predict(characters, method=method))