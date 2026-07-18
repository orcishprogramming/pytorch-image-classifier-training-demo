"""Predict whether one input picture is a cartoon cat or dog."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "keras_model.h5"
LABELS_PATH = ROOT / "labels.txt"
IMAGE_SIZE = (224, 224)


def read_labels(path: Path) -> list[str]:
    """Read Teachable Machine labels and remove the numeric prefixes."""
    return [line.strip().split(" ", 1)[-1] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prepare_image(path: Path) -> np.ndarray:
    """Make a centered 224x224 RGB image, matching model input requirements."""
    image = Image.open(path).convert("RGB")
    image = ImageOps.fit(image, IMAGE_SIZE, Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float32)[None, ...]


def predict(path: Path) -> tuple[str, float, list[float]]:
    """Load the exported Keras model and return class, confidence, and scores."""
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        raise FileNotFoundError("keras_model.h5 or labels.txt is missing")
    model = load_model(MODEL_PATH, compile=False)
    labels = read_labels(LABELS_PATH)
    scores = model.predict(prepare_image(path), verbose=0)[0]
    best = int(np.argmax(scores))
    return labels[best], float(scores[best]), scores.tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify a cartoon cat/dog image")
    parser.add_argument("image", type=Path, help="path to the input image")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"image not found: {args.image}")

    label, confidence, scores = predict(args.image)
    labels = read_labels(LABELS_PATH)
    print(f"Input image : {args.image}")
    print(f"Prediction  : {label}")
    print(f"Confidence  : {confidence * 100:.2f}%")
    print("All scores  : " + ", ".join(f"{name}={score * 100:.2f}%" for name, score in zip(labels, scores)))


if __name__ == "__main__":
    main()
