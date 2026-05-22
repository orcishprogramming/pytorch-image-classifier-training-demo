import argparse
from pathlib import Path

from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms


MODEL_PATH = Path("model.pth")
IMAGE_SIZE = 224


def get_device():
    """Use the GPU when CUDA is available, otherwise fall back to the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_validation_transform(image_size):
    """Use the same preprocessing as validation in train.py."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def build_model(num_classes):
    """Create the same ResNet18 shape used during training."""
    model = models.resnet18(weights=None)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)
    return model


def load_checkpoint(device):
    """Load the saved model checkpoint and class names."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError("model.pth was not found. Train the model first.")

    checkpoint = torch.load(MODEL_PATH, map_location=device)
    class_names = checkpoint["class_names"]
    image_size = checkpoint.get("image_size", IMAGE_SIZE)

    model = build_model(num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, class_names, image_size


def predict(image_path):
    """Predict the class name and confidence for one image."""
    device = get_device()
    model, class_names, image_size = load_checkpoint(device)
    transform = build_validation_transform(image_size)

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_index = torch.max(probabilities, 1)

    predicted_class = class_names[predicted_index.item()]
    confidence_percent = confidence.item() * 100
    return predicted_class, confidence_percent


def main():
    parser = argparse.ArgumentParser(description="Predict cats or dogs for one image.")
    parser.add_argument("image_path", help="Path to the image to classify")
    args = parser.parse_args()

    image_path = Path(args.image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    predicted_class, confidence_percent = predict(image_path)
    print(f"Prediction: {predicted_class}")
    print(f"Confidence: {confidence_percent:.2f}%")


if __name__ == "__main__":
    main()
