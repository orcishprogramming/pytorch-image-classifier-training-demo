from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm


# Simple settings that beginners can change easily.
DATA_DIR = Path("dataset")
MODEL_PATH = Path("model.pth")
BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 0.001
IMAGE_SIZE = 224


def get_device():
    """Use the GPU when CUDA is available, otherwise fall back to the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_transforms():
    """Create the image preprocessing steps for training and validation."""
    train_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    return train_transform, val_transform


def build_model(num_classes):
    """Load ResNet18 and replace the final layer for cats-vs-dogs classes."""
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)

    # Freeze the feature extractor so training is fast on a small dataset.
    for parameter in model.parameters():
        parameter.requires_grad = False

    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)
    return model


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """Train the model for one pass over the training dataset."""
    model.train()
    running_loss = 0.0

    for images, labels in tqdm(dataloader, desc="Training", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    return running_loss / len(dataloader.dataset)


def validate(model, dataloader, device):
    """Check how often the model predicts the correct validation label."""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Validating", leave=False):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predictions = torch.max(outputs, 1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total


def save_plot(values, title, ylabel, output_path):
    """Save a simple line chart for training progress."""
    epochs = range(1, len(values) + 1)

    plt.figure(figsize=(7, 4))
    plt.plot(epochs, values, marker="o")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.xticks(epochs)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main():
    train_dir = DATA_DIR / "train"
    val_dir = DATA_DIR / "val"

    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            "Dataset folders were not found. Expected dataset/train and dataset/val."
        )

    device = get_device()
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Using device: {device} ({device_name})")

    train_transform, val_transform = build_transforms()
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    class_names = train_dataset.classes
    if class_names != val_dataset.classes:
        raise ValueError("Training and validation folders must use the same class names.")
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError("Training and validation folders must both contain images.")

    print(f"Class names: {class_names}")
    print(f"Training images: {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")

    model = build_model(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)

    training_losses = []
    validation_accuracies = []

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_accuracy = validate(model, val_loader, device)

        training_losses.append(train_loss)
        validation_accuracies.append(val_accuracy)

        print(f"Loss: {train_loss:.4f}")
        print(f"Validation accuracy: {val_accuracy * 100:.2f}%")

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "image_size": IMAGE_SIZE,
    }
    torch.save(checkpoint, MODEL_PATH)
    print(f"\nSaved checkpoint to {MODEL_PATH}")

    save_plot(training_losses, "Training Loss", "Loss", "training_loss.png")
    save_plot(
        [accuracy * 100 for accuracy in validation_accuracies],
        "Validation Accuracy",
        "Accuracy (%)",
        "validation_accuracy.png",
    )
    print("Saved training_loss.png")
    print("Saved validation_accuracy.png")


if __name__ == "__main__":
    main()
