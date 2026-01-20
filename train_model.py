# Basic imports for training with PyTorch
import os
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from tqdm import tqdm


# basic config
# Paths to dataset folders
DATA_DIR = "data"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")

# Where the trained model will be saved
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")

# Training hyperparameters
IMG_SIZE = 224          # standard size for ResNet
BATCH_SIZE = 32
EPOCHS = 5
LR = 1e-3               # learning rate for classifier head

# Use GPU if available
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    # Create models folder if it does not exist
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Image augmentations for training
    # Light augmentations are enough for transfer learning
    train_tfms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])

    # Validation transforms (NO augmentation)
    val_tfms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])

    # Load datasets from folders
    train_ds = datasets.ImageFolder(TRAIN_DIR, transform=train_tfms)
    val_ds = datasets.ImageFolder(VAL_DIR, transform=val_tfms)

    # Train and validation must have identical class folders
    if val_ds.classes != train_ds.classes:
        raise ValueError(
            "Train/Val class folders do not match. "
            "Make sure both contain the same classes."
        )

    class_names = train_ds.classes
    num_classes = len(class_names)

    # Info logs
    print(f"Classes: {num_classes}")
    if "not_a_dog" not in class_names:
        print("NOTE: 'not_a_dog' class not found.")

    # Data loaders
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2
    )

    # Load pretrained ResNet50
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    # Replace the classifier for our number of classes
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(DEVICE)

    # Freeze backbone, train only the classifier head
    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True

    # Standard classification loss
    criterion = nn.CrossEntropyLoss()

    # Optimizer only for classifier head
    optimizer = optim.Adam(model.fc.parameters(), lr=LR)

    best_acc = 0.0

    # Training loop
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for images, labels in tqdm(train_loader):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # Validation
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)
                preds = outputs.argmax(1)

                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / max(total, 1)
        avg_loss = total_loss / max(len(train_loader), 1)

        print(f"Epoch {epoch+1}: loss={avg_loss:.4f} | val_acc={val_acc:.4f}")

        # Save best checkpoint
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "img_size": IMG_SIZE,
            }, MODEL_PATH)
            print(f"Saved new best model: {MODEL_PATH}")

    print("Training finished.")
