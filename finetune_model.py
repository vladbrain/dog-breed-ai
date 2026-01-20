import os
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from tqdm import tqdm


# dataset paths (expects ImageFolder structure)
DATA_DIR = "data"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")

# checkpoints (stage 1 -> stage 2) 
BASE_CKPT_PATH = os.path.join("models", "best_model.pth")
OUT_CKPT_PATH = os.path.join("models", "best_model_finetuned.pth")

# --- fine-tune settings ---
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 2

FT_EPOCHS = 5
FT_LR = 1e-4  # tiny LR matters a lot here (we're nudging weights, not relearning everything)

# device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_transforms(img_size: int):
    # light augmentation is usually enough for fine-tuning
    # keep validation "clean" (no augmentation)
    train_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    val_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    return train_tfms, val_tfms


def evaluate(model, val_loader):
    # quick accuracy check on val set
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

    return correct / max(total, 1)


def main():
    # this script assumes you already trained the baseline model
    if not os.path.exists(BASE_CKPT_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found: {BASE_CKPT_PATH}\n"
            "First run train_model.py to create models/best_model.pth"
        )

    # make sure output folder exists
    os.makedirs("models", exist_ok=True)

    # load baseline checkpoint
    ckpt = torch.load(BASE_CKPT_PATH, map_location=DEVICE)
    class_names = ckpt["class_names"]
    img_size = int(ckpt.get("img_size", IMG_SIZE))
    num_classes = len(class_names)

    # small run summary (helps when running in Colab / logs)
    print(f"Loaded checkpoint: {BASE_CKPT_PATH}")
    print(f"Classes: {num_classes} | has not_a_dog: {'not_a_dog' in class_names}")
    print(f"Device: {DEVICE}")

    # data
    train_tfms, val_tfms = build_transforms(img_size)

    train_ds = datasets.ImageFolder(TRAIN_DIR, transform=train_tfms)
    val_ds = datasets.ImageFolder(VAL_DIR, transform=val_tfms)

    # super important: the class order MUST match the checkpoint
    # otherwise labels shift and predictions become garbage
    if train_ds.classes != class_names or val_ds.classes != class_names:
        raise ValueError(
            "Class folders do not match checkpoint class order.\n"
            "Make sure data/train and data/val have the same folders as the model checkpoint.\n"
            "Tip: if you rebuilt the dataset, class order might change."
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda")
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda")
    )

    # build model + load weights
    # weights=None because we load everything from the checkpoint
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE)

    # freeze everything first
    # we only want to update the last ResNet block + classifier head
    for p in model.parameters():
        p.requires_grad = False

    # unfreeze last block + head (the whole point of fine-tuning)
    for p in model.layer4.parameters():
        p.requires_grad = True
    for p in model.fc.parameters():
        p.requires_grad = True

    # standard classification setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=FT_LR
    )

    # baseline accuracy before fine-tuning (nice to compare later)
    base_acc = evaluate(model, val_loader)
    print(f"Val acc BEFORE fine-tuning: {base_acc:.4f}")
    print(f"Fine-tuning for {FT_EPOCHS} epochs, lr={FT_LR}")

    best_acc = base_acc

    # fine-tune loop
    for epoch in range(FT_EPOCHS):
        model.train()
        total_loss = 0.0

        for images, labels in tqdm(train_loader, desc=f"FT Epoch {epoch+1}/{FT_EPOCHS}"):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # val check after each epoch
        val_acc = evaluate(model, val_loader)
        avg_loss = total_loss / max(len(train_loader), 1)
        print(f"FT Epoch {epoch+1}: loss={avg_loss:.4f} | val_acc={val_acc:.4f}")

        # save only when we actually improve
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "img_size": img_size,
                "base_checkpoint": BASE_CKPT_PATH,
                "best_val_acc": best_acc,
            }, OUT_CKPT_PATH)
            print(f"✅ Saved new best finetuned model: {OUT_CKPT_PATH} (acc={best_acc:.4f})")

    # final summary
    print("\nDone fine-tuning.")
    print(f"Base val_acc: {base_acc:.4f}")
    print(f"Best finetuned val_acc: {best_acc:.4f}")
    if os.path.exists(OUT_CKPT_PATH):
        print(f"Finetuned checkpoint: {OUT_CKPT_PATH}")
    else:
        print("No improvement during fine-tuning, finetuned checkpoint was not saved.")


if __name__ == "__main__":
    main()
