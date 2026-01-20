import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# Resolve project root so the model can be loaded from anywhere
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Default model path (can be overridden from Streamlit)
MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "best_model_finetuned_acc_0.9936.pth"
)

# Use GPU if available
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Cached objects (loaded once per session)
_model = None
_class_names = None
_transform = None


def load_model(model_path: str = MODEL_PATH):
    # Load model weights and preprocessing only once
    global _model, _class_names, _transform

    ckpt = torch.load(model_path, map_location=DEVICE)

    # Class names must match training order
    _class_names = ckpt["class_names"]
    img_size = int(ckpt.get("img_size", 224))

    # Same normalization as during training
    _transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])

    # Build the model architecture and load weights
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(_class_names))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    _model = model
    return _model, _class_names


def predict(image: Image.Image):
    # Lazy load (useful if predict() is called directly)
    if _model is None or _class_names is None or _transform is None:
        load_model()

    # Ensure RGB input
    img = image.convert("RGB")
    x = _transform(img).unsqueeze(0).to(DEVICE)

    # Forward pass only (no gradients)
    with torch.no_grad():
        logits = _model(x)
        probs = torch.softmax(logits, dim=1)[0]

        idx = int(probs.argmax().item())
        conf = float(probs[idx].item())
        label = _class_names[idx]

    return label, conf
