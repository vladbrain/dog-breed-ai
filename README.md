# 🐶 DogBreed AI

DogBreed AI is a computer vision project that recognizes **120 dog breeds** from images and can also detect when an image **does not contain a dog** (`not_a_dog`).

The goal of this project was not just to train a model, but to build a **small end-to-end ML product**: from dataset preparation and training to a simple interactive UI.

---

## ✨ Key features

* **121 classes**: 120 dog breeds + `not_a_dog`
* Transfer learning with **ResNet50 (ImageNet pretrained)**
* Two-stage training:
  * baseline training (classifier head)
  * fine-tuning (last ResNet block)
* Confidence-based rejection for non-dog images
* Simple **Streamlit** web interface for testing

---

## 📂 Project structure

```text
dog-breed-ai/
├── app/
│   ├── app_streamlit.py        # Streamlit UI
│   ├── model.py                # Model loading and inference logic
│
├── data/                       # Dataset (ignored by git)
│   ├── train/
│   └── val/
│
├── models/                     # Trained checkpoints (ignored by git)
│   ├── best_model_acc_0.969.pth
│   └── best_model_finetuned_acc_0.9936.pth
│
├── utils/                      # Dataset helper scripts
│   ├── split_dataset.py
│   └── check_images.py
│
├── train_model.py              # Stage 1: transfer learning
├── finetune_model.py           # Stage 2: fine-tuning
├── requirements.txt
├── README.md
```

---

## 🚀 Run the app locally

### 1) Create and activate a virtual environment

**Windows**

```bat
python -m venv .venv
.\.venv\Scripts\activate.bat
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

---

### 2) Install dependencies

```bash
python -m pip install -r requirements.txt
```

---

### 3) Model weights

Trained model weights are available via **GitHub Releases**:

[https://github.com/vladbrain/dog-breed-ai/releases](https://github.com/vladbrain/dog-breed-ai/releases)

Download the weights and place them into:

```text
models/
```

Recommended checkpoint:

* `best_model_finetuned_acc_0.9936.pth`

---

### 4) Run Streamlit

```bash
python -m streamlit run app/app_streamlit.py
```

---

## 🧠 Training pipeline

### Dataset format

```text
data/
├── train/
│   ├── affenpinscher/
│   ├── ...
│   └── not_a_dog/
└── val/
    ├── affenpinscher/
    ├── ...
    └── not_a_dog/
```

---

### Stage 1 — Baseline training

```bash
python train_model.py
```

* Loads ImageNet-pretrained ResNet50
* Freezes backbone
* Trains only the classifier head
* Saves the best checkpoint based on validation accuracy

Output:

```text
models/best_model_acc_0.969.pth
```

---

### Stage 2 — Fine-tuning

```bash
python finetune_model.py
```

* Loads the baseline checkpoint
* Unfreezes the last ResNet block (`layer4`) and classifier head
* Uses a small learning rate to avoid overfitting
* Saves the model only if validation accuracy improves

Output:

```text
models/best_model_finetuned_acc_0.9936.pth
```

---

## 📊 Results (example run)

* Baseline validation accuracy: **~96.9%**
* Fine-tuned validation accuracy: **~99.36%**
* `not_a_dog` validation accuracy: **~99.5%**

Results depend on dataset quality and image conditions.

---

## 🧩 What this project demonstrates

* How to structure a real-world computer vision project
* How to apply transfer learning effectively
* Why class order consistency matters in ImageFolder datasets
* How to introduce a rejection class (`not_a_dog`) instead of forcing a prediction
* How to separate:

  * training logic
  * fine-tuning logic
  * inference and UI
* How to turn a trained model into a usable application

---

## 🚧 Future improvements

* Real Top-K probabilities in the UI
* Grad-CAM visual explanations
* LLM-based breed descriptions
* Batch image inference
* Cloud deployment (Streamlit Cloud / HuggingFace Spaces)

---

## ⚠️ Notes

* Model confidence depends heavily on image quality
* Similar-looking breeds can still be confused
* This project is intended for learning and demonstration purposes

---

## 👤 Author  

**Vladimir Amzaiants**  
GitHub: **@vladbrain**  
On a mission to become a **ML / AI engineer pro** 💪


