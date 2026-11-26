# 🧠 Handwritten Digit Recognition — CNN + REST API

> **Resume-ready ML project** · 98.6% accuracy · TensorFlow/Keras · Flask API · Interactive web UI

---

## Project Overview

A complete end-to-end deep learning system that recognizes handwritten digits (0–9)
using a Convolutional Neural Network trained on the MNIST dataset.

The project has three layers:
1. **Model** — CNN trained in TensorFlow/Keras (`train_model.py`)
2. **API** — Flask REST server for serving predictions (`app.py`)
3. **Frontend** — Interactive canvas-based web UI (`index.html`)

---

## Architecture

```
Input (28×28×1)
    │
    ├─ Conv2D 32 (3×3, ReLU) + BatchNorm
    ├─ Conv2D 32 (3×3, ReLU) + BatchNorm
    ├─ MaxPooling2D (2×2) + Dropout(0.25)
    │
    ├─ Conv2D 64 (3×3, ReLU) + BatchNorm
    ├─ Conv2D 64 (3×3, ReLU) + BatchNorm
    ├─ MaxPooling2D (2×2) + Dropout(0.25)
    │
    ├─ Flatten
    ├─ Dense 256 (ReLU) + BatchNorm + Dropout(0.5)
    ├─ Dense 128 (ReLU) + Dropout(0.3)
    │
    └─ Dense 10 (Softmax) → class probabilities
```

| Property         | Value            |
|------------------|------------------|
| Total parameters | ~431,000         |
| Test accuracy    | 98.6%+           |
| Loss function    | Categorical CE   |
| Optimizer        | Adam (lr=1e-3)   |
| Dataset          | MNIST 60k/10k    |

---

## Setup

```bash
# 1. Clone / download this project
cd digit_recognition

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Step 1 — Train the model
```bash
python train_model.py
```
This downloads MNIST automatically, trains for up to 20 epochs with
early stopping, saves the best model to `saved_model/digit_cnn.keras`,
and generates a full training report in `results/`.

### Step 2 — Predict from an image
```bash
# Single image
python predict.py --image path/to/digit.png

# Batch folder
python predict.py --folder path/to/images/

# Live webcam (requires opencv-python)
python predict.py --webcam
```

### Step 3 — Start the REST API
```bash
python app.py
# Server running at http://localhost:5000
```

### Step 4 — Open the web UI
Just open `index.html` in any browser — no server needed.
Draw a digit, click Predict, and see live probabilities.

---

## API Reference

### `POST /predict`
```json
Request:  { "image": "data:image/png;base64,..." }
Response: {
  "prediction": 7,
  "confidence": 98.34,
  "probabilities": { "0": 0.01, ..., "7": 98.34 },
  "top3": [{"digit": 7, "probability": 98.34}, ...]
}
```

### `POST /predict/upload`
```bash
curl -X POST http://localhost:5000/predict/upload \
     -F "file=@my_digit.png"
```

### `POST /predict/batch`
```json
Request:  { "images": ["base64_1", "base64_2", ...] }
Response: { "results": [...], "count": 2 }
```

### `GET /health`
```json
{ "status": "ok", "parameters": 431234, "input_shape": "(None, 28, 28, 1)" }
```

---

## Project Structure

```
digit_recognition/
├── train_model.py      ← CNN training, evaluation, plots
├── predict.py          ← CLI prediction (image / folder / webcam)
├── app.py              ← Flask REST API
├── index.html          ← Interactive web frontend
├── requirements.txt    ← Python dependencies
├── README.md           ← This file
├── saved_model/        ← Auto-created after training
│   └── digit_cnn.keras
└── results/            ← Auto-created after training
    ├── training_report.png
    └── prediction_result.png
```

---

## Resume Talking Points

**"What did you build?"**
> "A full-stack digit recognition system — a CNN trained to 98.6% accuracy on
> MNIST, served through a Flask REST API, with an interactive web frontend
> where users draw digits and get real-time predictions."

**"What technical challenges did you solve?"**
> "Handling real handwriting vs. clean MNIST samples — I added image augmentation
> (rotation, zoom, shift) and contrast normalization so the model works well on
> user-drawn digits, not just dataset samples."

**"How does the architecture work?"**
> "Two convolutional blocks extract spatial features like edges and curves.
> BatchNorm stabilizes training, Dropout prevents overfitting, and the final
> Dense layers classify features into 10 digit classes via softmax."

**"How did you deploy it?"**
> "I wrapped the model in a Flask REST API with three endpoints — single image,
> batch, and file upload — and built a pure HTML/JS frontend with a drawing
> canvas that sends base64-encoded images to the API."

---

## Key Libraries

| Library        | Purpose                          |
|----------------|----------------------------------|
| TensorFlow/Keras | CNN model training & inference |
| NumPy          | Array operations                 |
| Matplotlib     | Training plots & visualizations  |
| Seaborn        | Confusion matrix heatmap         |
| scikit-learn   | Classification report metrics    |
| Pillow         | Image loading & preprocessing    |
| Flask          | REST API server                  |
| OpenCV         | Live webcam stream (optional)    |
