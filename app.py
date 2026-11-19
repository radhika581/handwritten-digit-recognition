"""
Handwritten Digit Recognition — Flask REST API
===============================================
Endpoints:
  POST /predict        — JSON { "image": "<base64>" }
  POST /predict/upload — multipart form image upload
  GET  /health         — model status check

Run:
  python app.py
  # API available at http://localhost:5000
"""

import io
import os
import base64
import logging
import numpy as np
from PIL import Image, ImageOps

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ─── App ──────────────────────────────────────────────────────────────────────
app   = Flask(__name__)
CORS(app)                         # allow cross-origin (for the frontend)

MODEL_PATH  = "saved_model/digit_cnn.keras"
IMG_SIZE    = 28
model       = None               # loaded lazily on first request


# ══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING
# ══════════════════════════════════════════════════════════════════════════════

def get_model():
    global model
    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at '{MODEL_PATH}'. "
                "Run train_model.py first."
            )
        try:
            import tensorflow as tf
        except Exception as exc:
            raise RuntimeError(
                "TensorFlow could not be loaded. Windows Application Control or "
                f"the environment is blocking it: {exc}"
            ) from exc
        log.info("Loading model from %s", MODEL_PATH)
        model = tf.keras.models.load_model(MODEL_PATH)
        log.info("Model loaded successfully.")
    return model


# ══════════════════════════════════════════════════════════════════════════════
# PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_pil(img):
    """
    Convert image to MNIST-style format:
    - grayscale
    - white digit on black background
    - crop to digit
    - resize to 28x28
    - normalize to [0,1]
    """

    img = img.convert("L")

    arr = np.array(img)

    # Invert if background is white
    if arr.mean() > 127:
        img = ImageOps.invert(img)

    arr = np.array(img)

    # Find digit bounding box
    coords = np.argwhere(arr > 30)

    if len(coords) > 0:
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0) + 1
        img = img.crop((x0, y0, x1, y1))

    # Resize to fit within 20x20 while preserving aspect ratio (scale UP or DOWN)
    w, h = img.size
    scale = min(20 / max(w, 1), 20 / max(h, 1))
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    img = img.resize((new_w, new_h), Image.LANCZOS)

    # Create 28x28 black canvas and center the digit
    canvas = Image.new("L", (28, 28), 0)

    x = (28 - img.width) // 2
    y = (28 - img.height) // 2

    canvas.paste(img, (x, y))

    arr = np.array(canvas).astype("float32") / 255.0

    return arr.reshape(1, 28, 28, 1)


def decode_base64_image(b64_str: str) -> Image.Image:
    """Decode base64 string (with or without data-URI header)."""
    if "," in b64_str:                           # strip data:image/png;base64,
        b64_str = b64_str.split(",", 1)[1]
    raw = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(raw))


def build_response(probs: np.ndarray) -> dict:
    """Build a clean JSON response from softmax probabilities."""
    pred = int(np.argmax(probs))
    conf = float(probs[pred])
    return {
        "prediction":  pred,
        "confidence":  round(conf * 100, 2),
        "probabilities": {
            str(i): round(float(p) * 100, 2)
            for i, p in enumerate(probs)
        },
        "top3": [
            {"digit": int(i), "probability": round(float(probs[i])*100, 2)}
            for i in np.argsort(probs)[::-1][:3]
        ]
    }


# ══════════════════════════════════════════════════════════════════════════════
# ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/", methods=["GET"])
def index():
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html"), "r", encoding="utf-8") as f:
            return f.read(), 200, {"Content-Type": "text/html"}
    except FileNotFoundError:
        return jsonify({
            "service": "Handwritten Digit Recognition API",
            "version": "1.0",
            "endpoints": {
                "GET /health": "Model status check",
                "POST /predict": "Predict from base64 image",
                "POST /predict/upload": "Predict from file upload",
                "POST /predict/batch": "Batch predict multiple images"
            }
        })


@app.route("/health", methods=["GET"])
def health():
    """Quick health check — also pre-loads the model."""
    try:
        m = get_model()
        params = m.count_params()
        return jsonify({
            "status":      "ok",
            "model":       MODEL_PATH,
            "parameters":  params,
            "input_shape": str(m.input_shape),
        })
    except FileNotFoundError as e:
        return jsonify({"status": "error", "message": str(e)}), 503


@app.route("/predict", methods=["POST"])
def predict_base64():
    """
    Predict from base64-encoded image.

    Request JSON:
    {
        "image": "data:image/png;base64,iVBORw0KGgoAAAAN..."
    }

    Response JSON:
    {
        "prediction": 7,
        "confidence": 98.34,
        "probabilities": {"0": 0.01, ..., "7": 98.34, ...},
        "top3": [{"digit": 7, "probability": 98.34}, ...]
    }
    """
    data = request.get_json(silent=True)
    if not data or "image" not in data:
        return jsonify({"error": "JSON body must contain 'image' key."}), 400

    try:
        img   = decode_base64_image(data["image"])
        arr   = preprocess_pil(img)
        m     = get_model()
        probs = m.predict(arr, verbose=0)[0]
        resp  = build_response(probs)
        log.info("Predicted: %d  (%.1f%%)", resp["prediction"], resp["confidence"])
        return jsonify(resp)

    except Exception as e:
        log.exception("Prediction failed")
        return jsonify({"error": str(e)}), 500


@app.route("/predict/upload", methods=["POST"])
def predict_upload():
    """
    Predict from multipart file upload.

    curl -X POST http://localhost:5000/predict/upload \
         -F "file=@digit.png"
    """
    if "file" not in request.files:
        return jsonify({"error": "No file field in request."}), 400

    f = request.files["file"]
    if f.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    try:
        img   = Image.open(f.stream)
        arr   = preprocess_pil(img)
        m     = get_model()
        probs = m.predict(arr, verbose=0)[0]
        resp  = build_response(probs)
        log.info("Upload predicted: %d  (%.1f%%)", resp["prediction"], resp["confidence"])
        return jsonify(resp)

    except Exception as e:
        log.exception("Upload prediction failed")
        return jsonify({"error": str(e)}), 500


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """
    Predict multiple base64 images in one call.

    Request JSON:
    {
        "images": ["base64_1", "base64_2", ...]
    }
    """
    data = request.get_json(silent=True)
    if not data or "images" not in data:
        return jsonify({"error": "JSON body must contain 'images' list."}), 400

    images = data["images"]
    if not isinstance(images, list) or len(images) == 0:
        return jsonify({"error": "'images' must be a non-empty list."}), 400
    if len(images) > 50:
        return jsonify({"error": "Max 50 images per batch."}), 400

    try:
        m       = get_model()
        batch   = []
        for b64 in images:
            img = decode_base64_image(b64)
            arr = preprocess_pil(img)
            batch.append(arr[0])

        batch_arr = np.stack(batch)
        all_probs = m.predict(batch_arr, verbose=0)
        results   = [build_response(p) for p in all_probs]
        return jsonify({"results": results, "count": len(results)})

    except Exception as e:
        log.exception("Batch prediction failed")
        return jsonify({"error": str(e)}), 500


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    log.info("Starting server on port %d", port)
    app.run(host="0.0.0.0", port=port, debug=True, use_reloader=False)
