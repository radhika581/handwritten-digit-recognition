"""
Handwritten Digit Recognition — Inference & Prediction
=======================================================
Run predictions on:
  1. A single image file
  2. A folder of images (batch mode)
  3. Live webcam stream (optional, requires OpenCV)

Usage:
  python predict.py --image path/to/digit.png
  python predict.py --folder path/to/images/
  python predict.py --webcam
"""

import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

import tensorflow as tf


# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH  = "saved_model/digit_cnn.keras"
IMG_SIZE    = 28
DIGIT_NAMES = [str(i) for i in range(10)]


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def load_model():
    if not os.path.exists(MODEL_PATH):
        sys.exit(f"[ERROR] Model not found at '{MODEL_PATH}'.\n"
                 f"        Run train_model.py first to train and save the model.")
    print(f"[INFO] Loading model from {MODEL_PATH}")
    return tf.keras.models.load_model(MODEL_PATH)


def preprocess_image(img_path: str) -> np.ndarray:
    """
    Load any image → grayscale → invert (if white bg) → resize 28×28 → normalize.
    Returns array of shape (1, 28, 28, 1).
    """
    img = Image.open(img_path).convert("L")          # grayscale
    img = ImageOps.autocontrast(img)                  # max contrast

    # If background is light (paper), invert so digit is white on black
    arr = np.array(img)
    if arr.mean() > 127:
        img = ImageOps.invert(img)

    img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    arr = np.array(img).astype("float32") / 255.0
    return arr.reshape(1, IMG_SIZE, IMG_SIZE, 1)


def predict_single(model, img_array: np.ndarray):
    """Return (predicted_class, confidence, all_probs)."""
    probs = model.predict(img_array, verbose=0)[0]
    pred  = int(np.argmax(probs))
    conf  = float(probs[pred])
    return pred, conf, probs


# ══════════════════════════════════════════════════════════════════════════════
# 1. SINGLE IMAGE
# ══════════════════════════════════════════════════════════════════════════════

def predict_image(model, img_path: str):
    """Predict a single image and show a detailed result plot."""
    print(f"\n[Predict] {img_path}")
    arr           = preprocess_image(img_path)
    pred, conf, probs = predict_single(model, arr)

    print(f"  Predicted digit : {pred}")
    print(f"  Confidence      : {conf*100:.2f}%")
    print(f"  All probs       : {np.round(probs*100,1)}")

    # ── Visualize ─────────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle("Digit Prediction Result", fontsize=14, fontweight="bold")

    ax1.imshow(arr.reshape(IMG_SIZE, IMG_SIZE), cmap="gray")
    ax1.set_title(f"Input (28×28 normalized)", fontweight="bold")
    ax1.axis("off")

    colors = ["#534AB7" if i==pred else "#D3D1C7" for i in range(10)]
    bars   = ax2.bar(range(10), probs*100, color=colors)
    ax2.set_title(f"Class Probabilities  →  Predicted: {pred}  ({conf*100:.1f}%)",
                  fontweight="bold")
    ax2.set_xlabel("Digit"); ax2.set_ylabel("Probability (%)")
    ax2.set_xticks(range(10)); ax2.set_ylim([0, 105])
    ax2.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, probs*100):
        if val > 1:
            ax2.text(bar.get_x()+bar.get_width()/2, val+1,
                     f"{val:.1f}%", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig("results/prediction_result.png", dpi=150, bbox_inches="tight")
    plt.show()

    return pred, conf


# ══════════════════════════════════════════════════════════════════════════════
# 2. BATCH FOLDER
# ══════════════════════════════════════════════════════════════════════════════

def predict_folder(model, folder: str):
    """Run batch prediction on all images in a folder."""
    exts   = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    files  = [f for f in os.listdir(folder)
              if os.path.splitext(f)[1].lower() in exts]

    if not files:
        print(f"[WARN] No image files found in {folder}")
        return

    print(f"\n[Batch] Found {len(files)} images in {folder}\n")
    results = []

    for fname in sorted(files):
        path          = os.path.join(folder, fname)
        arr           = preprocess_image(path)
        pred, conf, _ = predict_single(model, arr)
        results.append((fname, pred, conf))
        status = "✓" if conf >= 0.90 else "?"
        print(f"  {status}  {fname:<30}  →  {pred}  ({conf*100:.1f}%)")

    # ── Grid plot ─────────────────────────────────────────────────────────────
    n    = min(len(results), 25)
    cols = 5
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols*2.5, rows*2.8))
    axes = axes.flatten() if n > 1 else [axes]

    for k, (fname, pred, conf) in enumerate(results[:n]):
        path = os.path.join(folder, fname)
        arr  = preprocess_image(path)
        axes[k].imshow(arr.reshape(IMG_SIZE, IMG_SIZE), cmap="gray")
        axes[k].set_title(f"Pred: {pred}\n{conf*100:.0f}%",
                           fontsize=9, color="#534AB7", fontweight="bold")
        axes[k].axis("off")

    for k in range(n, len(axes)):
        axes[k].axis("off")

    fig.suptitle(f"Batch Predictions — {folder}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = "results/batch_predictions.png"
    os.makedirs("results", exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\n[Saved] {out}")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# 3. LIVE WEBCAM
# ══════════════════════════════════════════════════════════════════════════════

def predict_webcam(model):
    """
    Live digit recognition from webcam.
    Draw a digit on white paper and hold it up.
    Press Q to quit.
    """
    try:
        import cv2
    except ImportError:
        sys.exit("[ERROR] OpenCV not installed. Run: pip install opencv-python")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("[ERROR] Cannot open webcam.")

    print("[Webcam] Press Q to quit. Hold a digit up to the camera.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ── ROI: center square ─────────────────────────────────────────────
        h, w = frame.shape[:2]
        size  = min(h, w) // 2
        x1    = w//2 - size//2
        y1    = h//2 - size//2
        roi   = frame[y1:y1+size, x1:x1+size]

        # ── Preprocess ROI ─────────────────────────────────────────────────
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5,5), 0)
        _, thresh = cv2.threshold(gray, 0, 255,
                                  cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        resized = cv2.resize(thresh, (IMG_SIZE, IMG_SIZE))
        arr     = resized.astype("float32") / 255.0
        arr     = arr.reshape(1, IMG_SIZE, IMG_SIZE, 1)

        pred, conf, probs = predict_single(model, arr)

        # ── Draw UI on frame ───────────────────────────────────────────────
        cv2.rectangle(frame, (x1,y1), (x1+size,y1+size), (83,74,183), 2)
        label = f"Digit: {pred}  ({conf*100:.1f}%)"
        cv2.putText(frame, label, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (83,74,183), 2)

        # bar chart in corner
        for i, p in enumerate(probs):
            bar_h = int(p * 80)
            bx    = 10 + i*22
            cv2.rectangle(frame, (bx, h-10), (bx+18, h-10-bar_h),
                          (83,74,183) if i==pred else (180,180,180), -1)
            cv2.putText(frame, str(i), (bx+3, h-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255,255,255), 1)

        cv2.imshow("Digit Recognition — Press Q to quit", frame)
        cv2.imshow("Threshold Preview", thresh)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Handwritten Digit Recognition — Inference"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image",   type=str, help="Path to a single image file")
    group.add_argument("--folder",  type=str, help="Path to folder of images")
    group.add_argument("--webcam",  action="store_true", help="Live webcam mode")
    args = parser.parse_args()

    model = load_model()

    if args.image:
        predict_image(model, args.image)
    elif args.folder:
        predict_folder(model, args.folder)
    elif args.webcam:
        predict_webcam(model)


if __name__ == "__main__":
    main()
