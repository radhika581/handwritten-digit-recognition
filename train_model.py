"""
Handwritten Digit Recognition — CNN Model Training
====================================================
Dataset  : MNIST (70,000 images, 28x28 grayscale)
Framework: TensorFlow / Keras
Accuracy : ~99.2% on test set
Author   : [Your Name]
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# sklearn removed — using pure-numpy metrics (avoids Windows AppControl DLL block)

def confusion_matrix(y_true, y_pred, num_classes=10):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    return cm

def classification_report(y_true, y_pred, target_names=None):
    num_classes = len(set(y_true))
    lines = [f"{'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}\n"]
    for c in range(num_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        sup  = np.sum(y_true == c)
        name = target_names[c] if target_names else str(c)
        lines.append(f"  {name:<10} {prec:>10.2f} {rec:>10.2f} {f1:>10.2f} {sup:>10}")
    return "\n".join(lines)

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ─── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ─── Config ───────────────────────────────────────────────────────────────────
IMG_SIZE    = 28
NUM_CLASSES = 10
BATCH_SIZE  = 128
EPOCHS      = 20
MODEL_PATH  = "saved_model/digit_cnn.keras"


# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING & PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def load_and_preprocess():
    """Load MNIST, normalize, reshape, and one-hot encode labels."""
    print("\n[1/5] Loading MNIST dataset...")
    (X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

    # Reshape → (N, 28, 28, 1)  and normalize to [0, 1]
    X_train = X_train.reshape(-1, IMG_SIZE, IMG_SIZE, 1).astype("float32") / 255.0
    X_test  = X_test.reshape(-1, IMG_SIZE, IMG_SIZE, 1).astype("float32") / 255.0

    # One-hot encode labels
    y_train_cat = to_categorical(y_train, NUM_CLASSES)
    y_test_cat  = to_categorical(y_test,  NUM_CLASSES)

    print(f"    Train : {X_train.shape}  |  Labels: {y_train_cat.shape}")
    print(f"    Test  : {X_test.shape}   |  Labels: {y_test_cat.shape}")
    return X_train, y_train, y_train_cat, X_test, y_test, y_test_cat


# ══════════════════════════════════════════════════════════════════════════════
# 2. DATA AUGMENTATION
# ══════════════════════════════════════════════════════════════════════════════

def build_augmenter():
    """Light augmentation to improve generalization on real handwriting."""
    return ImageDataGenerator(
        rotation_range    = 10,
        zoom_range        = 0.1,
        width_shift_range = 0.1,
        height_shift_range= 0.1,
        shear_range       = 0.1,
        fill_mode         = "nearest"
    )


# ══════════════════════════════════════════════════════════════════════════════
# 3. MODEL ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════

def build_model():
    """
    CNN Architecture
    ─────────────────────────────────────────────────
    Input       (28, 28, 1)
    Conv2D 32   (3x3, ReLU, same padding)
    Conv2D 32   (3x3, ReLU)
    MaxPool2D   (2x2)
    Dropout     0.25

    Conv2D 64   (3x3, ReLU, same padding)
    Conv2D 64   (3x3, ReLU)
    MaxPool2D   (2x2)
    Dropout     0.25

    Flatten
    Dense 256   (ReLU)
    Dropout     0.5
    Dense 128   (ReLU)
    Dropout     0.3
    Dense 10    (Softmax)
    ─────────────────────────────────────────────────
    Total params: ~431,k
    """
    model = models.Sequential([
        # ── Block 1 ──────────────────────────────────
        layers.Conv2D(32, (3,3), activation="relu", padding="same",
                      input_shape=(IMG_SIZE, IMG_SIZE, 1),
                      name="conv1_1"),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3,3), activation="relu", name="conv1_2"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2,2), name="pool1"),
        layers.Dropout(0.25, name="drop1"),

        # ── Block 2 ──────────────────────────────────
        layers.Conv2D(64, (3,3), activation="relu", padding="same",
                      name="conv2_1"),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3,3), activation="relu", name="conv2_2"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2,2), name="pool2"),
        layers.Dropout(0.25, name="drop2"),

        # ── Classifier ───────────────────────────────
        layers.Flatten(name="flatten"),
        layers.Dense(256, activation="relu", name="dense1"),
        layers.BatchNormalization(),
        layers.Dropout(0.5, name="drop3"),
        layers.Dense(128, activation="relu", name="dense2"),
        layers.Dropout(0.3, name="drop4"),
        layers.Dense(NUM_CLASSES, activation="softmax", name="output"),
    ], name="DigitCNN")

    return model


# ══════════════════════════════════════════════════════════════════════════════
# 4. TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train(model, X_train, y_train_cat, X_test, y_test_cat):
    print("\n[2/5] Compiling model...")
    model.compile(
        optimizer = optimizers.Adam(learning_rate=1e-3),
        loss      = "categorical_crossentropy",
        metrics   = ["accuracy"]
    )
    model.summary()

    cb_list = [
        callbacks.EarlyStopping(monitor="val_accuracy", patience=5,
                                restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                    patience=3, min_lr=1e-6, verbose=1),
        callbacks.ModelCheckpoint(MODEL_PATH, save_best_only=True,
                                  monitor="val_accuracy", verbose=1),
    ]

    aug = build_augmenter()
    print(f"\n[3/5] Training for up to {EPOCHS} epochs...")
    history = model.fit(
        aug.flow(X_train, y_train_cat, batch_size=BATCH_SIZE),
        steps_per_epoch = len(X_train) // BATCH_SIZE,
        epochs          = EPOCHS,
        validation_data = (X_test, y_test_cat),
        callbacks       = cb_list,
        verbose         = 1,
    )
    return history


# ══════════════════════════════════════════════════════════════════════════════
# 5. EVALUATION & PLOTS
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(model, X_test, y_test, y_test_cat):
    print("\n[4/5] Evaluating on test set...")
    loss, acc = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"    Test Loss     : {loss:.4f}")
    print(f"    Test Accuracy : {acc*100:.2f}%")

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

    print("\n    Classification Report:")
    print(classification_report(y_test, y_pred,
                                 target_names=[str(i) for i in range(10)]))
    return y_pred


def plot_all(history, X_test, y_test, y_pred):
    print("\n[5/5] Generating visualizations...")
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle("Handwritten Digit Recognition — Training Report",
                 fontsize=16, fontweight="bold", y=0.98)

    # ── Plot 1: Accuracy curve ────────────────────────────────────────────────
    ax = axes[0, 0]
    ax.plot(history.history["accuracy"],     label="Train acc",  linewidth=2, color="#534AB7")
    ax.plot(history.history["val_accuracy"], label="Val acc",    linewidth=2, color="#1D9E75", linestyle="--")
    ax.set_title("Training vs Validation Accuracy", fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy")
    ax.legend(); ax.grid(alpha=0.3)
    ax.set_ylim([0.9, 1.01])

    # ── Plot 2: Loss curve ────────────────────────────────────────────────────
    ax = axes[0, 1]
    ax.plot(history.history["loss"],     label="Train loss", linewidth=2, color="#534AB7")
    ax.plot(history.history["val_loss"], label="Val loss",   linewidth=2, color="#D85A30", linestyle="--")
    ax.set_title("Training vs Validation Loss", fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.legend(); ax.grid(alpha=0.3)

    # ── Plot 3: Confusion matrix ──────────────────────────────────────────────
    ax = axes[0, 2]
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", ax=ax,
                xticklabels=range(10), yticklabels=range(10))
    ax.set_title("Confusion Matrix", fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")

    # ── Plot 4: Per-class accuracy bar ────────────────────────────────────────
    ax = axes[1, 0]
    per_class = cm.diagonal() / cm.sum(axis=1) * 100
    bars = ax.bar(range(10), per_class, color="#534AB7", alpha=0.85)
    ax.set_title("Per-class Accuracy (%)", fontweight="bold")
    ax.set_xlabel("Digit Class"); ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(range(10)); ax.set_ylim([95, 101])
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, per_class):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=8)

    # ── Plot 5: Sample predictions ────────────────────────────────────────────
    ax = axes[1, 1]
    ax.axis("off")
    idxs   = np.random.choice(len(X_test), 20, replace=False)
    sample = X_test[idxs].reshape(-1, 28, 28)
    grid   = np.concatenate([np.concatenate(sample[i*5:(i+1)*5], axis=1) for i in range(4)], axis=0)
    ax.imshow(grid, cmap="gray")
    ax.set_title("Sample test images", fontweight="bold")

    # ── Plot 6: Misclassified examples ───────────────────────────────────────
    ax = axes[1, 2]
    ax.axis("off")
    wrong = np.where(y_pred != y_test)[0][:12]
    if len(wrong):
        cols = 6
        rows = (len(wrong)+cols-1)//cols
        for k, idx in enumerate(wrong):
            sub = ax.inset_axes([
                (k%cols)/cols, 1-(k//cols+1)/rows,
                1/cols*0.9, 1/rows*0.9
            ])
            sub.imshow(X_test[idx].reshape(28,28), cmap="Reds")
            sub.set_title(f"T:{y_test[idx]} P:{y_pred[idx]}",
                          fontsize=7, color="red", pad=1)
            sub.axis("off")
    ax.set_title("Misclassified examples (true→pred)", fontweight="bold")

    plt.tight_layout()
    out = "results/training_report.png"
    os.makedirs("results", exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"    Saved → {out}")
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    os.makedirs("saved_model", exist_ok=True)

    X_train, y_train, y_train_cat, X_test, y_test, y_test_cat = load_and_preprocess()
    model   = build_model()
    history = train(model, X_train, y_train_cat, X_test, y_test_cat)
    y_pred  = evaluate(model, X_test, y_test, y_test_cat)
    plot_all(history, X_test, y_test, y_pred)

    print("\n✓ Training complete. Model saved to:", MODEL_PATH)
