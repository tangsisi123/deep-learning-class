import mynn as nn

import numpy as np
from struct import unpack
import gzip
import matplotlib.pyplot as plt
import pickle
import os


np.random.seed(309)


def load_valid_data():
    train_images_path = r'.\codes\dataset\MNIST\train-images-idx3-ubyte.gz'
    train_labels_path = r'.\codes\dataset\MNIST\train-labels-idx1-ubyte.gz'

    with gzip.open(train_images_path, 'rb') as f:
        magic, num, rows, cols = unpack('>4I', f.read(16))
        train_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28 * 28)

    with gzip.open(train_labels_path, 'rb') as f:
        magic, num = unpack('>2I', f.read(8))
        train_labs = np.frombuffer(f.read(), dtype=np.uint8)

    # Use the same split as test_train.py
    try:
        with open('idx.pickle', 'rb') as f:
            idx = pickle.load(f)
    except FileNotFoundError:
        idx = np.random.permutation(np.arange(num))

    train_imgs = train_imgs[idx]
    train_labs = train_labs[idx]

    valid_imgs = train_imgs[:10000]
    valid_labs = train_labs[:10000]

    valid_imgs = valid_imgs / valid_imgs.max()

    return valid_imgs, valid_labs


def predict_in_batches(model, X, batch_size=64):
    preds = []

    num_batches = int(np.ceil(X.shape[0] / batch_size))

    for i in range(num_batches):
        batch_X = X[i * batch_size : (i + 1) * batch_size]

        if batch_X.shape[0] == 0:
            continue

        logits = model(batch_X)
        batch_pred = np.argmax(logits, axis=1)
        preds.append(batch_pred)

    return np.concatenate(preds, axis=0)


def build_confusion_matrix(y_true, y_pred, num_classes=10):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    return cm


def plot_confusion_matrix(cm, save_path):
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.colorbar()

    classes = np.arange(10)
    plt.xticks(classes)
    plt.yticks(classes)

    for i in range(10):
        for j in range(10):
            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=7
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_misclassified_examples(X, y_true, y_pred, save_path, max_examples=12):
    wrong_indices = np.where(y_true != y_pred)[0]

    if len(wrong_indices) == 0:
        print("No misclassified examples found.")
        return

    selected = wrong_indices[:max_examples]

    rows = 3
    cols = 4

    plt.figure(figsize=(10, 7))

    for i, idx in enumerate(selected):
        img = X[idx].reshape(28, 28)

        plt.subplot(rows, cols, i + 1)
        plt.imshow(img, cmap="gray")
        plt.title(f"True: {y_true[idx]}, Pred: {y_pred[idx]}")
        plt.axis("off")

    plt.suptitle("Misclassified Examples")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def print_top_confusions(cm, top_k=10):
    errors = []

    for true_label in range(10):
        for pred_label in range(10):
            if true_label != pred_label:
                errors.append((cm[true_label, pred_label], true_label, pred_label))

    errors.sort(reverse=True)

    print("\nTop Confusions:")
    for count, true_label, pred_label in errors[:top_k]:
        print(f"True {true_label} predicted as {pred_label}: {count} times")


if __name__ == "__main__":
    save_dir = r".\codes\error_analysis_results"
    os.makedirs(save_dir, exist_ok=True)

    valid_imgs, valid_labs = load_valid_data()

    # Analyze MLP model
    # model = nn.models.Model_MLP()
    model = nn.models.Model_CNN()
    model.load_model(r".\codes\best_models\best_model_CNN.pickle")

    y_pred = predict_in_batches(model, valid_imgs, batch_size=64)
    y_true = valid_labs.astype(int)

    accuracy = np.mean(y_pred == y_true)
    print(f"Validation accuracy: {accuracy:.5f}")

    cm = build_confusion_matrix(y_true, y_pred, num_classes=10)

    confusion_path = os.path.join(save_dir, "confusion_matrix_CNN.png")
    plot_confusion_matrix(cm, confusion_path)
    print(f"Confusion matrix saved to: {confusion_path}")

    examples_path = os.path.join(save_dir, "misclassified_examples_CNN.png")
    plot_misclassified_examples(valid_imgs, y_true, y_pred, examples_path)
    print(f"Misclassified examples saved to: {examples_path}")

    print_top_confusions(cm, top_k=10)
