from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import generate_dataset, split_and_scale
from src.metrics import accuracy, binary_cross_entropy, confusion_matrix_binary
from src.models import BReLUSigmoidNetwork, OneHiddenLayerPerceptron
from src.optimizers import AdamModified, MiniBatchSGD

ROOT = Path(__file__).resolve().parent
IMG_DIR = ROOT / "img"
IMG_DIR.mkdir(exist_ok=True)


@dataclass
class Result:
    dataset: str
    model_name: str
    optimizer: str
    hidden_dim: int
    learning_rate: float
    batch_size: int
    best_epoch: int
    train_loss: float
    val_loss: float
    test_loss: float
    train_accuracy: float
    val_accuracy: float
    test_accuracy: float
    confusion_matrix: list


def evaluate(model, split):
    train_prob = model.predict_proba(split.X_train)
    val_prob = model.predict_proba(split.X_val)
    test_prob = model.predict_proba(split.X_test)
    return (
        binary_cross_entropy(split.y_train, train_prob),
        binary_cross_entropy(split.y_val, val_prob),
        binary_cross_entropy(split.y_test, test_prob),
        accuracy(split.y_train, train_prob),
        accuracy(split.y_val, val_prob),
        accuracy(split.y_test, test_prob),
        confusion_matrix_binary(split.y_test, test_prob),
    )


def plot_loss(history, title, path):
    epochs = np.arange(1, len(history.train_loss) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.train_loss, label="train")
    plt.plot(epochs, history.val_loss, label="validation")
    plt.xlabel("Эпоха")
    plt.ylabel("Cross-entropy")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_accuracy(history, title, path):
    epochs = np.arange(1, len(history.train_accuracy) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.train_accuracy, label="train")
    plt.plot(epochs, history.val_accuracy, label="validation")
    plt.xlabel("Эпоха")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_boundary(model, split, title, path):
    X_all = np.vstack([split.X_train, split.X_val, split.X_test])
    y_all = np.vstack([split.y_train, split.y_val, split.y_test]).reshape(-1)
    x_min = X_all[:, 0].min() - 0.5
    x_max = X_all[:, 0].max() + 0.5
    y_min = X_all[:, 1].min() - 0.5
    y_max = X_all[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250), np.linspace(y_min, y_max, 250))
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = model.predict_proba(grid).reshape(xx.shape)
    plt.figure(figsize=(7, 6))
    plt.contourf(xx, yy, zz, levels=20, alpha=0.35)
    plt.contour(xx, yy, zz, levels=[0.5], linewidths=2)
    plt.scatter(X_all[:, 0], X_all[:, 1], c=y_all, s=25, edgecolors="k", linewidths=0.4)
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def train_best_model(dataset_name, model_name, model_class, split):
    input_dim = split.X_train.shape[1]
    candidates = []
    configs = {
        "make_moons": [
            (lambda lr: AdamModified(learning_rate=lr, beta1=0.9, beta2=0.99), "AdamModified", 16, 0.01, 32),
            (lambda lr: MiniBatchSGD(learning_rate=lr, momentum=0.9), "SGD + Nesterov", 32, 0.03, 32),
        ],
        "make_classification": [
            (lambda lr: AdamModified(learning_rate=lr, beta1=0.9, beta2=0.99), "AdamModified", 8, 0.01, 16),
            (lambda lr: MiniBatchSGD(learning_rate=lr, momentum=0.9), "SGD + Nesterov", 16, 0.03, 32),
        ],
    }[dataset_name]
    for optimizer_builder, optimizer_name, hidden_dim, learning_rate, batch_size in configs:
        model = model_class(input_dim, hidden_dim, seed=467302)
        optimizer = optimizer_builder(learning_rate)
        history = model.fit(
            split.X_train,
            split.y_train,
            split.X_val,
            split.y_val,
            optimizer,
            epochs=500,
            batch_size=batch_size,
            patience=80,
            min_delta=1e-6,
            seed=467302,
        )
        train_loss, val_loss, test_loss, train_acc, val_acc, test_acc, cm = evaluate(model, split)
        candidates.append(
            {
                "model": model,
                "history": history,
                "result": Result(
                    dataset_name,
                    model_name,
                    optimizer_name,
                    hidden_dim,
                    learning_rate,
                    batch_size,
                    history.best_epoch,
                    train_loss,
                    val_loss,
                    test_loss,
                    train_acc,
                    val_acc,
                    test_acc,
                    cm,
                ),
            }
        )
    candidates.sort(key=lambda item: (item["result"].val_loss, -item["result"].val_accuracy))
    return candidates[0]


def main():
    datasets = [("moons", "make_moons"), ("classification", "make_classification")]
    models = [("BReLU + Sigmoid", BReLUSigmoidNetwork), ("Perceptron", OneHiddenLayerPerceptron)]
    for dataset_key, dataset_name in datasets:
        X, y = generate_dataset(dataset_key, 467302)
        split = split_and_scale(X, y, 467302)
        for model_name, model_class in models:
            best = train_best_model(dataset_name, model_name, model_class, split)
            model = best["model"]
            history = best["history"]
            safe_model_name = model_name.replace(" + ", "_").replace(" ", "_")
            prefix = f"{dataset_name}_{safe_model_name}"
            plot_loss(history, f"{dataset_name}: {model_name}", IMG_DIR / f"{prefix}_loss.png")
            plot_accuracy(history, f"{dataset_name}: {model_name}", IMG_DIR / f"{prefix}_accuracy.png")
            if dataset_name == "make_moons":
                plot_boundary(model, split, f"{dataset_name}: {model_name}", IMG_DIR / f"{prefix}_boundary.png")


if __name__ == "__main__":
    main()
