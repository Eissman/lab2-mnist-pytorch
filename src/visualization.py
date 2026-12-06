
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import RESULTS_DIR


def plot_training_history(experiment_name="baseline"):
    """Plot training and validation metrics."""

    result_dir = RESULTS_DIR / experiment_name

    history = pd.read_csv(
        result_dir / "history.csv"
    )

    sns.set_theme(style="whitegrid")

    # Loss
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        history["epoch"],
        history["train_loss"],
        marker="o",
        color="#2563EB",
        label="Train Loss",
    )

    ax.plot(
        history["epoch"],
        history["val_loss"],
        marker="s",
        color="#EA580C",
        label="Validation Loss",
    )

    ax.set_title("Training and Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_xticks(history["epoch"])
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        result_dir / "loss.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Accuracy
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        history["epoch"],
        history["train_accuracy"] * 100,
        marker="o",
        color="#2563EB",
        label="Train Accuracy",
    )

    ax.plot(
        history["epoch"],
        history["val_accuracy"] * 100,
        marker="s",
        color="#16A34A",
        label="Validation Accuracy",
    )

    best = history.loc[
        history["val_accuracy"].idxmax()
    ]

    ax.scatter(
        best["epoch"],
        best["val_accuracy"] * 100,
        color="#DC2626",
        s=100,
        zorder=5,
        label="Best Validation Accuracy",
    )

    ax.set_title("Training and Validation Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(history["epoch"])
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        result_dir / "accuracy.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", result_dir / "loss.png")
    print("Saved:", result_dir / "accuracy.png")


def plot_confusion_matrix(
    experiment_name="baseline",
    split_name="validation",
):
    """Plot classification confusion matrix."""

    result_dir = (
        RESULTS_DIR / experiment_name / split_name
    )

    matrix = pd.read_csv(
        result_dir / "confusion_matrix.csv",
        index_col=0,
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        square=True,
        linewidths=0.5,
        ax=ax,
    )

    ax.set_title(
        f"MNIST Confusion Matrix ({split_name})"
    )

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")

    fig.tight_layout()

    fig.savefig(
        result_dir / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        "Saved:",
        result_dir / "confusion_matrix.png",
    )


if __name__ == "__main__":
    plot_training_history("baseline")

    plot_confusion_matrix(
        "baseline",
        "validation",
    )

    print("\nVISUALIZATION OK")
