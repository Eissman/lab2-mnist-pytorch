
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    CHECKPOINTS_DIR,
    RESULTS_DIR,
    DEVICE,
)

from src.fashion_mnist import (
    get_fashion_dataloaders,
    FASHION_CLASSES,
)

from src.evaluate import (
    load_model,
    evaluate_model,
)


def main():

    experiment_name = "fashion_mnist_baseline"

    checkpoint_path = (
        CHECKPOINTS_DIR
        / experiment_name
        / "best_model.pt"
    )

    print("=" * 60)
    print("FINAL FASHION MNIST TEST EVALUATION")
    print("=" * 60)

    print(f"Device: {DEVICE}")

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    _, _, test_loader = get_fashion_dataloaders(
        batch_size=32
    )

    model = load_model(checkpoint_path)

    print("Best model loaded successfully.")

    metrics, matrix = evaluate_model(
        model=model,
        dataloader=test_loader,
        experiment_name=experiment_name,
        split_name="test",
    )

    result_dir = (
        RESULTS_DIR
        / experiment_name
        / "test"
    )

    plt.figure(figsize=(12, 10))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        square=True,
        xticklabels=FASHION_CLASSES,
        yticklabels=FASHION_CLASSES,
    )

    plt.title("FashionMNIST Confusion Matrix")
    plt.xlabel("Predicted class")
    plt.ylabel("True class")

    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()

    output_path = (
        result_dir / "confusion_matrix.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved: {output_path}")

    print("\n" + "=" * 60)
    print("FINAL FASHION MNIST RESULTS")
    print("=" * 60)

    print(
        f"Test accuracy: "
        f"{metrics['accuracy']:.2%}"
    )

    print(f"Test loss: {metrics['loss']:.4f}")
    print(f"Correct: {metrics['correct']}")
    print(f"Incorrect: {metrics['incorrect']}")

    print("\nFINAL FASHION EVALUATION OK")


if __name__ == "__main__":
    main()
