
import torch

from src.config import (
    DEVICE,
    CHECKPOINTS_DIR,
)

from src.data_loader import get_dataloaders

from src.advanced_model import AdvancedMNISTModel

from src.model import count_parameters

from src.evaluate import evaluate_model

from src.visualization import plot_confusion_matrix


def main():

    experiment_name = "advanced_relu_bn_controls"

    checkpoint_path = (
        CHECKPOINTS_DIR
        / experiment_name
        / "best_model.pt"
    )

    print("=" * 60)
    print("FINAL MNIST TEST EVALUATION")
    print("=" * 60)

    print(f"Device: {DEVICE}")
    print(f"Checkpoint: {checkpoint_path}")

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    _, _, test_loader = get_dataloaders(
        batch_size=32
    )

    model = AdvancedMNISTModel(
        activation="relu",
        dropout=0.0,
        batch_norm=True,
    ).to(DEVICE)

    state_dict = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.eval()

    print(
        f"Trainable parameters: "
        f"{count_parameters(model)}"
    )

    print(
        f"Test samples: "
        f"{len(test_loader.dataset)}"
    )

    print("Best model loaded successfully.")

    metrics, matrix = evaluate_model(
        model=model,
        dataloader=test_loader,
        experiment_name=experiment_name,
        split_name="test",
    )

    plot_confusion_matrix(
        experiment_name=experiment_name,
        split_name="test",
    )

    print("\n" + "=" * 60)
    print("FINAL MODEL RESULTS")
    print("=" * 60)

    print(
        f"Test accuracy: "
        f"{metrics['accuracy']:.2%}"
    )

    print(
        f"Test loss: "
        f"{metrics['loss']:.4f}"
    )

    print(f"Correct: {metrics['correct']}")
    print(f"Incorrect: {metrics['incorrect']}")

    print("\nFINAL EVALUATION OK")


if __name__ == "__main__":
    main()
