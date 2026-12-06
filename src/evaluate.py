
import json

import torch
import numpy as np
import pandas as pd

from torch import nn

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from src.config import (
    DEVICE,
    NUM_CLASSES,
    CHECKPOINTS_DIR,
    RESULTS_DIR,
)

from src.model import MNISTModel
from src.data_loader import get_dataloaders


def load_model(checkpoint_path):
    """Load trained model weights."""

    model = MNISTModel().to(DEVICE)

    state_dict = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


def evaluate_model(
    model,
    dataloader,
    experiment_name="baseline",
    split_name="validation",
):
    """Evaluate classification performance."""

    model = model.to(DEVICE)
    model.eval()

    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total = 0

    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total += batch_size

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

    labels = np.array(all_labels)
    predictions = np.array(all_predictions)

    accuracy = accuracy_score(labels, predictions)

    average_loss = total_loss / total

    report = classification_report(
        labels,
        predictions,
        labels=list(range(NUM_CLASSES)),
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=list(range(NUM_CLASSES)),
    )

    result_dir = (
        RESULTS_DIR / experiment_name / split_name
    )

    result_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(report).transpose().to_csv(
        result_dir / "classification_report.csv"
    )

    pd.DataFrame(
        matrix,
        index=range(NUM_CLASSES),
        columns=range(NUM_CLASSES),
    ).to_csv(
        result_dir / "confusion_matrix.csv"
    )

    metrics = {
        "split": split_name,
        "loss": float(average_loss),
        "accuracy": float(accuracy),
        "samples": int(total),
        "correct": int(
            (labels == predictions).sum()
        ),
        "incorrect": int(
            (labels != predictions).sum()
        ),
    }

    with open(
        result_dir / "metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=4)

    print("=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)

    print(f"Dataset: {split_name}")
    print(f"Samples: {total}")
    print(f"Loss: {average_loss:.4f}")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Correct: {metrics['correct']}")
    print(f"Incorrect: {metrics['incorrect']}")

    print("\nClassification report:")

    print(
        classification_report(
            labels,
            predictions,
            labels=list(range(NUM_CLASSES)),
            digits=4,
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(matrix)

    print("\nEVALUATION OK")

    return metrics, matrix


if __name__ == "__main__":
    _, val_loader, _ = get_dataloaders()

    checkpoint_path = (
        CHECKPOINTS_DIR
        / "baseline"
        / "best_model.pt"
    )

    model = load_model(checkpoint_path)

    evaluate_model(
        model=model,
        dataloader=val_loader,
        experiment_name="baseline",
        split_name="validation",
    )
