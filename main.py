
import random

import numpy as np
import torch

from src.config import (
    SEED,
    DEVICE,
    EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    OPTIMIZER,
)

from src.data_loader import get_dataloaders
from src.model import MNISTModel, count_parameters
from src.train import train_loop


def set_seed(seed=SEED):
    """Set random seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    set_seed()

    print("=" * 60)
    print("MNIST CLASSIFICATION")
    print("Laboratory Work No. 2")
    print("=" * 60)

    print(f"Device: {DEVICE}")
    print(f"Optimizer: {OPTIMIZER}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Random seed: {SEED}")

    train_loader, val_loader, _ = get_dataloaders(
        batch_size=BATCH_SIZE
    )

    model = MNISTModel().to(DEVICE)

    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Trainable parameters: {count_parameters(model)}")

    print("=" * 60)
    print("TRAINING STARTED")
    print("=" * 60)

    history = train_loop(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        optimizer_name=OPTIMIZER,
        experiment_name="baseline",
    )

    best_epoch = history.loc[
        history["val_accuracy"].idxmax()
    ]

    print("=" * 60)
    print("BASELINE EXPERIMENT RESULTS")
    print("=" * 60)

    print(f"Best epoch: {int(best_epoch['epoch'])}")
    print(f"Train accuracy: {best_epoch['train_accuracy']:.2%}")
    print(f"Validation accuracy: {best_epoch['val_accuracy']:.2%}")
    print(f"Train loss: {best_epoch['train_loss']:.4f}")
    print(f"Validation loss: {best_epoch['val_loss']:.4f}")

    print("=" * 60)
    print("EXPERIMENT COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
