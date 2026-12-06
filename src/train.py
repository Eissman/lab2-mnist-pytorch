
import time

import torch
import pandas as pd

from torch import nn
from torch.utils.tensorboard import SummaryWriter

from src.config import (
    DEVICE,
    EPOCHS,
    LEARNING_RATE,
    OPTIMIZER,
    CHECKPOINTS_DIR,
    RESULTS_DIR,
    RUNS_DIR,
)


def get_optimizer(model, name=OPTIMIZER, lr=LEARNING_RATE):
    """Create an optimizer."""

    if name.lower() == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=lr,
        )

    if name.lower() == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
        )

    raise ValueError(f"Unknown optimizer: {name}")


def train_step(model, dataloader, criterion, optimizer):
    """Train the model for one epoch."""

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += batch_size

    return total_loss / total, correct / total


def val_step(model, dataloader, criterion):
    """Evaluate the model without updating weights."""

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += batch_size

    return total_loss / total, correct / total


def train_loop(
    model,
    train_loader,
    val_loader,
    epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
    optimizer_name=OPTIMIZER,
    experiment_name="baseline",
):
    """Run the complete training process."""

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = get_optimizer(
        model,
        optimizer_name,
        learning_rate,
    )

    checkpoint_dir = CHECKPOINTS_DIR / experiment_name
    result_dir = RESULTS_DIR / experiment_name

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(
        log_dir=str(RUNS_DIR / experiment_name)
    )

    history = []
    best_accuracy = -1.0
    start_time = time.perf_counter()

    try:
        for epoch in range(1, epochs + 1):

            train_loss, train_accuracy = train_step(
                model,
                train_loader,
                criterion,
                optimizer,
            )

            val_loss, val_accuracy = val_step(
                model,
                val_loader,
                criterion,
            )

            metrics = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "learning_rate": learning_rate,
            }

            history.append(metrics)

            writer.add_scalar(
                "Loss/Train", train_loss, epoch
            )

            writer.add_scalar(
                "Loss/Validation", val_loss, epoch
            )

            writer.add_scalar(
                "Accuracy/Train", train_accuracy, epoch
            )

            writer.add_scalar(
                "Accuracy/Validation",
                val_accuracy,
                epoch,
            )

            torch.save(
                model.state_dict(),
                checkpoint_dir / "latest_model.pt",
            )

            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy

                torch.save(
                    model.state_dict(),
                    checkpoint_dir / "best_model.pt",
                )

            pd.DataFrame(history).to_csv(
                result_dir / "history.csv",
                index=False,
            )

            print(
                f"Epoch [{epoch:02d}/{epochs:02d}] | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_accuracy:.2%} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_accuracy:.2%}"
            )

    finally:
        writer.close()

    elapsed_time = time.perf_counter() - start_time

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_accuracy:.2%}")
    print(f"Training time: {elapsed_time:.2f} seconds")

    return pd.DataFrame(history)
