
import time

import torch
import pandas as pd

from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter

from src.config import (
    DEVICE,
    CHECKPOINTS_DIR,
    RESULTS_DIR,
    RUNS_DIR,
)

from src.train import (
    get_optimizer,
    train_step,
    val_step,
)

from src.experiments import set_seed
from src.data_loader import get_dataloaders
from src.advanced_model import AdvancedMNISTModel
from src.visualization import plot_training_history


def train_with_controls(
    model,
    train_loader,
    val_loader,
    max_epochs=30,
    learning_rate=0.1,
    optimizer_name="SGD",
    early_stopping_patience=5,
    scheduler_patience=2,
    scheduler_factor=0.5,
    experiment_name="advanced_relu_bn_controls",
):

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = get_optimizer(
        model,
        optimizer_name,
        learning_rate,
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=scheduler_factor,
        patience=scheduler_patience,
        threshold=0.0,
        threshold_mode="abs",
        min_lr=0.00001,
    )

    checkpoint_dir = (
        CHECKPOINTS_DIR / experiment_name
    )

    result_dir = (
        RESULTS_DIR / experiment_name
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    writer = SummaryWriter(
        log_dir=str(RUNS_DIR / experiment_name)
    )

    history = []

    best_accuracy = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    start_time = time.perf_counter()

    try:

        for epoch in range(1, max_epochs + 1):

            current_lr = optimizer.param_groups[0]["lr"]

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

            if val_accuracy > best_accuracy:

                best_accuracy = val_accuracy
                best_epoch = epoch

                epochs_without_improvement = 0

                torch.save(
                    model.state_dict(),
                    checkpoint_dir / "best_model.pt",
                )

            else:

                epochs_without_improvement += 1

            torch.save(
                model.state_dict(),
                checkpoint_dir / "latest_model.pt",
            )

            scheduler.step(val_accuracy)

            next_lr = optimizer.param_groups[0]["lr"]

            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "learning_rate": current_lr,
                "next_learning_rate": next_lr,
                "epochs_without_improvement":
                    epochs_without_improvement,
            })

            writer.add_scalar(
                "Loss/Train", train_loss, epoch
            )

            writer.add_scalar(
                "Loss/Validation", val_loss, epoch
            )

            writer.add_scalar(
                "Accuracy/Train",
                train_accuracy,
                epoch,
            )

            writer.add_scalar(
                "Accuracy/Validation",
                val_accuracy,
                epoch,
            )

            writer.add_scalar(
                "LearningRate",
                current_lr,
                epoch,
            )

            pd.DataFrame(history).to_csv(
                result_dir / "history.csv",
                index=False,
            )

            print(
                f"Epoch [{epoch:02d}/{max_epochs:02d}] | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_accuracy:.2%} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_accuracy:.2%} | "
                f"LR: {current_lr:.6f}"
            )

            if next_lr < current_lr:

                print(
                    f"SCHEDULER: "
                    f"{current_lr:.6f} -> "
                    f"{next_lr:.6f}"
                )

            if (
                epochs_without_improvement
                >= early_stopping_patience
            ):

                print(
                    f"\nEARLY STOPPING: "
                    f"epoch {epoch}"
                )

                break

    finally:

        writer.close()

    elapsed_time = (
        time.perf_counter() - start_time
    )

    history_df = pd.DataFrame(history)

    best = history_df.loc[
        history_df["val_accuracy"].idxmax()
    ]

    summary = pd.DataFrame([{
        "experiment": experiment_name,
        "activation": "relu",
        "dropout": 0.0,
        "batch_norm": True,
        "optimizer": optimizer_name,
        "initial_learning_rate": learning_rate,
        "final_learning_rate":
            optimizer.param_groups[0]["lr"],
        "max_epochs": max_epochs,
        "completed_epochs": len(history_df),
        "best_epoch": best_epoch,
        "train_accuracy": best["train_accuracy"],
        "val_accuracy": best_accuracy,
        "train_loss": best["train_loss"],
        "val_loss": best["val_loss"],
        "training_time_seconds": elapsed_time,
    }])

    summary.to_csv(
        result_dir / "training_summary.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("ADVANCED TRAINING RESULTS")
    print("=" * 60)

    print(f"Completed epochs: {len(history_df)}")
    print(f"Best epoch: {best_epoch}")
    print(f"Train accuracy: {best['train_accuracy']:.2%}")
    print(f"Validation accuracy: {best_accuracy:.2%}")
    print(f"Validation loss: {best['val_loss']:.4f}")
    print(f"Initial LR: {learning_rate:.6f}")

    print(
        f"Final LR: "
        f"{optimizer.param_groups[0]['lr']:.6f}"
    )

    print(f"Training time: {elapsed_time:.2f} seconds")

    return history_df


def main():

    set_seed()

    experiment_name = "advanced_relu_bn_controls"

    train_loader, val_loader, _ = (
        get_dataloaders(batch_size=32)
    )

    model = AdvancedMNISTModel(
        activation="relu",
        dropout=0.0,
        batch_norm=True,
    )

    print("=" * 60)
    print("EARLY STOPPING AND LR SCHEDULER")
    print("=" * 60)

    train_with_controls(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        max_epochs=30,
        learning_rate=0.1,
        optimizer_name="SGD",
        early_stopping_patience=5,
        scheduler_patience=2,
        scheduler_factor=0.5,
        experiment_name=experiment_name,
    )

    plot_training_history(experiment_name)

    print("\nADVANCED TRAINING OK")


if __name__ == "__main__":
    main()
