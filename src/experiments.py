
import itertools
import random
import time

import numpy as np
import pandas as pd
import torch

from src.config import (
    SEED,
    DEVICE,
    EPOCHS,
    LEARNING_RATES,
    BATCH_SIZES,
    OPTIMIZERS,
    RESULTS_DIR,
)

from src.data_loader import get_dataloaders
from src.model import MNISTModel
from src.train import train_loop
from src.visualization import plot_training_history


def set_seed(seed=SEED):
    """Reset random seeds before each experiment."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_grid_search():
    """Run all hyperparameter combinations."""

    combinations = list(
        itertools.product(
            OPTIMIZERS,
            LEARNING_RATES,
            BATCH_SIZES,
        )
    )

    grid_dir = RESULTS_DIR / "grid_search"

    grid_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    total_experiments = len(combinations)

    grid_start_time = time.perf_counter()

    print("=" * 70)
    print("MNIST HYPERPARAMETER GRID SEARCH")
    print("=" * 70)

    print(f"Total experiments: {total_experiments}")
    print(f"Epochs per experiment: {EPOCHS}")
    print(f"Device: {DEVICE}")

    for index, combination in enumerate(
        combinations,
        start=1,
    ):
        optimizer_name, learning_rate, batch_size = combination

        experiment_name = (
            f"{optimizer_name.lower()}"
            f"_lr_{learning_rate}"
            f"_bs_{batch_size}"
        )

        print("\n" + "=" * 70)

        print(
            f"EXPERIMENT "
            f"{index}/{total_experiments}"
        )

        print(f"Optimizer: {optimizer_name}")
        print(f"Learning rate: {learning_rate}")
        print(f"Batch size: {batch_size}")

        print("=" * 70)

        set_seed()

        train_loader, val_loader, _ = get_dataloaders(
            batch_size=batch_size
        )

        model = MNISTModel().to(DEVICE)

        start_time = time.perf_counter()

        history = train_loop(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=EPOCHS,
            learning_rate=learning_rate,
            optimizer_name=optimizer_name,
            experiment_name=experiment_name,
        )

        elapsed_time = (
            time.perf_counter() - start_time
        )

        best = history.loc[
            history["val_accuracy"].idxmax()
        ]

        results.append({
            "experiment": experiment_name,
            "optimizer": optimizer_name,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "epochs": EPOCHS,
            "best_epoch": int(best["epoch"]),
            "train_loss": float(best["train_loss"]),
            "train_accuracy": float(best["train_accuracy"]),
            "val_loss": float(best["val_loss"]),
            "val_accuracy": float(best["val_accuracy"]),
            "training_time_seconds": elapsed_time,
        })

        summary = pd.DataFrame(results)

        summary = summary.sort_values(
            by=["val_accuracy", "val_loss"],
            ascending=[False, True],
        )

        summary.to_csv(
            grid_dir / "grid_search_results.csv",
            index=False,
        )

        plot_training_history(experiment_name)

        print(
            f"Experiment {index}/{total_experiments} "
            "completed."
        )

    total_time = (
        time.perf_counter() - grid_start_time
    )

    summary = pd.DataFrame(results)

    summary = summary.sort_values(
        by=["val_accuracy", "val_loss"],
        ascending=[False, True],
    ).reset_index(drop=True)

    summary.to_csv(
        grid_dir / "grid_search_results.csv",
        index=False,
    )

    best = summary.iloc[0]

    print("\n" + "=" * 70)
    print("GRID SEARCH RESULTS")
    print("=" * 70)

    print(
        summary[
            [
                "optimizer",
                "learning_rate",
                "batch_size",
                "best_epoch",
                "val_accuracy",
                "val_loss",
                "training_time_seconds",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("BEST CONFIGURATION")
    print("=" * 70)

    print(f"Experiment: {best['experiment']}")
    print(f"Optimizer: {best['optimizer']}")
    print(f"Learning rate: {best['learning_rate']}")
    print(f"Batch size: {best['batch_size']}")
    print(f"Best epoch: {best['best_epoch']}")
    print(f"Validation accuracy: {best['val_accuracy']:.2%}")
    print(f"Validation loss: {best['val_loss']:.4f}")

    print(f"\nTotal time: {total_time:.2f} seconds")
    print(f"Total time: {total_time / 60:.2f} minutes")

    print("\nGRID SEARCH COMPLETED SUCCESSFULLY")

    return summary


if __name__ == "__main__":
    run_grid_search()
