
import torch

from src.config import DEVICE, EPOCHS

from src.experiments import set_seed

from src.fashion_mnist import get_fashion_dataloaders

from src.model import MNISTModel, count_parameters

from src.train import train_loop

from src.visualization import plot_training_history


def run_fashion_experiment():
    """Train the baseline architecture on FashionMNIST."""

    set_seed()

    experiment_name = "fashion_mnist_baseline"

    optimizer_name = "SGD"
    learning_rate = 0.1
    batch_size = 32

    print("=" * 60)
    print("FASHION MNIST CLASSIFICATION")
    print("=" * 60)

    print(f"Device: {DEVICE}")
    print(f"Optimizer: {optimizer_name}")
    print(f"Learning rate: {learning_rate}")
    print(f"Batch size: {batch_size}")
    print(f"Epochs: {EPOCHS}")

    train_loader, val_loader, _ = (
        get_fashion_dataloaders(
            batch_size=batch_size
        )
    )

    model = MNISTModel().to(DEVICE)

    print(
        f"Trainable parameters: "
        f"{count_parameters(model)}"
    )

    history = train_loop(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=EPOCHS,
        learning_rate=learning_rate,
        optimizer_name=optimizer_name,
        experiment_name=experiment_name,
    )

    plot_training_history(experiment_name)

    best = history.loc[
        history["val_accuracy"].idxmax()
    ]

    print("\n" + "=" * 60)
    print("FASHION MNIST RESULTS")
    print("=" * 60)

    print(f"Best epoch: {int(best['epoch'])}")
    print(f"Train accuracy: {best['train_accuracy']:.2%}")
    print(f"Validation accuracy: {best['val_accuracy']:.2%}")
    print(f"Train loss: {best['train_loss']:.4f}")
    print(f"Validation loss: {best['val_loss']:.4f}")

    print("\nFASHION MNIST EXPERIMENT OK")

    return history



def run_architecture_experiments():
    """Compare advanced neural network architectures."""

    import time
    import pandas as pd

    from src.config import RESULTS_DIR
    from src.data_loader import get_dataloaders
    from src.advanced_model import AdvancedMNISTModel

    configurations = [
        ("relu", 0.0, False),
        ("gelu", 0.0, False),
        ("tanh", 0.0, False),
        ("relu", 0.3, False),
        ("relu", 0.0, True),
        ("relu", 0.3, True),
    ]

    optimizer_name = "SGD"
    learning_rate = 0.1
    batch_size = 32

    result_dir = RESULTS_DIR / "architecture_comparison"
    result_dir.mkdir(parents=True, exist_ok=True)

    results = []

    total_start = time.perf_counter()

    for index, configuration in enumerate(
        configurations, start=1
    ):
        activation, dropout, batch_norm = configuration

        experiment_name = (
            f"advanced_{activation}"
            f"_dropout_{dropout}"
            f"_bn_{int(batch_norm)}"
        )

        set_seed()

        print("\n" + "=" * 70)
        print(
            f"ARCHITECTURE EXPERIMENT "
            f"{index}/{len(configurations)}"
        )
        print("=" * 70)

        print(f"Experiment: {experiment_name}")
        print(f"Activation: {activation}")
        print(f"Dropout: {dropout}")
        print(f"BatchNorm: {batch_norm}")
        print(f"Optimizer: {optimizer_name}")
        print(f"Learning rate: {learning_rate}")
        print(f"Batch size: {batch_size}")

        train_loader, val_loader, _ = (
            get_dataloaders(batch_size=batch_size)
        )

        model = AdvancedMNISTModel(
            activation=activation,
            dropout=dropout,
            batch_norm=batch_norm,
        ).to(DEVICE)

        parameters = count_parameters(model)

        print(f"Parameters: {parameters}")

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
            "activation": activation,
            "dropout": dropout,
            "batch_norm": batch_norm,
            "parameters": parameters,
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

        summary = pd.DataFrame(results).sort_values(
            by=["val_accuracy", "val_loss"],
            ascending=[False, True],
        )

        summary.to_csv(
            result_dir / "architecture_results.csv",
            index=False,
        )

        plot_training_history(experiment_name)

    summary = pd.DataFrame(results).sort_values(
        by=["val_accuracy", "val_loss"],
        ascending=[False, True],
    ).reset_index(drop=True)

    summary.to_csv(
        result_dir / "architecture_results.csv",
        index=False,
    )

    total_time = time.perf_counter() - total_start

    print("\n" + "=" * 70)
    print("ARCHITECTURE COMPARISON RESULTS")
    print("=" * 70)

    columns = [
        "activation",
        "dropout",
        "batch_norm",
        "parameters",
        "best_epoch",
        "val_accuracy",
        "val_loss",
        "training_time_seconds",
    ]

    print(summary[columns].to_string(index=False))

    best = summary.iloc[0]

    print("\n" + "=" * 70)
    print("BEST ARCHITECTURE")
    print("=" * 70)

    print(f"Experiment: {best['experiment']}")
    print(f"Activation: {best['activation']}")
    print(f"Dropout: {best['dropout']}")
    print(f"BatchNorm: {best['batch_norm']}")
    print(f"Best epoch: {best['best_epoch']}")
    print(f"Train accuracy: {best['train_accuracy']:.2%}")
    print(f"Validation accuracy: {best['val_accuracy']:.2%}")
    print(f"Validation loss: {best['val_loss']:.4f}")
    print(f"Total time: {total_time:.2f} seconds")

    print("\nARCHITECTURE COMPARISON OK")

    return summary


if __name__ == "__main__":
    run_architecture_experiments()

