
import torch
from torch import nn

from src.config import (
    INPUT_SIZE,
    HIDDEN_SIZE_1,
    HIDDEN_SIZE_2,
    NUM_CLASSES,
    DEVICE,
    SEED,
)


class MNISTModel(nn.Module):
    """Fully connected neural network for MNIST."""

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),

            nn.Linear(INPUT_SIZE, HIDDEN_SIZE_1),
            nn.ReLU(),

            nn.Linear(HIDDEN_SIZE_1, HIDDEN_SIZE_2),
            nn.ReLU(),

            nn.Linear(HIDDEN_SIZE_2, NUM_CLASSES),
        )

    def forward(self, x):
        return self.network(x)


def count_parameters(model):
    """Count trainable model parameters."""

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


if __name__ == "__main__":
    torch.manual_seed(SEED)

    model = MNISTModel().to(DEVICE)

    print("Model architecture:")
    print(model)

    print("\nDevice:", DEVICE)
    print("Trainable parameters:", count_parameters(model))

    sample = torch.randn(64, 1, 28, 28).to(DEVICE)

    model.eval()

    with torch.no_grad():
        output = model(sample)

    predictions = output.argmax(dim=1)

    print("Input shape:", sample.shape)
    print("Output shape:", output.shape)
    print("Predictions shape:", predictions.shape)

    assert output.shape == (64, NUM_CLASSES)
    assert torch.isfinite(output).all().item()

    print("MODEL OK")
