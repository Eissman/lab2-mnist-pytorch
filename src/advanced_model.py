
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


def get_activation(name):
    """Return the selected activation function."""

    name = name.lower()

    if name == "relu":
        return nn.ReLU()

    if name == "gelu":
        return nn.GELU()

    if name == "tanh":
        return nn.Tanh()

    raise ValueError(
        f"Unsupported activation: {name}"
    )


class AdvancedMNISTModel(nn.Module):
    """Configurable fully connected neural network."""

    def __init__(
        self,
        activation="relu",
        dropout=0.0,
        batch_norm=False,
    ):
        super().__init__()

        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                "Dropout must be in range [0, 1)"
            )

        layers = [nn.Flatten()]

        input_size = INPUT_SIZE

        hidden_sizes = [
            HIDDEN_SIZE_1,
            HIDDEN_SIZE_2,
        ]

        for hidden_size in hidden_sizes:

            layers.append(
                nn.Linear(input_size, hidden_size)
            )

            if batch_norm:
                layers.append(
                    nn.BatchNorm1d(hidden_size)
                )

            layers.append(
                get_activation(activation)
            )

            if dropout > 0:
                layers.append(
                    nn.Dropout(dropout)
                )

            input_size = hidden_size

        layers.append(
            nn.Linear(input_size, NUM_CLASSES)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":

    torch.manual_seed(SEED)

    configurations = [
        ("ReLU", 0.0, False),
        ("GELU", 0.0, False),
        ("Tanh", 0.0, False),
        ("ReLU", 0.3, False),
        ("ReLU", 0.0, True),
        ("ReLU", 0.3, True),
    ]

    images = torch.randn(
        32, 1, 28, 28
    ).to(DEVICE)

    print("=" * 60)
    print("ADVANCED MODEL TEST")
    print("=" * 60)

    for activation, dropout, batch_norm in configurations:

        model = AdvancedMNISTModel(
            activation=activation,
            dropout=dropout,
            batch_norm=batch_norm,
        ).to(DEVICE)

        model.eval()

        with torch.no_grad():
            outputs = model(images)

        parameters = sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )

        assert outputs.shape == (32, NUM_CLASSES)
        assert torch.isfinite(outputs).all()

        print(
            f"Activation: {activation:5s} | "
            f"Dropout: {dropout:.1f} | "
            f"BatchNorm: {str(batch_norm):5s} | "
            f"Parameters: {parameters} | "
            f"OK"
        )

    print("=" * 60)
    print("ADVANCED MODEL OK")
