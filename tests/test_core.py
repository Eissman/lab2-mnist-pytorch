
import pytest
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import DEVICE, SEED
from src.model import MNISTModel, count_parameters
from src.advanced_model import AdvancedMNISTModel
from src.train import get_optimizer, train_step, val_step


def test_baseline_model():

    model = MNISTModel()

    images = torch.randn(32, 1, 28, 28)

    outputs = model(images)

    assert outputs.shape == (32, 10)
    assert torch.isfinite(outputs).all()
    assert count_parameters(model) == 235146


@pytest.mark.parametrize(
    "activation,dropout,batch_norm",
    [
        ("relu", 0.0, False),
        ("gelu", 0.0, False),
        ("tanh", 0.0, False),
        ("relu", 0.3, False),
        ("relu", 0.0, True),
        ("relu", 0.3, True),
    ],
)
def test_advanced_model(
    activation,
    dropout,
    batch_norm,
):

    model = AdvancedMNISTModel(
        activation=activation,
        dropout=dropout,
        batch_norm=batch_norm,
    )

    model.eval()

    images = torch.randn(32, 1, 28, 28)

    with torch.no_grad():
        outputs = model(images)

    assert outputs.shape == (32, 10)
    assert torch.isfinite(outputs).all()

    expected_parameters = (
        235914 if batch_norm else 235146
    )

    assert (
        count_parameters(model)
        == expected_parameters
    )


@pytest.mark.parametrize(
    "name,expected_type",
    [
        ("Adam", torch.optim.Adam),
        ("SGD", torch.optim.SGD),
    ],
)
def test_optimizer(name, expected_type):

    model = MNISTModel()

    optimizer = get_optimizer(
        model,
        name,
        0.001,
    )

    assert isinstance(
        optimizer,
        expected_type,
    )

    assert (
        optimizer.param_groups[0]["lr"]
        == 0.001
    )


def test_training_and_validation():

    torch.manual_seed(SEED)

    images = torch.randn(32, 1, 28, 28)

    labels = torch.randint(
        0, 10, (32,)
    )

    dataset = TensorDataset(images, labels)

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
    )

    model = MNISTModel().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = get_optimizer(
        model,
        "SGD",
        0.01,
    )

    initial_weights = (
        next(model.parameters())
        .detach()
        .clone()
    )

    train_loss, train_accuracy = train_step(
        model,
        loader,
        criterion,
        optimizer,
    )

    val_loss, val_accuracy = val_step(
        model,
        loader,
        criterion,
    )

    assert 0 <= train_accuracy <= 1
    assert 0 <= val_accuracy <= 1

    assert train_loss > 0
    assert val_loss > 0

    assert not torch.equal(
        initial_weights,
        next(model.parameters()).detach(),
    )

    assert not model.training
